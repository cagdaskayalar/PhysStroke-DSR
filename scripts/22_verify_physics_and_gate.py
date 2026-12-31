"""Phase 1.3: Quantitative verification of (1) Retinex illumination gain map vs true/synthetic shadow field,
(2) GatedStrokeRefiner 3-region activation (text-only vs text+shadow boundary vs paper-only),
(3) A4 black-safe dark-ink shift audit, and (4) zero-shot global color-calibration PSNR diagnostic.

Addresses:
  - Reviewer 2 (Sec. 2.1, Q6, Priority 8): Quantitative validation of predicted log-gain map exp(g_hat)
    against real GT/Input illumination ratio and known synthetic illumination fields.
  - Reviewer 2 (Sec. 2.3, Q9): Quantitative & visual 3-region analysis of M_gate (text-only,
    text+shadow boundary, non-text paper texture) + colorbar + zoomed crops.
  - Reviewer 1 (Item 6): Measures exact dark-ink shift caused by A4's +-0.25 additive residual.
  - Reviewer 1 (Item 8): Measures global channel-wise affine tone-calibrated PSNR on Kligler & Jung
    to quantify how much of the low absolute zero-shot PSNR stems from global color/white-balance shift.

Usage (from PhysStroke-DSR repo root):
    python scripts/22_verify_physics_and_gate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.stats import pearsonr, spearmanr
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR


def load_model(ckpt_path: Path, device: torch.device) -> PhysStrokeDSR:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def rgb_to_luma(img_hwc: np.ndarray) -> np.ndarray:
    return 0.299 * img_hwc[..., 0] + 0.587 * img_hwc[..., 1] + 0.114 * img_hwc[..., 2]


def sobel_mag(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, 1, mode="reflect")
    gx = -p[:-2, :-2] + p[:-2, 2:] - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:] - p[2:, :-2] + p[2:, 2:]
    gy = -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:] + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    return np.hypot(gx, gy)


def compute_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    if mse < 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


def global_affine_calibrated_psnr(pred_hwc: np.ndarray, gt_hwc: np.ndarray) -> float:
    """Least-squares per-channel global affine tone match (a_c * pred + b_c) for calibration diagnostics."""
    cal = np.empty_like(pred_hwc)
    for c in range(3):
        x = pred_hwc[..., c].reshape(-1)
        y = gt_hwc[..., c].reshape(-1)
        vx = float(np.var(x))
        if vx < 1e-10:
            cal[..., c] = np.mean(y)
        else:
            a = float(np.cov(x, y, ddof=0)[0, 1] / vx)
            b = float(np.mean(y) - a * np.mean(x))
            cal[..., c] = np.clip(a * pred_hwc[..., c] + b, 0.0, 1.0)
    return compute_psnr(cal, gt_hwc)


def make_synthetic_shadow(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Generates a smooth + sharp-penumbra synthetic illumination field L in [0.25, 1.0]."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h - 1, 1)
    xx /= max(w - 1, 1)
    angle = rng.uniform(0, 2.0 * np.pi)
    offset = rng.uniform(-0.25, 0.25)
    signed = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle) - offset
    sharpness = rng.uniform(8.0, 35.0)
    depth = rng.uniform(0.30, 0.72)  # shadow attenuates down to 1 - depth in [0.28, 0.70]
    mask = 1.0 / (1.0 + np.exp(-sharpness * signed))
    L = 1.0 - depth * mask
    return np.clip(L, 0.25, 1.0).astype(np.float32)


@torch.no_grad()
def evaluate_split(
    model_a4: PhysStrokeDSR,
    split_dir: str,
    device: torch.device,
    max_pages: int = 120,
    save_example: bool = False,
) -> tuple[dict, dict | None]:
    ds = PairedShadowDataset(
        split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=1024, augment=False
    )
    n_eval = min(len(ds), max_pages) if max_pages > 0 else len(ds)

    rho_all, r_all = [], []
    gate_text_only, gate_text_shadow, gate_paper_only = [], [], []
    eff_text_only, eff_text_shadow, eff_paper_only = [], [], []
    ink_shift_mean, ink_shift_p95, ink_brighten_mean = [], [], []
    psnr_raw_a4, psnr_cal_a4, psnr_raw_in, psnr_cal_in = [], [], [], []
    best_vis = None
    best_score = -1.0

    for idx in tqdm(range(n_eval), desc=f"Audit {Path(split_dir).parent.name}/{Path(split_dir).name}"):
        sample = ds[idx]
        oh, ow = int(sample["orig_h"]), int(sample["orig_w"])
        inp_pad = sample["input"].unsqueeze(0).to(device)
        out = model_a4(inp_pad)

        inp_hwc = sample["input"][:, :oh, :ow].float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        gt_hwc = sample["target"][:, :oh, :ow].float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        illum_hwc = out["illum_pred"][0, :, :oh, :ow].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        pred_hwc = out["pred"][0, :, :oh, :ow].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        log_g = out["log_gain"][0, :, :oh, :ow].detach().cpu().float().mean(dim=0).numpy()  # [H, W]
        gate = out["gate"][0, 0, :oh, :ow].detach().cpu().float().numpy()  # [H, W]

        y_in = rgb_to_luma(inp_hwc)
        y_gt = rgb_to_luma(gt_hwc)
        y_il = rgb_to_luma(illum_hwc)
        y_pr = rgb_to_luma(pred_hwc)

        # 1. Predicted illumination gain vs empirical GT/Input ratio (smooth background + all pixels)
        # Subsample by 4 for fast Spearman correlation
        true_ratio = np.clip(gaussian_filter(y_gt, 3.0) / np.maximum(gaussian_filter(y_in, 3.0), 0.05), 0.2, 20.0)
        pred_gain = np.exp(log_g)
        pr_s = pred_gain[::4, ::4].reshape(-1)
        tr_s = true_ratio[::4, ::4].reshape(-1)
        if np.std(pr_s) > 1e-6 and np.std(tr_s) > 1e-6:
            rho, _ = spearmanr(pr_s, tr_s)
            rr, _ = pearsonr(pr_s, tr_s)
            if np.isfinite(rho) and np.isfinite(rr):
                rho_all.append(float(rho))
                r_all.append(float(rr))

        # 2. Three-region Gate analysis
        grad_gt = sobel_mag(y_gt)
        shadow_field = gaussian_filter(np.maximum(y_gt - y_in, 0.0), sigma=4.0)
        grad_sh = sobel_mag(shadow_field)

        text_thr = max(float(np.percentile(grad_gt, 85)), 0.05)
        sh_thr = max(float(np.percentile(grad_sh, 85)), 0.01)
        paper_thr = float(np.percentile(grad_gt, 50))

        m_text = grad_gt >= text_thr
        m_sh_bnd = binary_dilation(grad_sh >= sh_thr, iterations=3)
        m_text_shadow = m_text & m_sh_bnd
        m_text_only = m_text & (~m_sh_bnd)
        m_paper_only = (grad_gt <= paper_thr) & (~m_sh_bnd) & (y_gt > 0.6)

        eff_res = np.abs(pred_hwc - illum_hwc).mean(axis=2)  # actual |M_gate * delta| applied

        if m_text_only.sum() >= 50 and m_text_shadow.sum() >= 50 and m_paper_only.sum() >= 50:
            gate_text_only.append(float(gate[m_text_only].mean()))
            gate_text_shadow.append(float(gate[m_text_shadow].mean()))
            gate_paper_only.append(float(gate[m_paper_only].mean()))
            eff_text_only.append(float(eff_res[m_text_only].mean()))
            eff_text_shadow.append(float(eff_res[m_text_shadow].mean()))
            eff_paper_only.append(float(eff_res[m_paper_only].mean()))

            if save_example:
                score = float(m_text_shadow.sum()) / float(oh * ow) + float(np.percentile(y_gt - y_in, 90))
                if score > best_score:
                    best_score = score
                    best_vis = {
                        "name": str(sample.get("name", idx)),
                        "inp": inp_hwc,
                        "pred": pred_hwc,
                        "log_g": log_g,
                        "gate": gate,
                        "m_text_only": m_text_only,
                        "m_text_shadow": m_text_shadow,
                        "m_paper_only": m_paper_only,
                    }

        # 3. Dark-ink black-safe shift audit (A4 vs A1/Stage-1 on dark ink pixels)
        m_ink = (y_in < 0.12) & (y_gt < 0.15)
        if m_ink.sum() >= 20:
            diff_ink = y_pr[m_ink] - y_il[m_ink]
            ink_shift_mean.append(float(np.abs(diff_ink).mean()))
            ink_shift_p95.append(float(np.percentile(np.abs(diff_ink), 95)))
            ink_brighten_mean.append(float(diff_ink.mean()))

        # 4. Raw vs global affine tone-calibrated PSNR
        psnr_raw_a4.append(compute_psnr(pred_hwc, gt_hwc))
        psnr_cal_a4.append(global_affine_calibrated_psnr(pred_hwc, gt_hwc))
        psnr_raw_in.append(compute_psnr(inp_hwc, gt_hwc))
        psnr_cal_in.append(global_affine_calibrated_psnr(inp_hwc, gt_hwc))

    def stat_dict(vals: list[float]) -> dict:
        if not vals:
            return {"n": 0, "mean": None, "std": None, "median": None}
        a = np.array(vals, dtype=np.float64)
        return {"n": int(len(a)), "mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "median": float(np.median(a))}

    res = {
        "n_evaluated": n_eval,
        "illum_gain_vs_gt_ratio": {
            "spearman_rho": stat_dict(rho_all),
            "pearson_r": stat_dict(r_all),
        },
        "gate_3region_activation": {
            "text_only": stat_dict(gate_text_only),
            "text_plus_shadow_boundary": stat_dict(gate_text_shadow),
            "paper_only_nontext": stat_dict(gate_paper_only),
        },
        "applied_residual_magnitude_3region": {
            "text_only": stat_dict(eff_text_only),
            "text_plus_shadow_boundary": stat_dict(eff_text_shadow),
            "paper_only_nontext": stat_dict(eff_paper_only),
        },
        "dark_ink_shift_a4_vs_stage1": {
            "abs_luma_shift_mean": stat_dict(ink_shift_mean),
            "abs_luma_shift_p95": stat_dict(ink_shift_p95),
            "signed_luma_shift_mean": stat_dict(ink_brighten_mean),
        },
        "global_calibration_psnr_diagnostic": {
            "input_raw_psnr": stat_dict(psnr_raw_in),
            "input_affine_cal_psnr": stat_dict(psnr_cal_in),
            "a4_raw_psnr": stat_dict(psnr_raw_a4),
            "a4_affine_cal_psnr": stat_dict(psnr_cal_a4),
            "a4_calibration_gap_db": float(np.mean(psnr_cal_a4) - np.mean(psnr_raw_a4)) if psnr_raw_a4 else 0.0,
        },
    }
    return res, best_vis


@torch.no_grad()
def evaluate_synthetic_illumination(
    model_a1: PhysStrokeDSR,
    model_a4: PhysStrokeDSR,
    sd7k_test_dir: str,
    device: torch.device,
    n_samples: int = 50,
    seed: int = 2026,
) -> dict:
    """Known synthetic illumination field test: X_syn = R_gt * L_syn -> compare log_gain vs -log(L_syn)."""
    ds = PairedShadowDataset(
        split_dir=sd7k_test_dir, is_train=False, crop_size=None, resize_long_side=1024, augment=False
    )
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)

    out_stats = {}
    for mname, model in (("A1", model_a1), ("A4", model_a4)):
        maes, rmses, rhos, psnrs = [], [], [], []
        for idx in tqdm(idxs.tolist(), desc=f"Synthetic L audit ({mname})"):
            sample = ds[idx]
            oh, ow = int(sample["orig_h"]), int(sample["orig_w"])
            gt_pad = sample["target"].float().clamp(0.0, 1.0)  # [3, Hp, Wp]
            hp, wp = gt_pad.shape[1], gt_pad.shape[2]
            L_syn = make_synthetic_shadow(hp, wp, rng)
            x_syn = (gt_pad * torch.from_numpy(L_syn)[None, :, :]).clamp(0.0, 1.0).unsqueeze(0).to(device)

            out = model(x_syn)
            pred_log_g = out["log_gain"][0, :, :oh, :ow].detach().cpu().float().mean(dim=0).numpy()
            true_log_g = -np.log(L_syn[:oh, :ow])
            pred_rgb = out["pred"][0, :, :oh, :ow].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
            gt_rgb = gt_pad[:, :oh, :ow].permute(1, 2, 0).numpy()

            diff = pred_log_g - true_log_g
            maes.append(float(np.abs(diff).mean()))
            rmses.append(float(np.sqrt(np.mean(diff ** 2))))
            rho, _ = spearmanr(pred_log_g[::4, ::4].reshape(-1), true_log_g[::4, ::4].reshape(-1))
            if np.isfinite(rho):
                rhos.append(float(rho))
            psnrs.append(compute_psnr(pred_rgb, gt_rgb))

        out_stats[mname] = {
            "n_samples": len(idxs),
            "log_gain_mae": float(np.mean(maes)),
            "log_gain_rmse": float(np.mean(rmses)),
            "log_gain_spearman_rho": float(np.mean(rhos)),
            "synthetic_restoration_psnr_db": float(np.mean(psnrs)),
        }
    return out_stats


def make_gate_figure(vis: dict, split_res: dict, out_png: Path) -> None:
    fig = plt.figure(figsize=(13.0, 4.4), dpi=300)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.05, 1.05, 1.15])

    # Panel 1: Shadowed Input + zoom box around richest text+shadow boundary region
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(vis["inp"])
    ax0.set_title("(a) Shadowed Input")
    ax0.axis("off")

    # Panel 2: Predicted log-illumination gain map g_hat with colorbar
    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(vis["log_g"], cmap="inferno")
    ax1.set_title(r"(b) Predicted Log-Gain $\hat{g}$")
    ax1.axis("off")
    cb1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cb1.ax.tick_params(labelsize=7)

    # Panel 3: GatedStrokeRefiner M_gate with explicit [0, 1] colorbar
    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(vis["gate"], cmap="viridis", vmin=0.0, vmax=1.0)
    ax2.set_title(r"(c) Stroke Gate $M_{\mathrm{gate}}$")
    ax2.axis("off")
    cb2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb2.set_label("Gate activation [0, 1]", fontsize=8)
    cb2.ax.tick_params(labelsize=7)

    # Panel 4: Quantitative 3-region comparison (mean M_gate & applied |M_gate * delta|)
    ax3 = fig.add_subplot(gs[0, 3])
    g3 = split_res["gate_3region_activation"]
    r3 = split_res["applied_residual_magnitude_3region"]
    cats = ["Text\nonly", "Text +\nShadow bnd.", "Paper\nonly"]
    g_means = [g3["text_only"]["mean"], g3["text_plus_shadow_boundary"]["mean"], g3["paper_only_nontext"]["mean"]]
    r_means = [r3["text_only"]["mean"] * 100, r3["text_plus_shadow_boundary"]["mean"] * 100, r3["paper_only_nontext"]["mean"] * 100]
    x = np.arange(3)
    w = 0.36
    ax3.bar(x - w / 2, g_means, width=w, color="#4C78A8", label=r"Mean $M_{\mathrm{gate}}$")
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats, fontsize=8)
    ax3.set_ylabel(r"Mean $M_{\mathrm{gate}}$ activation", color="#4C78A8", fontsize=8)
    ax3.set_ylim(0, max(g_means) * 1.35 + 0.05)
    ax3.grid(axis="y", alpha=0.25)

    ax3b = ax3.twinx()
    ax3b.bar(x + w / 2, r_means, width=w, color="#F58518", label=r"Applied $|M\odot\Delta|$ ($\times 10^{-2}$)")
    ax3b.set_ylabel(r"Applied $|M\odot\Delta|$ ($\times 10^{-2}$)", color="#F58518", fontsize=8)
    ax3b.set_ylim(0, max(r_means) * 1.35 + 0.05)
    ax3.set_title("(d) 3-Region Gate & Residual")

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=7)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.3: Physics illumination, 3-region Gate & calibration audit.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs-dir", type=str, default="results/runs")
    parser.add_argument("--max-pages-sd7k", type=int, default=150)
    parser.add_argument("--n-synth", type=int, default=50)
    parser.add_argument("--out-dir", type=str, default="results/eval_v2")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = ROOT_DIR / args.runs_dir
    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    a1_ckpt = runs_dir / f"A1_seed{args.seed}" / "last.pt"
    a4_ckpt = runs_dir / f"A4_seed{args.seed}" / "last.pt"
    model_a1 = load_model(a1_ckpt, device)
    model_a4 = load_model(a4_ckpt, device)

    splits_cfg = [
        ("sd7k_test", "data/sd7k_1024/test", args.max_pages_sd7k, True),
        ("kligler_test", "data/kligler/test", 0, False),
        ("kligler_train", "data/kligler/train", 0, False),
        ("jung_test", "data/jung/test", 0, False),
        ("jung_train", "data/jung/train", 0, False),
    ]

    real_results = {}
    vis_sample = None
    for slug, sp_dir, max_p, want_vis in splits_cfg:
        res, vis = evaluate_split(model_a4, sp_dir, device, max_pages=max_p, save_example=want_vis)
        real_results[slug] = res
        if want_vis and vis is not None:
            vis_sample = vis

    synth_results = evaluate_synthetic_illumination(
        model_a1, model_a4, "data/sd7k_1024/test", device, n_samples=args.n_synth
    )

    fig_path = out_dir / "fig_v2_gate_3region_analysis.png"
    if vis_sample is not None:
        make_gate_figure(vis_sample, real_results["sd7k_test"], fig_path)

    out_json = out_dir / "physics_gate_and_calibration_audit.json"
    summary = {
        "checkpoint_seed": args.seed,
        "real_splits": real_results,
        "synthetic_known_illumination": synth_results,
        "figure": str(fig_path.relative_to(ROOT_DIR)) if vis_sample is not None else None,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ PHASE 1.3: PHYSICS, GATE & CALIBRATION SUMMARY ================")
    print("Synthetic known-illumination test (N=50):")
    for m, s in synth_results.items():
        print(f"  {m}: log_gain Spearman rho={s['log_gain_spearman_rho']:.3f}, MAE={s['log_gain_mae']:.3f}, PSNR={s['synthetic_restoration_psnr_db']:.2f} dB")

    print("\nReal splits (A4_seed42):")
    for slug, r in real_results.items():
        g3 = r["gate_3region_activation"]
        e3 = r["applied_residual_magnitude_3region"]
        ink = r["dark_ink_shift_a4_vs_stage1"]
        cal = r["global_calibration_psnr_diagnostic"]
        print(f"  [{slug}] gain vs GT/In rho={r['illum_gain_vs_gt_ratio']['spearman_rho']['mean']:.3f}")
        print(f"    Gate mean  : text={g3['text_only']['mean']:.3f}, text+sh={g3['text_plus_shadow_boundary']['mean']:.3f}, paper={g3['paper_only_nontext']['mean']:.3f}")
        print(f"    |M*d| mean : text={e3['text_only']['mean']:.4f}, text+sh={e3['text_plus_shadow_boundary']['mean']:.4f}, paper={e3['paper_only_nontext']['mean']:.4f}")
        print(f"    Dark ink   : |dL| mean={ink['abs_luma_shift_mean']['mean']:.4f}, p95={ink['abs_luma_shift_p95']['mean']:.4f}, signed={ink['signed_luma_shift_mean']['mean']:+.4f}")
        print(f"    Affine PSNR: raw={cal['a4_raw_psnr']['mean']:.2f} dB -> cal={cal['a4_affine_cal_psnr']['mean']:.2f} dB (gap={cal['a4_calibration_gap_db']:+.2f} dB)")

    print(f"\nSaved JSON  : {out_json}")
    if vis_sample is not None:
        print(f"Saved Figure: {fig_path}")


if __name__ == "__main__":
    main()
