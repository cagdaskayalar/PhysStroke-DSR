"""Two-part diagnostic script (no retraining required):

Part A — last.pt Sensitivity Analysis (k=5 seeds):
  Evaluates A0_ssim and A4 final-epoch checkpoints (last.pt) across all 5 splits
  (SD7K test, Kligler test/train, Jung test/train) to isolate whether SD7K seed
  variance or zero-shot trends are affected by 5-epoch best.pt checkpoint selection.

Part B — Page-Level Stratification by Shadow Severity & Chromatic Shift:
  On zero-shot Kligler (test+train, N=300) and Jung (test+train, N=87), computes
  per-page CIELAB shadow severity (p90 of max(0, L_gt - L_in)) and chromatic shift
  (mean sqrt((a_in - a_gt)^2 + (b_in - b_gt)^2)), stratifies pages into Low/Med/High
  tertiles, and reports 5-seed mean ΔPSNR and ΔSSIM (A4 - A0_ssim, and optionally
  A4 - FSENet) with page-level bootstrap 95% CIs and Spearman correlations.

Usage (from PhysStroke-DSR repo root):
  python scripts/14_diag_lastpt_and_stratified.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth
"""
import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from scipy import stats
from skimage.color import rgb2lab
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR

ALL_SPLITS = [
    "data/sd7k_1024/test",
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]
METRICS = ("psnr", "ssim", "rmse", "lpips")


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def load_physstroke(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        print(f"[SKIP] Missing checkpoint: {ckpt_path}")
        return None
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


def load_fsenet(repo_dir: str, weight_path: str, device: torch.device):
    repo_path = Path(repo_dir).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"DocShadow-SD7K repo not found at: {repo_path}")
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))

    from models import Model  # noqa: E402

    model = Model().to(device)
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    return model


def page_bootstrap_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5]).tolist()


@torch.no_grad()
def eval_split_single_model(model, split_dir: str, lpips_fn, device: torch.device, max_side: int = 1024) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    vals = {m: [] for m in METRICS}
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        pred_chw = model(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
        m = compute_pair_metrics(pred_chw.permute(1, 2, 0).numpy(), gt_chw.permute(1, 2, 0).numpy())
        lp = float(
            lpips_fn(
                pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0,
                gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0,
            ).item()
        )
        vals["psnr"].append(m["psnr"])
        vals["ssim"].append(m["ssim"])
        vals["rmse"].append(m["rmse"])
        vals["lpips"].append(lp)
    return {k: float(np.mean(v)) for k, v in vals.items()}


def run_part_a_lastpt(ckpt_dir: Path, seeds: list[int], lpips_fn, device: torch.device) -> dict:
    print("\n================ PART A: last.pt 5-SEED SENSITIVITY ================")
    per_seed = {"A0_ssim": {}, "A4": {}}
    for mname in ("A0_ssim", "A4"):
        for sd in seeds:
            ckpt_path = ckpt_dir / f"{mname}_seed{sd}" / "last.pt"
            model = load_physstroke(ckpt_path, device)
            if model is None:
                continue
            print(f">>> Evaluating {mname} last.pt (seed={sd})...")
            per_seed[mname][str(sd)] = {}
            for sp in ALL_SPLITS:
                if Path(sp).exists():
                    r = eval_split_single_model(model, sp, lpips_fn, device)
                    per_seed[mname][str(sd)][sp] = r
                    print(
                        f"  {sp:22s} | PSNR={r['psnr']:.2f} | SSIM={r['ssim']:.4f} | "
                        f"RMSE={r['rmse']:.2f} | LPIPS={r['lpips']:.4f}"
                    )

    matched_seeds = sorted(set(per_seed["A0_ssim"].keys()) & set(per_seed["A4"].keys()), key=lambda s: int(s))
    summary = {"matched_seeds": matched_seeds, "per_seed": per_seed, "splits": {}}
    if len(matched_seeds) < 2:
        print("[WARN] Fewer than 2 matched last.pt seeds found; skipping paired summary.")
        return summary

    k = len(matched_seeds)
    t_crit = float(stats.t.ppf(0.975, k - 1))
    print(f"\n=== PART A SUMMARY: last.pt (k={k} matched seeds: {matched_seeds}) ===")
    for sp in ALL_SPLITS:
        if sp not in per_seed["A0_ssim"][matched_seeds[0]]:
            continue
        sp_out = {}
        for metric in METRICS:
            b = np.array([per_seed["A0_ssim"][s][sp][metric] for s in matched_seeds], dtype=np.float64)
            p = np.array([per_seed["A4"][s][sp][metric] for s in matched_seeds], dtype=np.float64)
            diff = p - b
            mu_d = float(diff.mean())
            se_d = float(diff.std(ddof=1) / np.sqrt(k))
            ci = [mu_d - t_crit * se_d, mu_d + t_crit * se_d]
            _, p_pair = stats.ttest_rel(p, b)
            _, p_welch = stats.ttest_ind(p, b, equal_var=False)
            b_std, p_std = float(b.std(ddof=1)), float(p.std(ddof=1))
            b_iqr = float(np.percentile(b, 75) - np.percentile(b, 25))
            p_iqr = float(np.percentile(p, 75) - np.percentile(p, 25))
            _, bf_p = stats.levene(b, p, center="median")
            _, lev_p = stats.levene(b, p, center="mean")
            higher_better = metric in ("psnr", "ssim")
            wins = int(np.sum(diff > 0) if higher_better else np.sum(diff < 0))
            sp_out[metric] = {
                "a0_mean": float(b.mean()),
                "a0_std": b_std,
                "a0_iqr": b_iqr,
                "a4_mean": float(p.mean()),
                "a4_std": p_std,
                "a4_iqr": p_iqr,
                "delta": mu_d,
                "t_ci95": ci,
                "paired_p": float(p_pair),
                "welch_p": float(p_welch),
                "wins": f"{wins}/{k}",
                "std_ratio": float(b_std / p_std) if p_std > 0 else None,
                "iqr_ratio": float(b_iqr / p_iqr) if p_iqr > 0 else None,
                "bf_p": float(bf_p),
                "levene_p": float(lev_p),
            }
        summary["splits"][sp] = sp_out
        ps = sp_out["psnr"]
        ss = sp_out["ssim"]
        lp = sp_out["lpips"]
        sr = f"{ps['std_ratio']:.2f}x" if ps["std_ratio"] is not None else "inf"
        print(
            f"  {sp:22s} | PSNR: A0={ps['a0_mean']:.2f}±{ps['a0_std']:.2f} vs A4={ps['a4_mean']:.2f}±{ps['a4_std']:.2f} "
            f"(Δ={ps['delta']:+.2f}, p={ps['paired_p']:.4f}, stdR={sr}, BF={ps['bf_p']:.4f}, Lev={ps['levene_p']:.4f}) | "
            f"SSIM Δ={ss['delta']:+.4f} ({ss['wins']}) | LPIPS Δ={lp['delta']:+.4f} ({lp['wins']})"
        )
    return summary


@torch.no_grad()
def run_part_b_stratified(
    ckpt_dir: Path,
    seeds: list[int],
    fsenet,
    device: torch.device,
    max_side: int = 1024,
) -> dict:
    print("\n================ PART B: SHADOW SEVERITY & CHROMA STRATIFICATION ================")
    a0_models, a4_models = {}, {}
    for sd in seeds:
        m0 = load_physstroke(ckpt_dir / f"A0_ssim_seed{sd}" / "best.pt", device)
        m4 = load_physstroke(ckpt_dir / f"A4_seed{sd}" / "best.pt", device)
        if m0 is not None and m4 is not None:
            a0_models[sd] = m0
            a4_models[sd] = m4
    matched = sorted(a4_models.keys())
    print(f"Loaded {len(matched)}/{len(seeds)} matched best.pt seed pairs: {matched}")

    groups = {
        "Kligler_all": ["data/kligler/test", "data/kligler/train"],
        "Jung_all": ["data/jung/test", "data/jung/train"],
    }

    out = {"seeds": matched, "groups": {}}
    for gname, split_list in groups.items():
        records = []
        for sp in split_list:
            if not Path(sp).exists():
                continue
            ds = PairedShadowDataset(
                split_dir=sp,
                is_train=False,
                crop_size=None,
                resize_long_side=max_side,
                augment=False,
            )
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
            for idx, batch in enumerate(tqdm(loader, desc=f"Stratify {sp}")):
                x = batch["input"].to(device)
                y = batch["target"]
                oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
                gt_hwc = y[0].float().clamp(0, 1).permute(1, 2, 0).numpy()
                inp_hwc = x[0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()

                # CIELAB shadow severity & chromatic shift (Input vs GT)
                lab_gt = rgb2lab(gt_hwc)
                lab_in = rgb2lab(inp_hwc)
                dl_pos = np.maximum(0.0, lab_gt[..., 0] - lab_in[..., 0])
                p90_dl = float(np.percentile(dl_pos, 90))
                mean_dl = float(dl_pos.mean())
                mean_dab = float(np.sqrt((lab_in[..., 1] - lab_gt[..., 1]) ** 2 + (lab_in[..., 2] - lab_gt[..., 2]) ** 2).mean())

                a0_psnrs, a0_ssims, a4_psnrs, a4_ssims = [], [], [], []
                for sd in matched:
                    p0 = a0_models[sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                    p4 = a4_models[sd](x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                    m0 = compute_pair_metrics(p0, gt_hwc)
                    m4 = compute_pair_metrics(p4, gt_hwc)
                    a0_psnrs.append(m0["psnr"]); a0_ssims.append(m0["ssim"])
                    a4_psnrs.append(m4["psnr"]); a4_ssims.append(m4["ssim"])

                rec = {
                    "split": sp,
                    "idx": idx,
                    "p90_dL": p90_dl,
                    "mean_dL": mean_dl,
                    "mean_dab": mean_dab,
                    "a0_psnr": float(np.mean(a0_psnrs)),
                    "a4_psnr": float(np.mean(a4_psnrs)),
                    "a0_ssim": float(np.mean(a0_ssims)),
                    "a4_ssim": float(np.mean(a4_ssims)),
                    "d_psnr_a0": float(np.mean(a4_psnrs) - np.mean(a0_psnrs)),
                    "d_ssim_a0": float(np.mean(a4_ssims) - np.mean(a0_ssims)),
                }

                if fsenet is not None:
                    x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
                    out_fse = fsenet(x_fse)
                    if isinstance(out_fse, (list, tuple)):
                        out_fse = out_fse[0]
                    pf = out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
                    mf = compute_pair_metrics(pf, gt_hwc)
                    rec["fse_psnr"] = float(mf["psnr"])
                    rec["fse_ssim"] = float(mf["ssim"])
                    rec["d_psnr_fse"] = float(np.mean(a4_psnrs) - mf["psnr"])
                    rec["d_ssim_fse"] = float(np.mean(a4_ssims) - mf["ssim"])

                records.append(rec)

        if not records:
            continue

        g_out = {"n_pages": len(records), "axes": {}}
        print(f"\n=== STRATIFIED ANALYSIS: {gname} (N={len(records)} pages, 5-seed mean) ===")
        for axis_key, axis_lbl in (("p90_dL", "Shadow Severity (p90 ΔL*)"), ("mean_dab", "Chromatic Shift (mean Δab*)")):
            x_axis = np.array([r[axis_key] for r in records], dtype=np.float64)
            d_psnr_a0 = np.array([r["d_psnr_a0"] for r in records], dtype=np.float64)
            d_ssim_a0 = np.array([r["d_ssim_a0"] for r in records], dtype=np.float64)

            rho_p, p_rho_p = stats.spearmanr(x_axis, d_psnr_a0)
            rho_s, p_rho_s = stats.spearmanr(x_axis, d_ssim_a0)
            q33, q67 = np.percentile(x_axis, [33.333, 66.667])

            bins = [
                ("Low", x_axis <= q33),
                ("Medium", (x_axis > q33) & (x_axis <= q67)),
                ("High", x_axis > q67),
            ]
            print(f"\n  [{axis_lbl}] Spearman vs ΔPSNR(A4-A0): rho={rho_p:+.3f} (p={p_rho_p:.4f}) | vs ΔSSIM: rho={rho_s:+.3f} (p={p_rho_s:.4f})")
            axis_res = {
                "tertile_cuts": [float(q33), float(q67)],
                "spearman_dpsnr_a0": {"rho": float(rho_p), "p": float(p_rho_p)},
                "spearman_dssim_a0": {"rho": float(rho_s), "p": float(p_rho_s)},
                "tertiles": {},
            }
            for bname, mask in bins:
                sub_p = d_psnr_a0[mask]
                sub_s = d_ssim_a0[mask]
                sub_x = x_axis[mask]
                ci_p = page_bootstrap_ci(sub_p)
                ci_s = page_bootstrap_ci(sub_s)
                win_p = float(np.mean(sub_p > 0) * 100.0)
                t_res = {
                    "n": int(mask.sum()),
                    "range": [float(sub_x.min()), float(sub_x.max())],
                    "dpsnr_a0_mean": float(sub_p.mean()),
                    "dpsnr_a0_boot_ci95": ci_p,
                    "dpsnr_a0_win_pct": win_p,
                    "dssim_a0_mean": float(sub_s.mean()),
                    "dssim_a0_boot_ci95": ci_s,
                }
                line = (
                    f"    {bname:6s} (N={t_res['n']:3d}, {t_res['range'][0]:5.1f}–{t_res['range'][1]:5.1f}) | "
                    f"A4-A0: ΔPSNR={t_res['dpsnr_a0_mean']:+.2f} [{ci_p[0]:+.2f}, {ci_p[1]:+.2f}] ({win_p:4.1f}% wins) | "
                    f"ΔSSIM={t_res['dssim_a0_mean']:+.4f} [{ci_s[0]:+.4f}, {ci_s[1]:+.4f}]"
                )
                if fsenet is not None:
                    sub_fp = np.array([r["d_psnr_fse"] for r, m in zip(records, mask) if m], dtype=np.float64)
                    sub_fs = np.array([r["d_ssim_fse"] for r, m in zip(records, mask) if m], dtype=np.float64)
                    ci_fp = page_bootstrap_ci(sub_fp)
                    ci_fs = page_bootstrap_ci(sub_fs)
                    t_res["dpsnr_fse_mean"] = float(sub_fp.mean())
                    t_res["dpsnr_fse_boot_ci95"] = ci_fp
                    t_res["dssim_fse_mean"] = float(sub_fs.mean())
                    t_res["dssim_fse_boot_ci95"] = ci_fs
                    line += f" || A4-FSE: ΔPSNR={t_res['dpsnr_fse_mean']:+.2f} [{ci_fp[0]:+.2f}, {ci_fp[1]:+.2f}], ΔSSIM={t_res['dssim_fse_mean']:+.4f}"
                print(line)
                axis_res["tertiles"][bname] = t_res
            g_out["axes"][axis_key] = axis_res
        out["groups"][gname] = g_out
    return out


def main():
    parser = argparse.ArgumentParser(description="last.pt sensitivity + shadow/chroma stratified ΔPSNR analysis.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, default=None, help="Optional FSENet .pth weight to include A4-FSENet stratification.")
    parser.add_argument("--skip-part-a", action="store_true")
    parser.add_argument("--skip-part-b", action="store_true")
    parser.add_argument("--out", type=str, default="results/diag_lastpt_stratified/summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)

    report = {}
    if not args.skip_part_a:
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        report["part_a_lastpt"] = run_part_a_lastpt(ckpt_dir, args.seeds, lpips_fn, device)

    if not args.skip_part_b:
        fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device) if args.fsenet_weight else None
        report["part_b_stratified"] = run_part_b_stratified(ckpt_dir, args.seeds, fsenet, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved combined diagnostic JSON to: {out_path}")


if __name__ == "__main__":
    main()