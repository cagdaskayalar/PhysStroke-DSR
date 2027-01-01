"""Phase 2.3 + 2.4 Evaluation: Stage-2 Isolation (A2, A3, A2_pol_only, A4) & Crop-Scale (512px / A4-FT).

Evaluates all trained Phase 2.3 & 2.4 checkpoints under the identical [0, 1] RGB
reflect-pad-to-32 protocol across:
  - SD7K test full (N=760, C=73) + SD7K leakage-free subset (d_min > 8, N=461, C=42)
  - Kligler test (N=28) & Kligler train (N=272)
  - Jung test (N=20) & Jung train (N=67)

Reports PSNR, SSIM (sk_def), AlexNet-LPIPS, VGG-LPIPS, Sobel edge correlation (edge_r),
and affine-calibrated PSNR (psnr_cal) to quantify both stroke fidelity and global
tone/crop-scale effects. Saves `results/eval_v2/phase2_3_4_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x


def load_model(ckpt_path: Path, device: torch.device) -> PhysStrokeDSR:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
        use_illum_prior=mcfg.get("use_illum_prior", None),
        use_mult_head=mcfg.get("use_mult_head", None),
        prior_ds_stride=mcfg.get("prior_ds_stride", 4),
        prior_pool_kernel=mcfg.get("prior_pool_kernel", 5),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def load_leakage_free_sd7k_stems(audit_npz: Path, test_npz: Path, tau: int = 8) -> set[str] | None:
    if not (audit_npz.exists() and test_npz.exists()):
        return None
    tr_bits = np.load(audit_npz)["gt_phash64"].astype(np.uint8)
    te_data = np.load(test_npz, allow_pickle=True)
    te_bits = te_data["gt_phash64"].astype(np.uint8)
    te_names = [Path(str(n)).stem for n in te_data["fnames"]]
    clean_stems = set()
    for i in range(len(te_names)):
        dists = np.count_nonzero(tr_bits != te_bits[i], axis=1)
        if int(dists.min()) > tau:
            clean_stems.add(te_names[i])
    return clean_stems


def sobel_edge_corr(pred: np.ndarray, gt: np.ndarray) -> float:
    p_l = 0.299 * pred[..., 0] + 0.587 * pred[..., 1] + 0.114 * pred[..., 2]
    g_l = 0.299 * gt[..., 0] + 0.587 * gt[..., 1] + 0.114 * gt[..., 2]
    px = p_l[:, 2:] - p_l[:, :-2]
    py = p_l[2:, :] - p_l[:-2, :]
    gx = g_l[:, 2:] - g_l[:, :-2]
    gy = g_l[2:, :] - g_l[:-2, :]
    pm = np.sqrt(px[1:-1, :] ** 2 + py[:, 1:-1] ** 2).ravel()
    gm = np.sqrt(gx[1:-1, :] ** 2 + gy[:, 1:-1] ** 2).ravel()
    pm -= pm.mean()
    gm -= gm.mean()
    denom = float(np.linalg.norm(pm) * np.linalg.norm(gm))
    return float(np.dot(pm, gm) / denom) if denom > 1e-12 else 0.0


def affine_calibrated_psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    cal = np.empty_like(pred)
    for c in range(3):
        x = pred[..., c].ravel()
        y = gt[..., c].ravel()
        xm, ym = x.mean(), y.mean()
        var = float(np.mean((x - xm) ** 2))
        a = float(np.mean((x - xm) * (y - ym)) / (var + 1e-8))
        b = ym - a * xm
        cal[..., c] = np.clip(a * pred[..., c] + b, 0.0, 1.0)
    mse = float(np.mean((cal - gt) ** 2))
    return 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))


@torch.no_grad()
def eval_model_on_split(
    model: PhysStrokeDSR,
    split_dir: str,
    device: torch.device,
    lp_alex,
    lp_vgg,
    clean_stems: set[str] | None = None,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=str(ROOT_DIR / split_dir),
        is_train=False,
        crop_size=None,
        resize_long_side=1024,
        augment=False,
    )
    keys = ("psnr", "psnr_cal", "ssim", "edge_r", "lpips_alex", "lpips_vgg")
    buf = {k: [] for k in keys}
    buf_c = {k: [] for k in keys}

    for i in range(len(ds)):
        item = ds[i]
        stem = item["stem"]
        h, w = int(item["orig_h"]), int(item["orig_w"])
        x = item["input"][:, :h, :w].unsqueeze(0).to(device)
        gt = item["target"][:, :h, :w].numpy().transpose(1, 2, 0).astype(np.float32)

        x_pad = pad_to_multiple(x, 32)
        pred_t = model(x_pad)["pred"][:, :, :h, :w].float().clamp(0.0, 1.0)
        pred = pred_t[0].cpu().numpy().transpose(1, 2, 0).astype(np.float32)

        mse = float(np.mean((pred - gt) ** 2))
        psnr = 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
        psnr_cal = affine_calibrated_psnr(pred, gt)
        ssim = float(skimage_ssim(pred, gt, data_range=1.0, channel_axis=2))
        edge_r = sobel_edge_corr(pred, gt)

        gt_t = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).to(device)
        p_norm = pred_t * 2.0 - 1.0
        g_norm = gt_t * 2.0 - 1.0
        va = float(lp_alex(p_norm, g_norm).item())
        vv = float(lp_vgg(p_norm, g_norm).item())

        vals = {
            "psnr": psnr,
            "psnr_cal": psnr_cal,
            "ssim": ssim,
            "edge_r": edge_r,
            "lpips_alex": va,
            "lpips_vgg": vv,
        }
        for k in keys:
            buf[k].append(vals[k])
        if clean_stems is not None and stem in clean_stems:
            for k in keys:
                buf_c[k].append(vals[k])

    res = {"n_pages": len(buf["psnr"])}
    for k in keys:
        res[k] = float(np.mean(buf[k]))
    if clean_stems is not None and buf_c["psnr"]:
        res["leakage_free_tau8"] = {"n_pages": len(buf_c["psnr"])}
        for k in keys:
            res["leakage_free_tau8"][k] = float(np.mean(buf_c[k]))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2.3 (Stage-2) & 2.4 (Crop-512) checkpoints.")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints_v2")
    parser.add_argument("--ckpt-name", type=str, default="last.pt")
    parser.add_argument("--out", type=str, default="results/eval_v2/phase2_3_4_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lp_alex = lpips.LPIPS(net="alex").to(device).eval()
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    clean_stems = load_leakage_free_sd7k_stems(
        ROOT_DIR / "results/eval_v2/sd7k_train_gt_phash64.npz",
        (ROOT_DIR / "results/cache_lastpt_npz/cache_sd7k_1024_test.npz" if (ROOT_DIR / "results/cache_lastpt_npz/cache_sd7k_1024_test.npz").exists() else ROOT_DIR / "results/eval_final_lastpt/cache_sd7k_1024_test.npz"),
        tau=8,
    )
    if clean_stems is not None:
        print(f"[INFO] Loaded SD7K leakage-free test subset (d_min > 8): {len(clean_stems)} pages")

    splits = [
        ("sd7k_test", "data/sd7k_1024/test"),
        ("kligler_test", "data/kligler/test"),
        ("kligler_train", "data/kligler/train"),
        ("jung_test", "data/jung/test"),
        ("jung_train", "data/jung/train"),
    ]

    # (group_label, list of candidate checkpoint dir names)
    variant_specs = [
        ("A2", [f"A2_seed{s}" for s in (7, 42, 123, 999, 2026)]),
        ("A3", [f"A3_seed{s}" for s in (7, 42, 123, 999, 2026)]),
        ("A2_pol_only", [f"A2_pol_only_seed{s}" for s in (7, 42, 123, 999, 2026)]),
        ("A4_256", [f"A4_seed{s}" for s in (7, 42, 123, 999, 2026)]),
        ("A4_ft512", [f"A4_seed{s}_ft512" for s in (7, 42, 123, 999, 2026)]),
        ("A4_crop512", [f"A4_seed{s}_crop512" for s in (7, 42, 123, 999, 2026)]),
    ]

    ckpt_root = ROOT_DIR / args.ckpt_dir
    keys = ("psnr", "psnr_cal", "ssim", "edge_r", "lpips_alex", "lpips_vgg")
    results = {}

    for var, tag_list in variant_specs:
        found = []
        for tag in tag_list:
            cp = ckpt_root / tag / args.ckpt_name
            if cp.exists():
                found.append((tag, cp))
        if not found:
            print(f"[SKIP] No checkpoints found for {var} in {ckpt_root}")
            continue

        var_res = {"tags": [t for t, _ in found], "per_run": {}, "summary": {}}
        for tag, cp in found:
            print(f"\n[EVAL] {tag} ({cp.name})")
            model = load_model(cp, device)
            r_res = {}
            for slug, sp_dir in tqdm(splits, desc=tag, leave=False):
                r_res[slug] = eval_model_on_split(
                    model,
                    sp_dir,
                    device,
                    lp_alex,
                    lp_vgg,
                    clean_stems=(clean_stems if slug == "sd7k_test" else None),
                )
            var_res["per_run"][tag] = r_res

        for slug, _ in splits:
            agg = {}
            for m in keys:
                vals = [var_res["per_run"][t][slug][m] for t, _ in found]
                agg[m] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                }
            if slug == "sd7k_test" and "leakage_free_tau8" in var_res["per_run"][found[0][0]][slug]:
                agg_c = {}
                for m in keys:
                    vals = [var_res["per_run"][t][slug]["leakage_free_tau8"][m] for t, _ in found]
                    agg_c[m] = {
                        "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    }
                agg["leakage_free_tau8"] = agg_c
            var_res["summary"][slug] = agg

        results[var] = var_res

    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n================ PHASE 2.3 + 2.4 SUMMARY (last.pt) ================")
    for var, vr in results.items():
        k = len(vr["tags"])
        s7 = vr["summary"]["sd7k_test"]
        lf = s7.get("leakage_free_tau8")
        jt = vr["summary"]["jung_test"]
        jr = vr["summary"]["jung_train"]
        kr = vr["summary"]["kligler_train"]
        lf_str = f" | Clean461={lf['psnr']['mean']:.2f}/{lf['ssim']['mean']:.4f}" if lf else ""
        print(
            f"{var:12s} (k={k}) | SD7K: {s7['psnr']['mean']:.2f}+/-{s7['psnr']['std']:.2f} dB, "
            f"SSIM={s7['ssim']['mean']:.4f}, EdgeR={s7['edge_r']['mean']:.4f}, LPvgg={s7['lpips_vgg']['mean']:.4f}{lf_str}"
        )
        print(
            f"             | Jung-te: {jt['psnr']['mean']:.2f} (cal {jt['psnr_cal']['mean']:.2f}) / {jt['ssim']['mean']:.4f} "
            f"| Jung-tr: {jr['psnr']['mean']:.2f} (cal {jr['psnr_cal']['mean']:.2f}) / {jr['ssim']['mean']:.4f} "
            f"| Klig-tr: {kr['psnr']['mean']:.2f} (cal {kr['psnr_cal']['mean']:.2f}), LPvgg={kr['lpips_vgg']['mean']:.4f}"
        )
    print(f"\nSaved JSON: {out_path}")


if __name__ == "__main__":
    main()
