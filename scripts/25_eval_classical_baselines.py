"""Phase 3.1: Classical Document Shadow Removal Baselines under Identical Protocol.

Implements two established training-free classical baselines:
  1. Jung et al. (ACCV 2018) Water-Filling (`jung_wf`):
     Vectorized iterative water-filling algorithm estimating the smooth shading
     surface over inverted document luminance/RGB, followed by illumination-ratio
     compensation.
  2. Bako et al. (ACCV 2016) Local/Global Background Division (`bako_bg`):
     Estimates local background color via morphological closing + median smoothing
     and global paper white via high-percentile background pixels, then applies
     ratio normalization.

Evaluates strictly under the identical [0, 1] RGB 1024px protocol across all 5 splits
+ SD7K leakage-free subset (d_min > 8, N=461, C=42), saving per-sample metrics
(.npz) and summary JSON (`results/eval_v2/phase3_classical_baselines.json`).

Tip: Pass `--device cpu` to run in parallel while your GPU is busy training Phase 2.3/2.4.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import lpips
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset


def jung_water_filling(img_rgb_01: np.ndarray, scale: float = 0.2, n_iters: int = 2500, eta: float = 0.22) -> np.ndarray:
    """Vectorized Jung et al. (ACCV 2018) Water-Filling document shadow removal.

    Works on downsampled resolution (default 0.2x as in Jung et al.) to estimate
    the smooth shading/background map S(x, y) by pouring water onto the terrain
    and iteratively diffusing excess water to 4-neighbors, then upsamples S and
    normalizes each channel: out = clip(ref * img / (S + eps), 0, 1).
    """
    h, w, _ = img_rgb_01.shape
    sh = max(32, int(round(h * scale)))
    sw = max(32, int(round(w * scale)))
    small = cv2.resize(img_rgb_01.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)

    # Water-filling on each RGB channel (per-channel shading envelope)
    shading_small = np.empty_like(small)
    for c in range(3):
        G = small[..., c].copy()
        W = np.zeros_like(G)
        for _ in range(n_iters):
            H = G + W
            # Pour water at global peak to fill valleys smoothly (Jung et al. Eq. 1-4)
            h_max = float(H.max())
            # 4-neighbor height differences
            up = np.pad(H[:-1, :], ((1, 0), (0, 0)), mode="edge")
            dn = np.pad(H[1:, :], ((0, 1), (0, 0)), mode="edge")
            lt = np.pad(H[:, :-1], ((0, 0), (1, 0)), mode="edge")
            rt = np.pad(H[:, 1:], ((0, 0), (0, 1)), mode="edge")
            flow = eta * ((up - H) + (dn - H) + (lt - H) + (rt - H))
            # Pouring term proportional to deficit from peak
            pour = np.exp(-5.0 * (h_max - H)) * 0.002
            W = np.maximum(0.0, W + flow + pour)
        S_c = np.clip(G + W, 1e-3, 1.5)
        # Smooth residual ripples
        S_c = cv2.GaussianBlur(S_c, (0, 0), sigmaX=1.5)
        shading_small[..., c] = S_c

    shading = cv2.resize(shading_small, (w, h), interpolation=cv2.INTER_CUBIC)
    # Global target paper white (95th percentile of estimated shading per channel)
    ref = np.percentile(shading.reshape(-1, 3), 95, axis=0).astype(np.float32)
    ref = np.clip(ref, 0.70, 0.98)
    out = img_rgb_01 * (ref[None, None, :] / np.maximum(shading, 0.05))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def bako_bg_division(img_rgb_01: np.ndarray, morph_k: int = 31) -> np.ndarray:
    """Classical Bako et al. (ACCV 2016)-style local/global background ratio normalization.

    Suppresses dark text strokes via morphological dilation + median filtering to
    estimate the local illumination background B_loc, estimates global unshadowed
    paper color B_glob from the 95th percentile of B_loc, and normalizes via
    out = clip(I * B_glob / max(B_loc, eps), 0, 1).
    """
    u8 = np.clip(img_rgb_01 * 255.0, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    bg = np.empty_like(img_rgb_01, dtype=np.float32)
    for c in range(3):
        dil = cv2.dilate(u8[..., c], kernel)
        med = cv2.medianBlur(dil, 21)
        bg[..., c] = med.astype(np.float32) / 255.0
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=5.0)
    b_glob = np.percentile(bg.reshape(-1, 3), 95, axis=0).astype(np.float32)
    b_glob = np.clip(b_glob, 0.70, 0.98)
    out = img_rgb_01 * (b_glob[None, None, :] / np.maximum(bg, 0.05))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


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


def load_leakage_free_sd7k_stems(tau: int = 8) -> set[str] | None:
    audit_npz = ROOT_DIR / "results/eval_v2/sd7k_train_gt_phash64.npz"
    test_npz = ROOT_DIR / "results/cache_lastpt_npz/cache_sd7k_1024_test.npz"
    if not test_npz.exists():
        test_npz = ROOT_DIR / "results/eval_final_lastpt/cache_sd7k_1024_test.npz"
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


METHODS = {
    "jung_wf": jung_water_filling,
    "bako_bg": bako_bg_division,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical document shadow removal baselines.")
    parser.add_argument("--methods", type=str, nargs="+", default=["jung_wf", "bako_bg"], choices=list(METHODS.keys()))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", type=str, default="results/eval_v2/phase3_classical_baselines.json")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] LPIPS device={device} (classical algorithms run on CPU)")

    lp_alex = lpips.LPIPS(net="alex").to(device).eval()
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    clean_stems = load_leakage_free_sd7k_stems(tau=8)
    if clean_stems is not None:
        print(f"[INFO] Loaded SD7K leakage-free test subset (d_min > 8): {len(clean_stems)} pages")

    splits = [
        ("sd7k_test", "data/sd7k_1024/test"),
        ("kligler_test", "data/kligler/test"),
        ("kligler_train", "data/kligler/train"),
        ("jung_test", "data/jung/test"),
        ("jung_train", "data/jung/train"),
    ]

    cache_dir = ROOT_DIR / "results/eval_v2/external_caches"
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for mname in args.methods:
        fn = METHODS[mname]
        results[mname] = {}
        print(f"\n================ Classical Baseline: {mname} ================")
        for slug, sp_dir in splits:
            ds = PairedShadowDataset(
                split_dir=str(ROOT_DIR / sp_dir),
                is_train=False,
                crop_size=None,
                resize_long_side=1024,
                augment=False,
            )
            stems, psnrs, psnr_cals, ssims, lpa, lpv, times_ms = [], [], [], [], [], [], []
            clean_mask = []

            for i in tqdm(range(len(ds)), desc=f"{mname}/{slug}", leave=False):
                item = ds[i]
                stem = item["stem"]
                h, w = int(item["orig_h"]), int(item["orig_w"])
                inp = item["input"][:, :h, :w].numpy().transpose(1, 2, 0).astype(np.float32)
                gt = item["target"][:, :h, :w].numpy().transpose(1, 2, 0).astype(np.float32)

                t0 = time.perf_counter()
                pred = fn(inp)
                dt_ms = (time.perf_counter() - t0) * 1000.0

                mse = float(np.mean((pred - gt) ** 2))
                psnr = 100.0 if mse < 1e-12 else float(10.0 * np.log10(1.0 / mse))
                pcal = affine_calibrated_psnr(pred, gt)
                ssim = float(skimage_ssim(pred, gt, data_range=1.0, channel_axis=2))

                with torch.no_grad():
                    pt = torch.from_numpy(pred.transpose(2, 0, 1)).unsqueeze(0).to(device) * 2.0 - 1.0
                    gt_t = torch.from_numpy(gt.transpose(2, 0, 1)).unsqueeze(0).to(device) * 2.0 - 1.0
                    va = float(lp_alex(pt, gt_t).item())
                    vv = float(lp_vgg(pt, gt_t).item())

                stems.append(stem)
                psnrs.append(psnr)
                psnr_cals.append(pcal)
                ssims.append(ssim)
                lpa.append(va)
                lpv.append(vv)
                times_ms.append(dt_ms)
                clean_mask.append(bool(clean_stems is not None and slug == "sd7k_test" and stem in clean_stems))

            np.savez_compressed(
                cache_dir / f"cache_{mname}_{slug}.npz",
                stems=np.array(stems),
                psnr=np.array(psnrs, dtype=np.float32),
                psnr_cal=np.array(psnr_cals, dtype=np.float32),
                ssim=np.array(ssims, dtype=np.float32),
                lpips_alex=np.array(lpa, dtype=np.float32),
                lpips_vgg=np.array(lpv, dtype=np.float32),
                time_ms=np.array(times_ms, dtype=np.float32),
            )

            entry = {
                "n_pages": len(psnrs),
                "psnr": float(np.mean(psnrs)),
                "psnr_cal": float(np.mean(psnr_cals)),
                "ssim": float(np.mean(ssims)),
                "lpips_alex": float(np.mean(lpa)),
                "lpips_vgg": float(np.mean(lpv)),
                "mean_ms": float(np.mean(times_ms)),
            }
            if slug == "sd7k_test" and any(clean_mask):
                cm = np.array(clean_mask, dtype=bool)
                entry["leakage_free_tau8"] = {
                    "n_pages": int(cm.sum()),
                    "psnr": float(np.mean(np.array(psnrs)[cm])),
                    "psnr_cal": float(np.mean(np.array(psnr_cals)[cm])),
                    "ssim": float(np.mean(np.array(ssims)[cm])),
                    "lpips_alex": float(np.mean(np.array(lpa)[cm])),
                    "lpips_vgg": float(np.mean(np.array(lpv)[cm])),
                }
            results[mname][slug] = entry
            lf_str = ""
            if "leakage_free_tau8" in entry:
                lf = entry["leakage_free_tau8"]
                lf_str = f" | Clean-461: {lf['psnr']:.2f} dB / {lf['ssim']:.4f}"
            print(
                f"  {slug:14s} (N={entry['n_pages']:3d}) | PSNR={entry['psnr']:5.2f} (cal {entry['psnr_cal']:5.2f}) "
                f"| SSIM={entry['ssim']:.4f} | LP-Alex={entry['lpips_alex']:.4f} | LP-VGG={entry['lpips_vgg']:.4f} "
                f"| {entry['mean_ms']:.0f}ms{lf_str}"
            )

    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
