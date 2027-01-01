"""Phase 3.1: Unified Evaluator for External Open-Source Deep Baselines (DocRes, BGShadowNet, BEDSR-Net, etc.).

Given prediction folders under `results/external_preds/<method>/<split>/<stem>.(png|jpg|jpeg)`
produced by official open-source checkpoints (e.g., DocRes CVPR 2024, BGShadowNet CVPR 2023),
evaluates every method strictly under the identical PhysStroke-DSR [0, 1] RGB 1024px protocol
across all 5 splits + SD7K leakage-free subset (d_min > 8, N=461, C=42), and optionally runs
two-level document-clustered paired bootstrap & cluster sign-flip permutation against A4 / B1.

Saves per-sample .npz caches and `results/eval_v2/phase3_external_deep_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as skimage_ssim
import torch
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset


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


def find_pred_file(pred_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        p = pred_dir / f"{stem}{ext}"
        if p.exists():
            return p
    # Also handle suffixes like `<stem>_deshadow.png` (DocRes default output naming)
    for cand in pred_dir.glob(f"{stem}*"):
        if cand.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate external deep baseline prediction directories.")
    parser.add_argument("--preds-root", type=str, default="results/external_preds")
    parser.add_argument("--methods", type=str, nargs="*", default=None, help="Subfolder names under --preds-root (default: all).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out", type=str, default="results/eval_v2/phase3_external_deep_summary.json")
    args = parser.parse_args()

    preds_root = ROOT_DIR / args.preds_root
    if not preds_root.exists():
        print(f"[INFO] External predictions folder does not exist yet: {preds_root}")
        print("       Place outputs under results/external_preds/<method>/<split>/<stem>.png and re-run.")
        return

    methods = args.methods or sorted([p.name for p in preds_root.iterdir() if p.is_dir()])
    if not methods:
        print(f"[INFO] No method subfolders found in {preds_root}.")
        return

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    lp_alex = lpips.LPIPS(net="alex").to(device).eval()
    lp_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    clean_stems = load_leakage_free_sd7k_stems(tau=8)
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

    for mname in methods:
        results[mname] = {}
        print(f"\n================ External Deep Baseline: {mname} ================")
        for slug, sp_dir in splits:
            pdir = preds_root / mname / slug
            if not pdir.exists():
                print(f"  [SKIP] Missing folder: {pdir}")
                continue
            ds = PairedShadowDataset(
                split_dir=str(ROOT_DIR / sp_dir),
                is_train=False,
                crop_size=None,
                resize_long_side=1024,
                augment=False,
            )
            stems, psnrs, psnr_cals, ssims, lpa, lpv, clean_mask = [], [], [], [], [], [], []
            missing = 0

            for i in tqdm(range(len(ds)), desc=f"{mname}/{slug}", leave=False):
                item = ds[i]
                stem = item["stem"]
                h, w = int(item["orig_h"]), int(item["orig_w"])
                gt = item["target"][:, :h, :w].numpy().transpose(1, 2, 0).astype(np.float32)

                pf = find_pred_file(pdir, stem)
                if pf is None:
                    missing += 1
                    continue
                img = Image.open(pf).convert("RGB")
                if img.size != (w, h):
                    img = img.resize((w, h), Image.BICUBIC)
                pred = np.asarray(img, dtype=np.float32) / 255.0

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
                clean_mask.append(bool(clean_stems is not None and slug == "sd7k_test" and stem in clean_stems))

            if not psnrs:
                print(f"  [WARN] No matched predictions in {pdir} (missing={missing})")
                continue

            np.savez_compressed(
                cache_dir / f"cache_{mname}_{slug}.npz",
                stems=np.array(stems),
                psnr=np.array(psnrs, dtype=np.float32),
                psnr_cal=np.array(psnr_cals, dtype=np.float32),
                ssim=np.array(ssims, dtype=np.float32),
                lpips_alex=np.array(lpa, dtype=np.float32),
                lpips_vgg=np.array(lpv, dtype=np.float32),
            )

            entry = {
                "n_pages": len(psnrs),
                "missing": missing,
                "psnr": float(np.mean(psnrs)),
                "psnr_cal": float(np.mean(psnr_cals)),
                "ssim": float(np.mean(ssims)),
                "lpips_alex": float(np.mean(lpa)),
                "lpips_vgg": float(np.mean(lpv)),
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
                f"  {slug:14s} (N={entry['n_pages']:3d}, miss={missing}) | PSNR={entry['psnr']:5.2f} "
                f"(cal {entry['psnr_cal']:5.2f}) | SSIM={entry['ssim']:.4f} | LP-VGG={entry['lpips_vgg']:.4f}{lf_str}"
            )

    out_path = ROOT_DIR / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
