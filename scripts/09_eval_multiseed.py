"""Aggregate multi-seed evaluation (mean +- std) for A0_ssim vs A4 across SD7K, Kligler, and Jung."""
import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR


def load_ckpt(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    m = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", False),
        use_gated_stroke=mcfg.get("use_gated_stroke", False),
    ).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m


@torch.no_grad()
def eval_model_on_split(model, split_dir: str, lpips_fn, device: torch.device, max_side: int = 1024):
    ds = PairedShadowDataset(split_dir=split_dir, is_train=False, crop_size=None, resize_long_side=max_side, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    psnrs, ssims, rmses, lps = [], [], [], []
    for batch in loader:
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        pred_chw = model(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
        m = compute_pair_metrics(pred_chw.permute(1, 2, 0).numpy(), gt_chw.permute(1, 2, 0).numpy())
        lp = float(lpips_fn(pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0).item())
        psnrs.append(m["psnr"]); ssims.append(m["ssim"]); rmses.append(m["rmse"]); lps.append(lp)
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "rmse": float(np.mean(rmses)),
        "lpips": float(np.mean(lps)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--models", type=str, nargs="+", default=["A0_ssim", "A4"])
    parser.add_argument("--out", type=str, default="results/eval_multiseed/summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    splits = [
        "data/sd7k_1024/test",
        "data/kligler/test",
        "data/kligler/train",
        "data/jung/test",
        "data/jung/train",
    ]

    results = {}
    for model_name in args.models:
        results[model_name] = {"per_seed": {}, "mean_std": {}}
        for sd in args.seeds:
            ckpt_path = Path("checkpoints") / f"{model_name}_seed{sd}" / "best.pt"
            if not ckpt_path.exists():
                print(f"[SKIP] Missing checkpoint: {ckpt_path}")
                continue
            print(f"\n>>> Evaluating {model_name} (seed={sd})...")
            m = load_ckpt(ckpt_path, device)
            results[model_name]["per_seed"][str(sd)] = {}
            for sp in splits:
                if Path(sp).exists():
                    r = eval_model_on_split(m, sp, lpips_fn, device)
                    results[model_name]["per_seed"][str(sd)][sp] = r
                    print(f"  {sp:22s} | PSNR={r['psnr']:.2f} | SSIM={r['ssim']:.4f} | RMSE={r['rmse']:.2f} | LPIPS={r['lpips']:.4f}")

        print(f"\n=== MULTI-SEED SUMMARY: {model_name} ===")
        for sp in splits:
            vals = [results[model_name]["per_seed"][str(sd)][sp] for sd in args.seeds if str(sd) in results[model_name]["per_seed"] and sp in results[model_name]["per_seed"][str(sd)]]
            if not vals:
                continue
            agg = {}
            for k in ("psnr", "ssim", "rmse", "lpips"):
                arr = np.array([v[k] for v in vals], dtype=np.float64)
                agg[k] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
            results[model_name]["mean_std"][sp] = agg
            print(
                f"  {sp:22s} (k={len(vals)}) | "
                f"PSNR={agg['psnr']['mean']:.2f}±{agg['psnr']['std']:.2f} | "
                f"SSIM={agg['ssim']['mean']:.4f}±{agg['ssim']['std']:.4f} | "
                f"RMSE={agg['rmse']['mean']:.2f}±{agg['rmse']['std']:.2f} | "
                f"LPIPS={agg['lpips']['mean']:.4f}±{agg['lpips']['std']:.4f}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved multi-seed summary to: {out_path}")


if __name__ == "__main__":
    main()
