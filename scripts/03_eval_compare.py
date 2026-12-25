"""Evaluate & Statistically Compare Checkpoints (PSNR, SSIM, RMSE, LPIPS + Paired Wilcoxon)."""
import argparse
import sys
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR


def bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def eval_checkpoint(ckpt_path: Path, split_dir: Path, device: torch.device, lpips_fn, max_side: int = 1024):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    model = PhysStrokeDSR(
        base_channels=cfg["model"]["base_channels"],
        num_blocks=tuple(cfg["model"]["num_blocks"]),
        use_illum_field=cfg["model"]["use_illum_field"],
        use_gated_stroke=cfg["model"]["use_gated_stroke"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = PairedShadowDataset(str(split_dir), is_train=False, crop_size=None, resize_long_side=max_side, augment=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    rows = []
    for batch in tqdm(loader, desc=ckpt_path.parent.name):
        x = batch["input"].to(device)
        y = batch["target"]
        h, w = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        stem = batch["stem"][0]

        pred = model(x)["pred"][0, :, :h, :w].float().clamp(0, 1)
        gt = y[0].float().clamp(0, 1).to(device)

        # LPIPS expects [-1, 1]
        lp = float(lpips_fn(pred.unsqueeze(0) * 2 - 1, gt.unsqueeze(0) * 2 - 1).item())
        m = compute_pair_metrics(pred.permute(1, 2, 0).cpu().numpy(), gt.permute(1, 2, 0).cpu().numpy())
        rows.append({"stem": stem, "psnr": m["psnr"], "ssim": m["ssim"], "rmse": m["rmse"], "lpips": lp})

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline checkpoint (e.g. checkpoints/A0_seed42/best.pt)")
    parser.add_argument("--proposed", type=str, required=True, help="Path to proposed checkpoint")
    parser.add_argument("--split-dir", type=str, default="data/sd7k_1024/test")
    parser.add_argument("--out-dir", type=str, default="results/eval_compare")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    base_p, prop_p = Path(args.baseline), Path(args.proposed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_base = eval_checkpoint(base_p, Path(args.split_dir), device, lpips_fn)
    df_prop = eval_checkpoint(prop_p, Path(args.split_dir), device, lpips_fn)

    merged = df_base.merge(df_prop, on="stem", suffixes=("_base", "_prop"))
    merged.to_csv(out_dir / f"{base_p.parent.name}_vs_{prop_p.parent.name}.csv", index=False)

    print("\n" + "=" * 78)
    print(f"Comparison on {args.split_dir} (N={len(merged)} images)")
    print(f"  Baseline : {base_p.parent.name}")
    print(f"  Proposed : {prop_p.parent.name}")
    print("=" * 78)
    for metric, higher_better in [("psnr", True), ("ssim", True), ("rmse", False), ("lpips", False)]:
        b = merged[f"{metric}_base"].to_numpy()
        p = merged[f"{metric}_prop"].to_numpy()
        diff = p - b
        lo, hi = bootstrap_ci(diff)
        _, pval = wilcoxon(p, b, alternative="two-sided")
        wins = int(np.sum(p > b) if higher_better else np.sum(p < b))
        arrow = "↑" if higher_better else "↓"
        print(
            f"{metric.upper():<5} ({arrow}) | Base={b.mean():.4f} | Prop={p.mean():.4f} "
            f"| Δ={diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | Wins={wins}/{len(merged)} | p={pval:.2e}"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
