"""Aggregate multi-seed evaluation (mean +- std, median, IQR, Brown-Forsythe & Levene variance tests)
for A0_ssim vs A4 across SD7K, Kligler, and Jung.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import levene

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SPLITS = [
    "data/sd7k_1024/test",
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]
METRICS = ("psnr", "ssim", "rmse", "lpips")


def load_ckpt(path: Path, device):
    import torch
    from src.models.physstroke_dsr import PhysStrokeDSR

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


def eval_model_on_split(model, split_dir: str, lpips_fn, device, max_side: int = 1024):
    import torch
    from torch.utils.data import DataLoader
    from src.datasets.paired_dataset import PairedShadowDataset
    from src.metrics.visual_metrics import compute_pair_metrics

    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    psnrs, ssims, rmses, lps = [], [], [], []
    with torch.no_grad():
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
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            rmses.append(m["rmse"])
            lps.append(lp)
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "rmse": float(np.mean(rmses)),
        "lpips": float(np.mean(lps)),
    }


def summarize_array(arr: np.ndarray) -> dict:
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def compute_and_print_stats(results: dict, models: list, seeds: list):
    seed_strs = [str(s) for s in seeds]

    for model_name in models:
        if model_name not in results:
            continue
        results[model_name]["mean_std"] = {}
        print(f"\n=== MULTI-SEED SUMMARY: {model_name} ===")
        for sp in SPLITS:
            vals = [
                results[model_name]["per_seed"][sd][sp]
                for sd in seed_strs
                if sd in results[model_name]["per_seed"] and sp in results[model_name]["per_seed"][sd]
            ]
            if not vals:
                continue
            agg = {}
            for k in METRICS:
                arr = np.array([v[k] for v in vals], dtype=np.float64)
                agg[k] = summarize_array(arr)
            results[model_name]["mean_std"][sp] = agg
            print(
                f"  {sp:22s} (k={len(vals)}) | "
                f"PSNR={agg['psnr']['mean']:.2f}±{agg['psnr']['std']:.2f} (IQR={agg['psnr']['iqr']:.2f}) | "
                f"SSIM={agg['ssim']['mean']:.4f}±{agg['ssim']['std']:.4f} (IQR={agg['ssim']['iqr']:.4f}) | "
                f"RMSE={agg['rmse']['mean']:.2f}±{agg['rmse']['std']:.2f} (IQR={agg['rmse']['iqr']:.2f}) | "
                f"LPIPS={agg['lpips']['mean']:.4f}±{agg['lpips']['std']:.4f} (IQR={agg['lpips']['iqr']:.4f})"
            )

    if len(models) >= 2 and models[0] in results and models[1] in results:
        base_m, prop_m = models[0], models[1]
        comp_key = f"{prop_m}_vs_{base_m}"
        results["variance_comparison"] = {comp_key: {}}
        print(f"\n=== VARIANCE & SPREAD TESTS: {prop_m} vs {base_m} (Brown-Forsythe & Levene) ===")
        for sp in SPLITS:
            b_vals = [
                results[base_m]["per_seed"][sd][sp]
                for sd in seed_strs
                if sd in results[base_m]["per_seed"] and sp in results[base_m]["per_seed"][sd]
            ]
            p_vals = [
                results[prop_m]["per_seed"][sd][sp]
                for sd in seed_strs
                if sd in results[prop_m]["per_seed"] and sp in results[prop_m]["per_seed"][sd]
            ]
            if len(b_vals) < 2 or len(p_vals) < 2:
                continue
            sp_comp = {}
            for k in METRICS:
                b_arr = np.array([v[k] for v in b_vals], dtype=np.float64)
                p_arr = np.array([v[k] for v in p_vals], dtype=np.float64)
                b_std = float(b_arr.std(ddof=1))
                p_std = float(p_arr.std(ddof=1))
                b_iqr = float(np.percentile(b_arr, 75) - np.percentile(b_arr, 25))
                p_iqr = float(np.percentile(p_arr, 75) - np.percentile(p_arr, 25))
                bf_stat, bf_p = levene(b_arr, p_arr, center="median")
                lv_stat, lv_p = levene(b_arr, p_arr, center="mean")
                sp_comp[k] = {
                    "n_base": int(len(b_arr)),
                    "n_prop": int(len(p_arr)),
                    "mean_diff": float(p_arr.mean() - b_arr.mean()),
                    "std_base": b_std,
                    "std_prop": p_std,
                    "std_ratio_base_over_prop": float(b_std / p_std) if p_std > 0 else None,
                    "iqr_base": b_iqr,
                    "iqr_prop": p_iqr,
                    "iqr_ratio_base_over_prop": float(b_iqr / p_iqr) if p_iqr > 0 else None,
                    "brown_forsythe_stat": float(bf_stat),
                    "brown_forsythe_p": float(bf_p),
                    "levene_mean_stat": float(lv_stat),
                    "levene_mean_p": float(lv_p),
                }
            results["variance_comparison"][comp_key][sp] = sp_comp
            ps = sp_comp["psnr"]
            rm = sp_comp["rmse"]
            ss = sp_comp["ssim"]
            sr_psnr = f"{ps['std_ratio_base_over_prop']:.2f}x" if ps["std_ratio_base_over_prop"] is not None else "inf"
            sr_rmse = f"{rm['std_ratio_base_over_prop']:.2f}x" if rm["std_ratio_base_over_prop"] is not None else "inf"
            print(
                f"  {sp:22s} | "
                f"PSNR stdRatio={sr_psnr} (BF p={ps['brown_forsythe_p']:.4f}, Lev p={ps['levene_mean_p']:.4f}) | "
                f"RMSE stdRatio={sr_rmse} (BF p={rm['brown_forsythe_p']:.4f}) | "
                f"SSIM BF p={ss['brown_forsythe_p']:.4f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--models", type=str, nargs="+", default=["A0_ssim", "A4"])
    parser.add_argument("--out", type=str, default="results/eval_multiseed/summary.json")
    parser.add_argument(
        "--from-json",
        type=str,
        default=None,
        help="Optional existing summary.json to recompute IQR and Brown-Forsythe/Levene tests without GPU inference.",
    )
    args = parser.parse_args()

    if args.from_json:
        results = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        # Auto-detect seeds from JSON if user didn't pass matching ones
        first_model = next((m for m in args.models if m in results), None)
        if first_model:
            avail_seeds = [int(s) for s in results[first_model].get("per_seed", {}).keys()]
            seeds = [s for s in args.seeds if s in avail_seeds] or sorted(avail_seeds)
        else:
            seeds = args.seeds
        compute_and_print_stats(results, args.models, seeds)
    else:
        import lpips
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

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
                for sp in SPLITS:
                    if Path(sp).exists():
                        r = eval_model_on_split(m, sp, lpips_fn, device)
                        results[model_name]["per_seed"][str(sd)][sp] = r
                        print(
                            f"  {sp:22s} | PSNR={r['psnr']:.2f} | SSIM={r['ssim']:.4f} | "
                            f"RMSE={r['rmse']:.2f} | LPIPS={r['lpips']:.4f}"
                        )
        compute_and_print_stats(results, args.models, args.seeds)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved multi-seed summary to: {out_path}")


if __name__ == "__main__":
    main()