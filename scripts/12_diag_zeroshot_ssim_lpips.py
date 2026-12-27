"""Zero-shot sensitivity check: 4 SSIM variants + Dual-Backbone LPIPS (AlexNet & VGG)
for Input, deterministic FSENet/DocShadow, and 5-seed PhysStroke-DSR (A4) across all
four zero-shot splits (Kligler test/train, Jung test/train).

Usage (from PhysStroke-DSR repo root):
  python scripts/12_diag_zeroshot_ssim_lpips.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth
"""
import argparse
import json
import sys
from pathlib import Path

import lpips
import numpy as np
from scipy import stats
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.paired_dataset import PairedShadowDataset
from src.models.physstroke_dsr import PhysStrokeDSR

ZERO_SHOT_SPLITS = [
    "data/kligler/test",
    "data/kligler/train",
    "data/jung/test",
    "data/jung/train",
]
METRICS = ("skimage_default", "gauss11_rgb", "gray_default", "gray_gauss11", "lpips_alex", "lpips_vgg")


def ssim_variants(pred: np.ndarray, gt: np.ndarray, gt_gray: np.ndarray) -> dict:
    g = dict(
        data_range=1.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        win_size=11,
    )
    pr_gray = rgb2gray(pred)
    return {
        "skimage_default": float(ssim(gt, pred, channel_axis=2, data_range=1.0)),
        "gauss11_rgb": float(ssim(gt, pred, channel_axis=2, **g)),
        "gray_default": float(ssim(gt_gray, pr_gray, data_range=1.0)),
        "gray_gauss11": float(ssim(gt_gray, pr_gray, **g)),
    }


def pad_to_multiple(x: torch.Tensor, mult: int = 32) -> torch.Tensor:
    _, _, h, w = x.shape
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def load_a4(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        print(f"[SKIP] Missing checkpoint: {ckpt_path}")
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt.get("cfg", {}).get("model", {})
    model = PhysStrokeDSR(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", True),
        use_gated_stroke=mcfg.get("use_gated_stroke", True),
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


@torch.no_grad()
def evaluate_split(
    split_dir: str,
    fsenet,
    a4_models: dict,
    lpips_alex,
    lpips_vgg,
    device: torch.device,
    max_side: int = 1024,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    keys = ["Input", "FSENet"] + [f"A4_seed{s}" for s in a4_models]
    store = {k: {m: [] for m in METRICS} for k in keys}

    for batch in tqdm(loader, desc=f"Eval {split_dir}"):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])

        gt_chw = y[0].float().clamp(0, 1)
        gt_hwc = gt_chw.permute(1, 2, 0).numpy()
        gt_gray = rgb2gray(gt_hwc)
        gt_lp = gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0

        preds = {"Input": x[0, :, :oh, :ow].float().clamp(0, 1).cpu()}

        # FSENet (rgb_01)
        x_fse = pad_to_multiple(x[:, :, :oh, :ow], mult=32)
        out_fse = fsenet(x_fse)
        if isinstance(out_fse, (list, tuple)):
            out_fse = out_fse[0]
        preds["FSENet"] = out_fse[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        # 5-seed A4
        for sd, model in a4_models.items():
            preds[f"A4_seed{sd}"] = model(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()

        for name, pred_chw in preds.items():
            pred_hwc = pred_chw.permute(1, 2, 0).numpy()
            sv = ssim_variants(pred_hwc, gt_hwc, gt_gray)
            pred_lp = pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0
            la = float(lpips_alex(pred_lp, gt_lp).item())
            lv = float(lpips_vgg(pred_lp, gt_lp).item())
            for vk, vv in sv.items():
                store[name][vk].append(vv)
            store[name]["lpips_alex"].append(la)
            store[name]["lpips_vgg"].append(lv)

    # Aggregate means per model/seed
    means = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in store.items()}

    # Aggregate A4 across seeds + compare against deterministic FSENet
    seed_keys = [f"A4_seed{s}" for s in a4_models]
    a4_agg = {}
    a4_vs_fse = {}
    k_seeds = len(seed_keys)
    t_crit = float(stats.t.ppf(0.975, k_seeds - 1)) if k_seeds > 1 else 0.0

    for m in METRICS:
        vals = np.array([means[sk][m] for sk in seed_keys], dtype=np.float64)
        mu = float(vals.mean())
        sd = float(vals.std(ddof=1)) if k_seeds > 1 else 0.0
        a4_agg[m] = {"n": k_seeds, "mean": mu, "std": sd}

        fse_v = means["FSENet"][m]
        delta = mu - fse_v
        se = sd / np.sqrt(k_seeds) if k_seeds > 1 else 0.0
        ci95 = [delta - t_crit * se, delta + t_crit * se]
        higher_better = not m.startswith("lpips")
        wins = int(np.sum(vals > fse_v) if higher_better else np.sum(vals < fse_v))
        a4_vs_fse[m] = {
            "delta": delta,
            "t_ci95": ci95,
            "wins": f"{wins}/{k_seeds}",
        }

    print(f"\n=== {split_dir} (N={len(ds)}, A4 k={k_seeds}) ===")
    hdr = f"{'Model':14s} | {'sk_def':6s} | {'g11_rgb':7s} | {'gr_def':6s} | {'gr_g11':6s} | {'LP-Alex':7s} | {'LP-VGG':6s}"
    print(hdr)
    print("-" * len(hdr))
    for lbl in ("Input", "FSENet"):
        d = means[lbl]
        print(
            f"{lbl:14s} | {d['skimage_default']:6.4f} | {d['gauss11_rgb']:7.4f} | "
            f"{d['gray_default']:6.4f} | {d['gray_gauss11']:6.4f} | "
            f"{d['lpips_alex']:7.4f} | {d['lpips_vgg']:6.4f}"
        )
    print(
        f"{'A4 (5-seed)':14s} | {a4_agg['skimage_default']['mean']:6.4f} | {a4_agg['gauss11_rgb']['mean']:7.4f} | "
        f"{a4_agg['gray_default']['mean']:6.4f} | {a4_agg['gray_gauss11']['mean']:6.4f} | "
        f"{a4_agg['lpips_alex']['mean']:7.4f} | {a4_agg['lpips_vgg']['mean']:6.4f}"
    )
    print("  A4 (5-seed) - FSENet [95% t-CI] (seed wins):")
    for m in METRICS:
        c = a4_vs_fse[m]
        print(f"    {m:15s}: {c['delta']:+.4f} [{c['t_ci95'][0]:+.4f}, {c['t_ci95'][1]:+.4f}] ({c['wins']})")

    return {
        "n": len(ds),
        "k_seeds": k_seeds,
        "per_model_means": means,
        "a4_multiseed": a4_agg,
        "a4_vs_fsenet": a4_vs_fse,
    }


def main():
    parser = argparse.ArgumentParser(description="Zero-shot 4-variant SSIM + LPIPS (Alex & VGG) check.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 7, 999])
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--out", type=str, default="results/diag_fsenet/zeroshot_ssim_lpips_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)

    a4_models = {}
    for sd in args.seeds:
        m = load_a4(Path(args.ckpt_dir) / f"A4_seed{sd}" / "best.pt", device)
        if m is not None:
            a4_models[sd] = m
    if not a4_models:
        raise RuntimeError("No A4 checkpoints loaded. Check --ckpt-dir and --seeds.")
    print(f"Loaded {len(a4_models)}/{len(args.seeds)} A4 checkpoints: seeds={list(a4_models.keys())}")

    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()
    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    report = {}
    for sp in ZERO_SHOT_SPLITS:
        if Path(sp).exists():
            report[sp] = evaluate_split(sp, fsenet, a4_models, lpips_alex, lpips_vgg, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved zero-shot sensitivity JSON to: {out_path}")


if __name__ == "__main__":
    main()