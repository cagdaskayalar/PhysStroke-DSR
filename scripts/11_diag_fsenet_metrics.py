"""Diagnostic script for FSENet/DocShadow metric discrepancy and color/resolution check.

Runs three targeted checks:
  1) SD7K test (N=760): Four SSIM variants (skimage_default, gauss11_rgb,
     gray_default, gray_gauss11) + PSNR/RMSE/LPIPS for Input, FSENet, A0,
     A0_ssim, and A4 (seed=42).
  2) FSENet I/O & protocol diagnostics on Kligler test (N=28) and optional
     native-resolution check:
       - Raw pre-clamp output min/max, out-of-range fraction, per-channel RGB
         means vs Input and GT
       - BGR<->RGB swap test and [-1, 1] normalization test (to rule out
         channel-order or range bugs)
       - Native resolution (resize_long_side=None) vs 1024px comparison
  3) Visual contact sheet (results/diag_fsenet/kligler_visual_check.png):
     Side-by-side Input | FSENet | A4 | GT for the 6 worst FSENet-LPIPS
     Kligler test pages, annotated with per-image PSNR, SSIM, and LPIPS.

Usage (from PhysStroke-DSR repo root):
  python scripts/11_diag_fsenet_metrics.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth
"""
import argparse
import json
import sys
from pathlib import Path

import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
from src.metrics.visual_metrics import compute_pair_metrics
from src.models.physstroke_dsr import PhysStrokeDSR


def ssim_variants(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Compute four standard SSIM variants on HxWx3 float32 arrays in [0, 1]."""
    g = dict(
        data_range=1.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        win_size=11,
    )
    gt_gray = rgb2gray(gt)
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


def load_physstroke(ckpt_path: Path, device: torch.device):
    if not ckpt_path.exists():
        print(f"[SKIP] Checkpoint not found: {ckpt_path}")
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


@torch.no_grad()
def forward_fsenet(fsenet, x_crop: torch.Tensor, mode: str = "rgb_01"):
    """Run FSENet under different I/O conventions to rule out color/range mismatches.

    Modes:
      - 'rgb_01'   : standard [0, 1] RGB (current pipeline)
      - 'bgr_01'   : swap R<->B into FSENet and swap back
      - 'rgb_m11'  : map [0, 1] -> [-1, 1] into FSENet and map output back
    """
    inp = x_crop
    if mode == "bgr_01":
        inp = inp[:, [2, 1, 0], :, :]
    elif mode == "rgb_m11":
        inp = inp * 2.0 - 1.0

    _, _, oh, ow = inp.shape
    x_pad = pad_to_multiple(inp, mult=32)
    out = fsenet(x_pad)
    if isinstance(out, (list, tuple)):
        out = out[0]
    raw = out[:, :, :oh, :ow].float()

    if mode == "bgr_01":
        raw = raw[:, [2, 1, 0], :, :]
    elif mode == "rgb_m11":
        raw = (raw + 1.0) * 0.5

    return raw[0].cpu(), raw[0].clamp(0, 1).cpu()


@torch.no_grad()
def eval_ssim_variants_sd7k(
    split_dir: str,
    fsenet,
    models: dict,
    lpips_fn,
    device: torch.device,
    max_side: int | None = 1024,
    limit: int | None = None,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    active_names = ["Input", "FSENet"] + [k for k, m in models.items() if m is not None]
    metric_keys = ("psnr", "rmse", "lpips", "skimage_default", "gauss11_rgb", "gray_default", "gray_gauss11")
    store = {name: {k: [] for k in metric_keys} for name in active_names}

    raw_stats = {"min": [], "max": [], "frac_lt0": [], "frac_gt1": [], "rgb_mean_diff": []}

    total = len(ds) if limit is None else min(limit, len(ds))
    for idx, batch in enumerate(tqdm(loader, total=total, desc=f"SD7K (max_side={max_side})")):
        if limit is not None and idx >= limit:
            break
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        gt_hwc = gt_chw.permute(1, 2, 0).numpy()
        gt_lp = gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0

        preds = {}
        preds["Input"] = x[0, :, :oh, :ow].float().clamp(0, 1).cpu()

        fse_raw, fse_chw = forward_fsenet(fsenet, x[:, :, :oh, :ow], mode="rgb_01")
        preds["FSENet"] = fse_chw
        raw_stats["min"].append(float(fse_raw.min()))
        raw_stats["max"].append(float(fse_raw.max()))
        raw_stats["frac_lt0"].append(float((fse_raw < 0.0).float().mean()))
        raw_stats["frac_gt1"].append(float((fse_raw > 1.0).float().mean()))
        raw_stats["rgb_mean_diff"].append((fse_chw.mean(dim=(1, 2)) - gt_chw.mean(dim=(1, 2))).numpy().tolist())

        for name, m in models.items():
            if m is None:
                continue
            out = m(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu()
            preds[name] = out

        for name, pred_chw in preds.items():
            pred_hwc = pred_chw.permute(1, 2, 0).numpy()
            base = compute_pair_metrics(pred_hwc, gt_hwc)
            sv = ssim_variants(pred_hwc, gt_hwc)
            lp = float(lpips_fn(pred_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_lp).item())
            store[name]["psnr"].append(base["psnr"])
            store[name]["rmse"].append(base["rmse"])
            store[name]["lpips"].append(lp)
            for vk, vv in sv.items():
                store[name][vk].append(vv)

    summary = {
        "split": split_dir,
        "max_side": max_side,
        "n": total,
        "models": {name: {k: float(np.mean(v)) for k, v in d.items()} for name, d in store.items()},
        "fsenet_raw_io": {
            "global_min": float(np.min(raw_stats["min"])),
            "global_max": float(np.max(raw_stats["max"])),
            "mean_frac_lt0": float(np.mean(raw_stats["frac_lt0"])),
            "mean_frac_gt1": float(np.mean(raw_stats["frac_gt1"])),
            "mean_rgb_shift_pred_minus_gt": np.mean(raw_stats["rgb_mean_diff"], axis=0).tolist(),
        },
    }

    print(f"\n=== SD7K SSIM VARIANTS (N={total}, max_side={max_side}) ===")
    header = f"{'Model':10s} | {'PSNR':6s} | {'RMSE':5s} | {'LPIPS':6s} | {'sk_def':6s} | {'g11_rgb':7s} | {'gr_def':6s} | {'gr_g11':6s}"
    print(header)
    print("-" * len(header))
    for name in active_names:
        m = summary["models"][name]
        print(
            f"{name:10s} | {m['psnr']:6.2f} | {m['rmse']:5.2f} | {m['lpips']:6.4f} | "
            f"{m['skimage_default']:6.4f} | {m['gauss11_rgb']:7.4f} | "
            f"{m['gray_default']:6.4f} | {m['gray_gauss11']:6.4f}"
        )

    io = summary["fsenet_raw_io"]
    print(
        f"[FSENet raw I/O] min={io['global_min']:.4f}, max={io['global_max']:.4f}, "
        f"<0: {io['mean_frac_lt0']*100:.2f}%, >1: {io['mean_frac_gt1']*100:.2f}%, "
        f"RGB shift (pred-gt): {[round(v, 4) for v in io['mean_rgb_shift_pred_minus_gt']]}"
    )
    return summary


@torch.no_grad()
def diag_kligler_io_and_visuals(
    split_dir: str,
    fsenet,
    a4,
    lpips_fn,
    device: torch.device,
    out_dir: Path,
    max_side: int = 1024,
    num_vis: int = 6,
) -> dict:
    ds = PairedShadowDataset(
        split_dir=split_dir,
        is_train=False,
        crop_size=None,
        resize_long_side=max_side,
        augment=False,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    modes = ("rgb_01", "bgr_01", "rgb_m11")
    mode_metrics = {md: {"psnr": [], "gauss11_rgb": [], "skimage_default": [], "lpips": []} for md in modes}
    mode_rgb_shift = {md: [] for md in modes}
    in_lpips, a4_lpips = [], []

    vis_records = []

    for idx, batch in enumerate(tqdm(loader, desc=f"Kligler diag ({split_dir})")):
        x = batch["input"].to(device)
        y = batch["target"]
        oh, ow = int(batch["orig_h"][0]), int(batch["orig_w"][0])
        gt_chw = y[0].float().clamp(0, 1)
        gt_hwc = gt_chw.permute(1, 2, 0).numpy()
        gt_lp = gt_chw.unsqueeze(0).to(device) * 2.0 - 1.0

        inp_chw = x[0, :, :oh, :ow].float().clamp(0, 1).cpu()
        inp_lp = float(lpips_fn(inp_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_lp).item())
        in_lpips.append(inp_lp)

        a4_chw = a4(x)["pred"][0, :, :oh, :ow].float().clamp(0, 1).cpu() if a4 is not None else None
        a4_m, a4_sv, a4_lp = None, None, None
        if a4_chw is not None:
            a4_hwc = a4_chw.permute(1, 2, 0).numpy()
            a4_m = compute_pair_metrics(a4_hwc, gt_hwc)
            a4_sv = ssim_variants(a4_hwc, gt_hwc)
            a4_lp = float(lpips_fn(a4_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_lp).item())
            a4_lpips.append(a4_lp)

        fse_rgb_chw = None
        fse_rgb_m = None
        fse_rgb_sv = None
        fse_rgb_lp = None

        for md in modes:
            _, fse_chw = forward_fsenet(fsenet, x[:, :, :oh, :ow], mode=md)
            fse_hwc = fse_chw.permute(1, 2, 0).numpy()
            m = compute_pair_metrics(fse_hwc, gt_hwc)
            sv = ssim_variants(fse_hwc, gt_hwc)
            lp = float(lpips_fn(fse_chw.unsqueeze(0).to(device) * 2.0 - 1.0, gt_lp).item())
            mode_metrics[md]["psnr"].append(m["psnr"])
            mode_metrics[md]["gauss11_rgb"].append(sv["gauss11_rgb"])
            mode_metrics[md]["skimage_default"].append(sv["skimage_default"])
            mode_metrics[md]["lpips"].append(lp)
            mode_rgb_shift[md].append((fse_chw.mean(dim=(1, 2)) - gt_chw.mean(dim=(1, 2))).numpy().tolist())
            if md == "rgb_01":
                fse_rgb_chw = fse_chw
                fse_rgb_m = m
                fse_rgb_sv = sv
                fse_rgb_lp = lp

        vis_records.append({
            "idx": idx,
            "name": str(batch.get("name", [f"img_{idx}"])[0]) if "name" in batch else f"img_{idx}",
            "fse_lpips_minus_inp": fse_rgb_lp - inp_lp,
            "inp": inp_chw.permute(1, 2, 0).numpy(),
            "fse": fse_rgb_chw.permute(1, 2, 0).numpy(),
            "a4": a4_chw.permute(1, 2, 0).numpy() if a4_chw is not None else None,
            "gt": gt_hwc,
            "inp_lp": inp_lp,
            "fse_psnr": fse_rgb_m["psnr"],
            "fse_ssim": fse_rgb_sv["gauss11_rgb"],
            "fse_lp": fse_rgb_lp,
            "a4_psnr": a4_m["psnr"] if a4_m else None,
            "a4_ssim": a4_sv["gauss11_rgb"] if a4_sv else None,
            "a4_lp": a4_lp,
        })

    print(f"\n=== KLIGLER FSENET I/O MODE CHECK ({split_dir}, N={len(ds)}) ===")
    print(f"  Shadowed Input | LPIPS={np.mean(in_lpips):.4f}")
    if a4_lpips:
        print(f"  PhysStroke A4  | LPIPS={np.mean(a4_lpips):.4f}")
    out_modes = {}
    for md in modes:
        d = {k: float(np.mean(v)) for k, v in mode_metrics[md].items()}
        shift = np.mean(mode_rgb_shift[md], axis=0).tolist()
        d["rgb_shift_pred_minus_gt"] = shift
        out_modes[md] = d
        print(
            f"  FSENet ({md:7s}) | PSNR={d['psnr']:6.2f} | sk_def={d['skimage_default']:.4f} | "
            f"g11_rgb={d['gauss11_rgb']:.4f} | LPIPS={d['lpips']:.4f} | "
            f"RGB_shift={[round(v, 4) for v in shift]}"
        )

    # Save visual contact sheet of the 6 cases where FSENet LPIPS degrades most vs Input
    vis_records.sort(key=lambda r: r["fse_lpips_minus_inp"], reverse=True)
    chosen = vis_records[: min(num_vis, len(vis_records))]
    ncols = 4 if a4 is not None else 3
    fig, axes = plt.subplots(len(chosen), ncols, figsize=(4.2 * ncols, 3.6 * len(chosen)), dpi=150)
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_i, rec in enumerate(chosen):
        axes[row_i, 0].imshow(rec["inp"])
        axes[row_i, 0].set_title(f"{rec['name']}\nInput | LPIPS={rec['inp_lp']:.3f}", fontsize=9)
        axes[row_i, 1].imshow(rec["fse"])
        axes[row_i, 1].set_title(
            f"FSENet (rgb_01)\nPSNR={rec['fse_psnr']:.2f} | SSIMg={rec['fse_ssim']:.3f} | LPIPS={rec['fse_lp']:.3f}",
            fontsize=9,
        )
        if a4 is not None:
            axes[row_i, 2].imshow(rec["a4"])
            axes[row_i, 2].set_title(
                f"A4 (seed42)\nPSNR={rec['a4_psnr']:.2f} | SSIMg={rec['a4_ssim']:.3f} | LPIPS={rec['a4_lp']:.3f}",
                fontsize=9,
            )
            gt_col = 3
        else:
            gt_col = 2
        axes[row_i, gt_col].imshow(rec["gt"])
        axes[row_i, gt_col].set_title("Ground Truth", fontsize=9)

        for c in range(ncols):
            axes[row_i, c].axis("off")

    plt.tight_layout()
    vis_path = out_dir / "kligler_visual_check.png"
    fig.savefig(vis_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Kligler visual inspection grid to: {vis_path}")

    return {
        "split": split_dir,
        "n": len(ds),
        "input_lpips": float(np.mean(in_lpips)),
        "a4_lpips": float(np.mean(a4_lpips)) if a4_lpips else None,
        "fsenet_modes": out_modes,
        "visual_grid": str(vis_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Diagnose FSENet SSIM/LPIPS discrepancy and I/O conventions.")
    parser.add_argument("--fsenet-repo", type=str, default="external/DocShadow-SD7K")
    parser.add_argument("--fsenet-weight", type=str, required=True, help="Path to FSENet/DocShadow SD7K .pth weight")
    parser.add_argument("--a0-ckpt", type=str, default="checkpoints/A0_seed42/best.pt")
    parser.add_argument("--a0ssim-ckpt", type=str, default="checkpoints/A0_ssim_seed42/best.pt")
    parser.add_argument("--a4-ckpt", type=str, default="checkpoints/A4_seed42/best.pt")
    parser.add_argument("--sd7k-dir", type=str, default="data/sd7k_1024/test")
    parser.add_argument("--kligler-dir", type=str, default="data/kligler/test")
    parser.add_argument("--out-dir", type=str, default="results/diag_fsenet")
    parser.add_argument("--also-native-sd7k", action="store_true", help="Also run FSENet+A4 on SD7K with resize_long_side=None (native resolution).")
    parser.add_argument("--native-limit", type=int, default=None, help="Optional image cap for native-res check.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fsenet = load_fsenet(args.fsenet_repo, args.fsenet_weight, device)
    models = {
        "A0": load_physstroke(Path(args.a0_ckpt), device),
        "A0_ssim": load_physstroke(Path(args.a0ssim_ckpt), device),
        "A4": load_physstroke(Path(args.a4_ckpt), device),
    }
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()

    report = {}
    report["sd7k_1024"] = eval_ssim_variants_sd7k(
        args.sd7k_dir, fsenet, models, lpips_fn, device, max_side=1024
    )

    if args.also_native_sd7k:
        report["sd7k_native"] = eval_ssim_variants_sd7k(
            args.sd7k_dir,
            fsenet,
            {"A4": models["A4"]},
            lpips_fn,
            device,
            max_side=None,
            limit=args.native_limit,
        )

    if Path(args.kligler_dir).exists():
        report["kligler_diag"] = diag_kligler_io_and_visuals(
            args.kligler_dir, fsenet, models["A4"], lpips_fn, device, out_dir
        )

    out_json = out_dir / "diag_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full diagnostic JSON to: {out_json}")


if __name__ == "__main__":
    main()