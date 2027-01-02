"""CPU-only v2.0 figure generator (ZERO GPU / CUDA usage — safe to run while GPU trains!).

Generates / updates in paper/figures/:
  1. fig1_qualitative_comparison.png (6-column qualitative grid: Input | Bako BG | DocRes | A0_ssim | A4_crop512 | GT)
  2. fig6_ocr_comparison.png         (Option B: OCR Consistency Against Clean-GT Transcripts)

Usage (from repo root, zero GPU impact):
  python scripts/12_make_v2_figures_cpu.py
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

# Strictly hide CUDA devices so this script has ZERO GPU / VRAM footprint
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.physstroke_dsr import PhysStrokeDSR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_model_cpu(ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    mcfg = cfg["model"]
    # Support both v1.0.1 and v2.0 PhysStrokeDSR signatures gracefully
    kwargs = dict(
        base_channels=mcfg.get("base_channels", 32),
        num_blocks=tuple(mcfg.get("num_blocks", (2, 2, 4, 2))),
        use_illum_field=mcfg.get("use_illum_field", True),
        use_gated_stroke=mcfg.get("use_gated_stroke", True),
    )
    import inspect
    sig = inspect.signature(PhysStrokeDSR.__init__).parameters
    for extra_k in ("use_prior", "use_mult_head", "prior_ds_stride", "prior_pool_kernel"):
        if extra_k in sig and extra_k in mcfg:
            kwargs[extra_k] = mcfg[extra_k]
    model = PhysStrokeDSR(**kwargs).to("cpu").float()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def infer_cpu(model: torch.nn.Module, img_np: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    h, w = t.shape[2], t.shape[3]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="reflect")
    out = model(t)
    pred = out["pred"][0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).numpy()
    return (pred * 255.0).round().astype(np.uint8)


def bako_bg_division_cpu(img_np: np.ndarray) -> np.ndarray:
    """Classical morphological background-division baseline (Bako et al., 2016)."""
    img_f = img_np.astype(np.float32) / 255.0
    h, w = img_f.shape[:2]
    k = max(15, int(round(min(h, w) * 0.04)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = np.zeros_like(img_f)
    for c in range(3):
        dil = cv2.dilate(img_f[:, :, c], kernel)
        bg[:, :, c] = cv2.GaussianBlur(dil, (k, k), 0)
    # Global target white estimated from 95th percentile of background
    global_bg = np.percentile(bg, 95, axis=(0, 1), keepdims=True)
    out = np.clip((img_f / np.maximum(bg, 1e-3)) * global_bg, 0.0, 1.0)
    return (out * 255.0).round().astype(np.uint8)


def resize_max_side(img: Image.Image, max_side: int = 1024) -> np.ndarray:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    return np.array(img.convert("RGB"))


def find_first_pair_with_docres(split_dir: Path, docres_dir: Path, preferred_stem: str = None):
    in_dir = split_dir / "input"
    gt_dir = split_dir / "target"
    if not gt_dir.exists():
        gt_dir = split_dir / "gt"
    in_files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}])

    candidates = []
    if preferred_stem:
        for p in in_files:
            if p.stem == preferred_stem:
                candidates.append(p)
    candidates.extend([p for p in in_files if p not in candidates])

    for inp_p in candidates:
        stem = inp_p.stem
        gt_matches = list(gt_dir.glob(f"{stem}.*"))
        dr_matches = list(docres_dir.glob(f"{stem}*")) if docres_dir.exists() else []
        if gt_matches and dr_matches:
            return stem, inp_p, gt_matches[0], dr_matches[0]
    # Fallback without DocRes match
    for inp_p in candidates:
        stem = inp_p.stem
        gt_matches = list(gt_dir.glob(f"{stem}.*"))
        if gt_matches:
            return stem, inp_p, gt_matches[0], None
    raise FileNotFoundError(f"No valid image pairs found in {split_dir}")


def score_pair(pred: np.ndarray, gt: np.ndarray):
    if pred.shape[:2] != gt.shape[:2]:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    psnr = float(calc_psnr(gt, pred, data_range=255))
    ssim = float(calc_ssim(gt, pred, channel_axis=2, data_range=255))
    return pred, psnr, ssim


def make_fig1_qualitative_v2(fig_dir: Path, a0_ckpt: Path, a4_ckpt: Path):
    print(f"[CPU] Loading A0_ssim: {a0_ckpt}")
    m0 = load_model_cpu(a0_ckpt)
    print(f"[CPU] Loading A4_crop512: {a4_ckpt}")
    m4 = load_model_cpu(a4_ckpt)

    specs = [
        ("SD7K test\n(In-Domain)", Path("data/sd7k_1024/test"), Path("results/external_preds/DocRes/sd7k_test"), None),
        ("Kligler train\n(Zero-Shot)", Path("data/kligler/train"), Path("results/external_preds/DocRes/kligler_train"), None),
        ("Jung train\n(Zero-Shot)", Path("data/jung/train"), Path("results/external_preds/DocRes/jung_train"), None),
    ]

    # Try to read previously selected representative stems if available
    col_titles = [
        "Shadowed Input",
        "Bako BG\n(Classical)",
        "DocRes\n(CVPR 2024)",
        "A0_ssim\n(NAF-UNet Base)",
        "A4_crop512\n(PhysStroke-DSR)",
        "Ground Truth",
    ]
    fig, axes = plt.subplots(3, 6, figsize=(16.5, 9.2), dpi=300)

    for r, (ds_label, split_dir, dr_dir, pref) in enumerate(specs):
        stem, inp_p, gt_p, dr_p = find_first_pair_with_docres(split_dir, dr_dir, pref)
        print(f"[CPU] Rendering row {r+1}/3: {split_dir.name} / {stem}")
        inp = resize_max_side(Image.open(inp_p), 1024)
        gt = resize_max_side(Image.open(gt_p), 1024)

        bako = bako_bg_division_cpu(inp)
        bako, p_bako, s_bako = score_pair(bako, gt)

        if dr_p is not None:
            dr_img = np.array(Image.open(dr_p).convert("RGB"))
            dr_img, p_dr, s_dr = score_pair(dr_img, gt)
            dr_lbl = f"{p_dr:.2f} dB | {s_dr:.4f}"
        else:
            dr_img = np.full_like(inp, 240)
            dr_lbl = "N/A"

        p0_img = infer_cpu(m0, inp)
        p0_img, p_a0, s_a0 = score_pair(p0_img, gt)

        p4_img = infer_cpu(m4, inp)
        p4_img, p_a4, s_a4 = score_pair(p4_img, gt)

        _, p_in, s_in = score_pair(inp, gt)

        imgs = [inp, bako, dr_img, p0_img, p4_img, gt]
        labels = [
            f"{p_in:.2f} dB | {s_in:.4f}",
            f"{p_bako:.2f} dB | {s_bako:.4f}",
            dr_lbl,
            f"{p_a0:.2f} dB | {s_a0:.4f}",
            f"{p_a4:.2f} dB | {s_a4:.4f}",
            f"Reference ({stem})",
        ]

        for c in range(6):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.8, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(ds_label, fontsize=9.5, fontweight="bold")
            ax.set_xlabel(labels[c], fontsize=8.0, fontweight="bold" if c == 4 else "normal")
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout(pad=0.6)
    out_p = fig_dir / "fig1_qualitative_comparison.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


def make_fig6_ocr_v2(ocr_json: Path, fig_dir: Path):
    if not ocr_json.exists():
        print(f"[SKIP] OCR JSON not found: {ocr_json}")
        return
    ocr_data = json.loads(ocr_json.read_text(encoding="utf-8"))
    panels = ocr_data.get("panels", [])
    if not panels:
        print("[SKIP] No panels in OCR JSON.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=300)
    axes_flat = axes.flatten()

    for ax, pan in zip(axes_flat, panels):
        models = pan["models"]
        cer_m, cer_s = np.array(pan["cer_mean"]), np.array(pan["cer_std"])
        wer_m, wer_s = np.array(pan["wer_mean"]), np.array(pan["wer_std"])

        x = np.arange(len(models))
        w = 0.36
        b1 = ax.bar(x - w / 2, cer_m, width=w, yerr=cer_s, capsize=3, label="CER vs. Clean-GT (↓)",
                    color="#1f78b4", alpha=0.88, error_kw={"linewidth": 1.0})
        b2 = ax.bar(x + w / 2, wer_m, width=w, yerr=wer_s, capsize=3, label="WER vs. Clean-GT (↓)",
                    color="#ff7f00", alpha=0.85, error_kw={"linewidth": 1.0})

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=7.0)

        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0.0, min(1.18, max(wer_m.max() + 0.14, 0.72)))
        ax.set_title(pan["title"], fontweight="bold")
        ax.set_ylabel("Consistency Error Rate (↓)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ax is axes_flat[0]:
            ax.legend(frameon=True, facecolor="white")

    fig.suptitle("Downstream Dual-Engine OCR Consistency Against Clean-GT Transcripts (5-Seed last.pt, Kligler)",
                 fontsize=11.4, fontweight="bold", y=0.985)
    fig.text(
        0.5, 0.008,
        "Error bars: 5-seed ±1 SD. Evaluated as consistency against clean-GT image OCR transcripts (not human-annotated GT). Two-level pHash bootstrap on EasyOCR Kligler train (C=19): no significant pairwise differences.",
        ha="center", fontsize=7.8, color="#444444"
    )
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    out_p = fig_dir / "fig6_ocr_comparison.png"
    fig.savefig(out_p, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_p}")


def main():
    parser = argparse.ArgumentParser(description="CPU-only v2.0 figure generator (zero GPU impact).")
    parser.add_argument("--fig-dir", type=str, default="paper/figures")
    parser.add_argument("--a0-ckpt", type=str, default="checkpoints/A0_ssim_seed42/last.pt")
    parser.add_argument("--a4-ckpt", type=str, default="checkpoints_v2/A4_crop512_seed42/last.pt")
    parser.add_argument("--ocr-json", type=str, default="results/eval_final_lastpt/ocr_for_fig6_3models_lastpt.json")
    args = parser.parse_args()

    fig_dir = Path(args.fig_dir)
    a0_ckpt = Path(args.a0_ckpt)
    a4_ckpt = Path(args.a4_ckpt)
    if not a4_ckpt.exists():
        # Fallback to v1.0.1 A4_seed42 if checkpoints_v2 path differs
        alt = Path("checkpoints/A4_seed42/last.pt")
        print(f"[WARN] {a4_ckpt} not found; falling back to {alt}")
        a4_ckpt = alt

    if a0_ckpt.exists() and a4_ckpt.exists():
        make_fig1_qualitative_v2(fig_dir, a0_ckpt, a4_ckpt)
    else:
        print(f"[WARN] Missing checkpoints for Fig. 1: {a0_ckpt} / {a4_ckpt}")

    make_fig6_ocr_v2(Path(args.ocr_json), fig_dir)
    print("[DONE] CPU-only v2.0 figures completed with zero GPU usage.")


if __name__ == "__main__":
    main()
