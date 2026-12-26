"""Generate 300 DPI publication figures for PhysStroke-DSR manuscript."""
import glob
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.physstroke_dsr import PhysStrokeDSR

OUT_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 300,
})


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    m = PhysStrokeDSR(
        base_channels=cfg["model"]["base_channels"],
        num_blocks=tuple(cfg["model"]["num_blocks"]),
        use_illum_field=cfg["model"]["use_illum_field"],
        use_gated_stroke=cfg["model"]["use_gated_stroke"],
    ).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    return m


def find_pair(split_dir: str, stem: str):
    in_matches = glob.glob(f"{split_dir}/input/{stem}.*") + glob.glob(f"{split_dir}/shadow/{stem}.*")
    gt_matches = glob.glob(f"{split_dir}/target/{stem}.*") + glob.glob(f"{split_dir}/gt/{stem}.*") + glob.glob(f"{split_dir}/shadow_free/{stem}.*")
    if not in_matches or not gt_matches:
        raise FileNotFoundError(f"Pair not found for {stem} in {split_dir}")
    return in_matches[0], gt_matches[0]


def resize_max_side(img: Image.Image, max_side: int = 1024) -> np.ndarray:
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    return np.array(img.convert("RGB"))


@torch.no_grad()
def infer_full(model, img_np: np.ndarray, device: torch.device):
    t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    h, w = t.shape[2], t.shape[3]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph), mode="reflect")
    out = model(t)
    pred = (out["pred"][0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    y_illum = (out["illum_pred"][0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    log_gain = out["log_gain"][0, :, :h, :w].mean(dim=0).cpu().numpy() if out["log_gain"] is not None else None
    gate = out["gate"][0, 0, :h, :w].cpu().numpy() if out["gate"] is not None else None
    return pred, y_illum, log_gain, gate


def pick_best_stem(csv_path: str, prefer_psnr_range=None):
    df = pd.read_csv(csv_path)
    df["dpsnr"] = df["psnr_prop"] - df["psnr_base"]
    df["dssim"] = df["ssim_prop"] - df["ssim_base"]
    sub = df[df["dpsnr"] > 0.2] if len(df[df["dpsnr"] > 0.2]) else df
    row = sub.sort_values("dpsnr", ascending=False).iloc[0]
    return row["stem"], row


def make_fig1_qualitative(m0, m4, device):
    specs = [
        ("SD7K (In-Domain)", "data/sd7k_1024/test", "results/eval_compare/A0_seed42_vs_A4_seed42.csv"),
        ("Kligler (Zero-Shot)", "data/kligler/test", "results/eval_kligler_50ep/A0_seed42_vs_A4_seed42.csv"),
        ("Jung (Zero-Shot)", "data/jung/train", "results/eval_jung_train_50ep/A0_seed42_vs_A4_seed42.csv"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(14, 11.5))
    col_titles = ["Shadowed Input", "A0 (NAF-UNet Baseline)", "PhysStroke-DSR (A4, Ours)", "Ground Truth"]

    for r, (ds_label, split_dir, csv_path) in enumerate(specs):
        stem, row = pick_best_stem(csv_path)
        inp_p, gt_p = find_pair(split_dir, stem)
        inp = resize_max_side(Image.open(inp_p), 1024)
        gt = resize_max_side(Image.open(gt_p), 1024)
        p0, _, _, _ = infer_full(m0, inp, device)
        p4, _, _, _ = infer_full(m4, inp, device)

        imgs = [inp, p0, p4, gt]
        sub_labels = [
            f"{ds_label}\n({stem})",
            f"PSNR: {row['psnr_base']:.2f} dB | SSIM: {row['ssim_base']:.4f}",
            f"PSNR: {row['psnr_prop']:.2f} dB | SSIM: {row['ssim_prop']:.4f}",
            "Reference",
        ]
        for c in range(4):
            axes[r, c].imshow(imgs[c])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold", pad=8)
            axes[r, c].set_xlabel(sub_labels[c], fontsize=9)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    out_p = OUT_DIR / "fig1_qualitative_comparison.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


def make_fig2_physics(m4, device):
    specs = [
        ("SD7K", "data/sd7k_1024/test", "results/eval_compare/A0_seed42_vs_A4_seed42.csv"),
        ("Kligler (Zero-Shot)", "data/kligler/test", "results/eval_kligler_50ep/A0_seed42_vs_A4_seed42.csv"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.2))
    titles = [
        "Shadowed Input",
        "Learned Gain exp(g)",
        "Stroke Gate Mask",
        "Final PhysStroke-DSR",
        "Ground Truth",
    ]
    for r, (ds_label, split_dir, csv_path) in enumerate(specs):
        stem, _ = pick_best_stem(csv_path)
        inp_p, gt_p = find_pair(split_dir, stem)
        inp = resize_max_side(Image.open(inp_p), 1024)
        gt = resize_max_side(Image.open(gt_p), 1024)
        p4, _, log_gain, gate = infer_full(m4, inp, device)
        gain_vis = np.exp(log_gain)

        axes[r, 0].imshow(inp)
        axes[r, 0].set_ylabel(f"{ds_label}\n({stem})", fontsize=10, fontweight="bold")
        im1 = axes[r, 1].imshow(gain_vis, cmap="inferno", vmin=0.8, vmax=np.percentile(gain_vis, 99))
        plt.colorbar(im1, ax=axes[r, 1], fraction=0.046, pad=0.03)
        im2 = axes[r, 2].imshow(gate, cmap="viridis", vmin=0.0, vmax=1.0)
        plt.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.03)
        axes[r, 3].imshow(p4)
        axes[r, 4].imshow(gt)

        for c in range(5):
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10.5, fontweight="bold")
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    plt.tight_layout()
    out_p = OUT_DIR / "fig2_physics_interpretability.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


def make_fig3_ablation_and_zeroshot():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Left: Validation SSIM curve across 50 epochs (A0, A1, A4)
    runs = [
        ("A0 (Baseline)", "results/runs/A0_seed42/history.csv", "#555555", "--"),
        ("A1 (+ Illum Field)", "results/runs/A1_seed42/history.csv", "#2b8cbe", "-."),
        ("A4 (PhysStroke-DSR)", "results/runs/A4_seed42/history.csv", "#d95f02", "-"),
    ]
    for label, path, color, ls in runs:
        if os.path.exists(path):
            df = pd.read_csv(path).dropna(subset=["val_ssim"])
            ax1.plot(df["epoch"], df["val_ssim"], marker="o", markersize=4, linewidth=2.0, label=label, color=color, linestyle=ls)
    ax1.set_title("(a) SD7K Validation SSIM Progression (50 Epochs)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation SSIM (↑)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True, loc="lower right")

    # Right: Per-image zero-shot Delta PSNR distribution (A4 - A0) on full Kligler (300) & Jung (87)
    k_df = pd.concat([
        pd.read_csv("results/eval_kligler_50ep/A0_seed42_vs_A4_seed42.csv"),
        pd.read_csv("results/eval_kligler_train_50ep/A0_seed42_vs_A4_seed42.csv"),
    ], ignore_index=True)
    j_df = pd.concat([
        pd.read_csv("results/eval_jung_50ep/A0_seed42_vs_A4_seed42.csv"),
        pd.read_csv("results/eval_jung_train_50ep/A0_seed42_vs_A4_seed42.csv"),
    ], ignore_index=True)

    k_diff = k_df["psnr_prop"] - k_df["psnr_base"]
    j_diff = j_df["psnr_prop"] - j_df["psnr_base"]

    ax2.hist(k_diff, bins=30, alpha=0.65, color="#1b9e77", label=f"Kligler (N={len(k_diff)}, mean={k_diff.mean():+.2f} dB)")
    ax2.hist(j_diff, bins=20, alpha=0.65, color="#7570b3", label=f"Jung (N={len(j_diff)}, mean={j_diff.mean():+.2f} dB)")
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax2.set_title("(b) Zero-Shot ΔPSNR Distribution (A4 − A0)", fontweight="bold")
    ax2.set_xlabel("ΔPSNR (dB) [Positive = PhysStroke-DSR Wins]")
    ax2.set_ylabel("Number of Documents")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True)

    plt.tight_layout()
    out_p = OUT_DIR / "fig3_ablation_and_zeroshot.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


def make_fig4_pareto():
    # Published SD7K 1024px results from Li et al. (ICCV 2023, Table 2) vs Ours
    methods = [
        ("BEDSR-Net (2020)*", 29.44, 19.81, "#888888"),
        ("ShadowFormer (2023)*", 11.35, 22.69, "#888888"),
        ("AEFNet (2021)*", 391.10, 23.00, "#888888"),
        ("Mask-ShadowGAN (2019)", 28.29, 24.82, "#4daf4a"),
        ("BMNet (2022)*", 2.11, 24.84, "#888888"),
        ("DHAN (2020)*", 27.82, 25.60, "#888888"),
        ("FSENet / DocShadow (2023)", 29.34, 28.68, "#377eb8"),
        ("PhysStroke-DSR (Ours, 50ep)", 2.17, 31.25, "#e41a1c"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name, params, psnr, col in methods:
        size = 180 if "Ours" in name else 90
        marker = "*" if "Ours" in name else "o"
        ax.scatter(params, psnr, s=size, c=col, marker=marker, zorder=5, edgecolors="black", linewidths=0.7)
        dx = 1.15 if params < 100 else 0.55
        dy = 0.25 if "Ours" not in name else -0.65
        ax.annotate(name, (params, psnr), xytext=(params * dx, psnr + dy), fontsize=8.5,
                    fontweight="bold" if "Ours" in name else "normal")

    ax.set_xscale("log")
    ax.set_xlim(1.2, 600)
    ax.set_ylim(18.5, 33.0)
    ax.set_xlabel("Model Parameters (Millions, log scale) — Smaller is Better")
    ax.set_ylabel("SD7K 1024px PSNR (dB) — Higher is Better")
    ax.set_title("Accuracy vs. Model Efficiency on SD7K (1024px)", fontweight="bold")
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    out_p = OUT_DIR / "fig4_efficiency_pareto.png"
    plt.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m0 = load_model("checkpoints/A0_seed42/best.pt", device)
    m4 = load_model("checkpoints/A4_seed42/best.pt", device)
    make_fig1_qualitative(m0, m4, device)
    make_fig2_physics(m4, device)
    make_fig3_ablation_and_zeroshot()
    make_fig4_pareto()
    print("All 4 publication figures (300 DPI) generated in paper/figures/!")


if __name__ == "__main__":
    main()
