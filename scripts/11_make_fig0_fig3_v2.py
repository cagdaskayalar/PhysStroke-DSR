"""Generate v2.0 publication-grade Fig. 0 (Architecture) and Fig. 3 (Pareto + Clean-461) at 300 DPI.
100% CPU-only (matplotlib). All numbers are locked to verified v1.0.1 and v2.0 JSON outputs.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#1f4e79", lw=1.6,
         title_color="#111111", body_color="#333333", title_fs=9.6, body_fs=8.0, radius=0.14):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if body:
        ax.text(cx, y + h * 0.67, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(cx, y + h * 0.30, body, ha="center", va="center",
                fontsize=body_fs, color=body_color, linespacing=1.32, zorder=4)
    else:
        ax.text(cx, y + h * 0.50, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
    return patch


def _arrow(ax, p1, p2, color="#2c5aa0", lw=1.5, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=6.5,head_width=3.6",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def _op_circle(ax, cx, cy, symbol, ec="#1f4e79", fc="#ffffff", r=0.28):
    circ = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=5)
    ax.add_patch(circ)
    ax.text(cx, cy, symbol, ha="center", va="center", fontsize=13,
            fontweight="bold", color=ec, zorder=6)


def make_fig0_architecture(out_path: Path):
    """Synchronized v2.0 architecture diagram matching released YAML configs and codebase."""
    fig, ax = plt.subplots(figsize=(15.2, 6.8), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    s1_bg = FancyBboxPatch(
        (1.95, 1.95), 6.70, 4.45,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor="#eef5ff", edgecolor="#2563eb", linewidth=1.5, linestyle="--", zorder=1
    )
    ax.add_patch(s1_bg)
    ax.text(5.30, 6.18, "Stage 1: Physics-Guided Multiplicative Illumination Recovery  (2.15M params)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1d4ed8", zorder=2)

    s2_bg = FancyBboxPatch(
        (8.95, 1.95), 4.75, 4.45,
        boxstyle="round,pad=0.05,rounding_size=0.20",
        facecolor="#ecfdf5", edgecolor="#059669", linewidth=1.5, linestyle="--", zorder=1
    )
    ax.add_patch(s2_bg)
    ax.text(11.32, 6.18, "Stage 2: Gated Stroke Refiner  (+0.02M params)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#047857", zorder=2)

    loss_bg = FancyBboxPatch(
        (1.95, 0.22), 11.75, 1.46,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.5, zorder=1
    )
    ax.add_patch(loss_bg)
    ax.text(2.20, 1.44, "Mask-Free Composite Training Objective  (Synchronized with Released YAML Configs & Checkpoints)",
            ha="left", va="center", fontsize=9.8, fontweight="bold", color="#b45309", zorder=2)

    _box(ax, 0.18, 3.40, 1.48, 1.38,
         "Shadowed\nInput  X", "3 × H × W\n[0, 1]",
         fc="#ffffff", ec="#475569", lw=1.6, title_fs=9.5, body_fs=8.0)

    _box(ax, 2.22, 4.42, 2.18, 1.25,
         "Multi-Scale Illum. Prior",
         "0 params | Stride s=4, k=5\nMaxPool → AvgPool → Ratio\nP_ratio = clip(X / (L̂₀ + ε), 0, 1)",
         fc="#ffffff", ec="#2563eb", lw=1.5, title_fs=9.0, body_fs=7.5)

    _box(ax, 2.48, 2.95, 1.66, 0.85,
         "Concat [X, P_ratio]", "6 × H × W (in_ch = 6)",
         fc="#dbeafe", ec="#2563eb", lw=1.5, title_fs=8.8, body_fs=7.7)

    _box(ax, 4.38, 2.75, 2.02, 1.25,
         "NAF-UNet Backbone",
         "C₀ = 32, blocks (2, 2, 4, 2)\nDepthwise + SimpleGate + SCA\nPixelShuffle + Add. Skips",
         fc="#ffffff", ec="#2563eb", lw=1.5, title_fs=9.0, body_fs=7.5)

    _box(ax, 6.62, 2.75, 1.85, 1.25,
         "Log-Gain Head",
         "ĝ = 3.0 tanh(r̂) ∈ [-3, +3]\nexp(ĝ) ∈ [0.05×, 20.09×]",
         fc="#fef08a", ec="#ca8a04", lw=1.5, title_fs=9.0, body_fs=7.6)

    _box(ax, 4.65, 4.48, 2.85, 0.90,
         "Y_illum = clip(X ⊙ exp(ĝ), 0, 1)",
         "Strict black-safe (Stage 1 / A1):\n0 · exp(ĝ) = 0",
         fc="#dbeafe", ec="#3b82f6", lw=1.2, title_fs=8.7, body_fs=7.5)

    _op_circle(ax, 8.08, 4.93, "×", ec="#1d4ed8", fc="#ffffff", r=0.25)

    _box(ax, 9.20, 4.42, 1.95, 1.22,
         "High-Freq Stroke Cue H",
         "Luma → Sobel |∇Y_illum|\n+ Laplacian |ΔY_illum|\n(fixed filters, 0 params)",
         fc="#ffffff", ec="#059669", lw=1.5, title_fs=8.7, body_fs=7.4)

    _box(ax, 9.20, 2.72, 1.95, 1.22,
         "Refiner Body",
         "Concat [Y_illum, H]\n2× Depthwise-Sep Conv\n(0.02M params)",
         fc="#ffffff", ec="#059669", lw=1.5, title_fs=8.9, body_fs=7.5)

    _box(ax, 11.40, 4.28, 1.52, 1.05,
         "Stroke Gate M_gate",
         "σ(Conv) ∈ (0, 1)\n(1 ch)",
         fc="#d1fae5", ec="#059669", lw=1.4, title_fs=8.4, body_fs=7.4)

    _box(ax, 11.40, 2.72, 1.52, 1.05,
         "Residual Δ_ref",
         "0.25 tanh(Conv)\n∈ [-0.25, +0.25]",
         fc="#d1fae5", ec="#059669", lw=1.4, title_fs=8.4, body_fs=7.4)

    _op_circle(ax, 13.28, 3.25, "×", ec="#047857", fc="#ffffff", r=0.22)
    _op_circle(ax, 13.28, 4.93, "+", ec="#047857", fc="#ffffff", r=0.22)

    _box(ax, 13.92, 3.40, 1.12, 1.38,
         "Restored\nOutput Ŷ", "3 × H × W\n(2.17M)",
         fc="#ecfdf5", ec="#047857", lw=1.7, title_fs=9.0, body_fs=7.8)

    ax.text(2.20, 0.78,
            "Inference (pure float32, 1024×1024):\n121.7 ms | 1.36 GB peak VRAM (RTX 5080)",
            ha="left", va="center", fontsize=8.1, fontweight="bold", color="#78350f", linespacing=1.35, zorder=3)

    _box(ax, 6.22, 0.36, 2.68, 0.86,
         "Optional Illum. TV  L_tv(ĝ)",
         "λ_tv = 0.0 default (0.01 ablated in B3/A1_tv)",
         fc="#ffffff", ec="#d97706", lw=1.3, title_fs=8.4, body_fs=7.3)

    _box(ax, 9.12, 0.36, 4.35, 0.86,
         "L_charb (1.0) + L_ssim (0.10) + L_fft (0.02) + L_pol (0.03)",
         "Paired supervision against shadow-free GT Y (zero shadow/text masks)",
         fc="#ffffff", ec="#d97706", lw=1.3, title_fs=8.3, body_fs=7.3)

    _arrow(ax, (1.66, 4.32), (2.22, 5.02), color="#2563eb")
    _arrow(ax, (1.66, 3.85), (2.48, 3.38), color="#2563eb")

    ax.plot([1.82, 1.82, 8.08, 8.08], [4.10, 5.84, 5.84, 5.20], color="#64748b", lw=1.4, zorder=4)
    _arrow(ax, (8.08, 5.30), (8.08, 5.18), color="#64748b")
    ax.text(5.15, 5.93, "Input X (multiplicative skip)", ha="center", va="bottom", fontsize=7.8, color="#475569")

    _arrow(ax, (3.31, 4.42), (3.31, 3.80), color="#2563eb")
    _arrow(ax, (4.14, 3.38), (4.38, 3.38), color="#2563eb")
    _arrow(ax, (6.40, 3.38), (6.62, 3.38), color="#2563eb")
    _arrow(ax, (7.65, 4.00), (8.01, 4.70), color="#ca8a04")

    ax.plot([7.50, 7.83], [4.93, 4.93], color="#3b82f6", lw=1.2, ls=":", zorder=4)

    _arrow(ax, (8.33, 4.93), (9.20, 5.02), color="#059669")
    _arrow(ax, (8.26, 4.74), (9.20, 3.55), color="#059669")

    ax.plot([8.72, 8.72, 13.28, 13.28], [4.97, 5.84, 5.84, 5.17], color="#059669", lw=1.4, zorder=4)
    _arrow(ax, (13.28, 5.28), (13.28, 5.15), color="#059669")
    ax.text(11.00, 5.93, "Y_illum skip", ha="center", va="bottom", fontsize=7.8, color="#047857")

    _arrow(ax, (10.18, 4.42), (10.18, 3.94), color="#059669")
    _arrow(ax, (11.15, 3.58), (11.40, 4.65), color="#059669")
    _arrow(ax, (11.15, 3.25), (11.40, 3.25), color="#059669")

    _arrow(ax, (12.92, 4.55), (13.22, 3.47), color="#059669")
    _arrow(ax, (12.92, 3.25), (13.06, 3.25), color="#059669")
    _arrow(ax, (13.28, 3.47), (13.28, 4.71), color="#059669")
    _arrow(ax, (13.50, 4.93), (13.92, 4.25), color="#047857", lw=1.7)

    _arrow(ax, (7.55, 2.75), (7.55, 1.22), color="#d97706", lw=1.4, ls="--")
    ax.plot([14.48, 14.48, 13.52], [3.40, 0.79, 0.79], color="#d97706", lw=1.4, ls="--", zorder=4)
    _arrow(ax, (13.62, 0.79), (13.47, 0.79), color="#d97706", lw=1.4, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def make_fig3_pareto_and_clean461(out_path: Path):
    """Two-panel Fig. 3:
      (a) SD7K 1024px Accuracy-Efficiency Pareto (Params log-scale vs PSNR, incl. FSENet, DocRes, A4_crop512)
      (b) Leakage-Free Full-760 vs. Clean-461 (d_min > 8) comparison across classical, DocRes, and v2.0 models.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=300,
                                   gridspec_kw={"width_ratios": [1.18, 1.0]})

    published = [
        ("BEDSR-Net (2020)*", 29.44, 19.81, (0.58, -0.78)),
        ("ShadowFormer (2023)*", 11.35, 22.69, (0.35, -0.82)),
        ("AEFNet (2021)*", 391.10, 23.00, (0.32, 0.55)),
        ("Mask-ShadowGAN (2019)*", 28.29, 24.82, (1.16, -0.45)),
        ("BMNet (2022)*", 2.11, 24.84, (1.18, -0.15)),
        ("DHAN (2020)*", 27.82, 25.60, (1.16, 0.35)),
    ]
    for name, params, psnr, (mx, dy) in published:
        ax1.scatter(params, psnr, s=62, c="#94a3b8", marker="o", edgecolors="#475569", linewidths=0.7, zorder=4)
        ax1.annotate(name, (params, psnr), xytext=(params * mx, psnr + dy),
                     fontsize=7.6, color="#475569")

    ax1.scatter(29.40, 29.26, s=95, c="#d95f02", marker="s", edgecolors="#111111", linewidths=0.8, zorder=5,
                label="FSENet / DocShadow (local fp32)")
    ax1.annotate("FSENet (29.40M)\n29.26 dB (local)", (29.40, 29.26), xytext=(42.0, 28.55),
                 fontsize=7.8, fontweight="bold", color="#b45309")

    ax1.scatter(15.20, 21.46, s=85, c="#a855f7", marker="D", edgecolors="#111111", linewidths=0.8, zorder=5,
                label="DocRes (CVPR 2024, SD7K zero-shot)")
    ax1.scatter(15.20, 28.20, s=85, c="#e9d5ff", marker="D", edgecolors="#7e22ce", linewidths=1.1, zorder=5)
    ax1.annotate("", xy=(15.20, 27.92), xytext=(15.20, 21.78),
                 arrowprops=dict(arrowstyle="->", color="#7e22ce", lw=1.3, ls="--"))
    ax1.annotate("DocRes raw (21.46)", (15.20, 21.46), xytext=(18.5, 20.85),
                 fontsize=7.5, color="#6b21a8")
    ax1.annotate("DocRes cal. (28.20,\n+6.74 dB zero-shot)", (15.20, 28.20), xytext=(3.6, 27.55),
                 fontsize=7.5, color="#6b21a8")

    ax1.scatter(2.17, 31.33, s=110, c="#1f78b4", marker="^", edgecolors="#111111", linewidths=0.8, zorder=6,
                label="PhysStroke-DSR A4 (256px, 5-seed)")
    ax1.scatter(2.17, 32.06, s=110, c="#0ea5e9", marker="^", edgecolors="#111111", linewidths=0.8, zorder=6,
                label="A4_ft512 (LF 512px FT)")
    ax1.scatter(2.17, 32.83, s=210, c="#dc2626", marker="*", edgecolors="#111111", linewidths=0.8, zorder=7,
                label="A4_crop512 (LF 512px scratch)")

    ax1.annotate("A4 (2.17M, 256px): 31.33 dB", (2.17, 31.33), xytext=(3.2, 30.82),
                 fontsize=7.8, fontweight="bold", color="#1e40af")
    ax1.annotate("A4_ft512: 32.06 dB", (2.17, 32.06), xytext=(3.2, 31.82),
                 fontsize=7.8, fontweight="bold", color="#0369a1")
    ax1.annotate("A4_crop512 (2.17M): 32.83 dB\n(Clean-461: 32.97 dB)", (2.17, 32.83), xytext=(3.2, 32.65),
                 fontsize=8.0, fontweight="bold", color="#b91c1c")

    ax1.set_xscale("log")
    ax1.set_xlim(1.3, 620)
    ax1.set_ylim(18.5, 34.3)
    ax1.set_xlabel("Model Parameters (Millions, log scale) — Smaller is Better", fontweight="bold")
    ax1.set_ylabel("SD7K Test PSNR (dB, 1024px) ↑", fontweight="bold")
    ax1.set_title("(a) Accuracy–Efficiency Pareto on SD7K (1024×1024)", fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.32)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    labels = [
        "Jung WF\n(Classical)",
        "Bako BG\n(Classical)",
        "DocRes\n(ZS raw)",
        "B2_mult\n(LF 256)",
        "B1_prior\n(LF 256)",
        "A4_256\n(LF 256)",
        "A4_ft512\n(LF 512)",
        "A4_crop512\n(LF 512)",
    ]
    full760 = [16.88, 19.41, 21.46, 30.25, 31.15, 30.61, 32.06, 32.83]
    clean461 = [16.04, 19.99, 21.72, 30.27, 31.62, 30.76, 32.27, 32.97]

    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, full760, width=w, color="#64748b", alpha=0.82, label="SD7K Full-760 (N=760, C=73)")
    b2 = ax2.bar(x + w / 2, clean461, width=w, color="#1d4ed8", alpha=0.88, label="Leakage-Free Clean-461 (N=461, C=42)")

    for i, bar in enumerate(b2):
        h = bar.get_height()
        y_txt = max(h, full760[i]) + 0.35
        ax2.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e3a8a")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylim(12.0, 36.2)
    ax2.set_ylabel("SD7K PSNR (dB) ↑", fontweight="bold")
    ax2.set_title("(b) Full-760 vs. Leakage-Free Clean-461 (d_min > 8)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    fig.text(
        0.5, 0.005,
        "*Published SD7K 1024px metrics from Li et al. (ICCV 2023). DocRes (CVPR 2024) was trained on Kligler+Jung+OSR (SD7K is zero-shot; dashed arrow shows affine calibration). LF = leakage-free internal split (5,770 train / 708 val).",
        ha="center", fontsize=7.6, color="#475569"
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    out_dir = Path("paper/figures")
    make_fig0_architecture(out_dir / "fig0_architecture.png")
    make_fig3_pareto_and_clean461(out_dir / "fig3_efficiency_pareto.png")
