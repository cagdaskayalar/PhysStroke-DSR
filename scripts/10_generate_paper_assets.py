"""Generate 300-DPI publication figures (Fig. 4, Fig. 5, Fig. 6) from final 15-run last.pt JSONs.

Inputs:
  --unified-json   results/eval_unified_lastpt/summary_15runs_lastpt.json
  --twolevel-json  results/eval_final_lastpt/two_level_bootstrap_phash8.json
  --ocr-json       results/eval_final_lastpt/ocr_for_fig6_3models_lastpt.json

Outputs (in --fig-dir, default paper/figures):
  - fig4_multiseed_stability.png      : 3-group (A0_ssim, A1, A4) 5-seed last.pt PSNR & SSIM across 5 splits
  - fig5_clustered_stratification.png : Post-hoc exploratory document-clustered CIELAB ΔPSNR stratification
  - fig6_ocr_comparison.png           : 5-bar (Input, FSENet, A0_ssim, A1, A4) 5-seed last.pt OCR CER & WER
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "Input": "#8c8c8c",
    "FSENet": "#d95f02",
    "A0_ssim": "#7570b3",
    "A1": "#1b9e77",
    "A4": "#1f78b4",
}


def plot_fig4_multiseed(unified: dict, out_path: Path):
    """3-group (A0_ssim, A1, A4) 5-seed last.pt PSNR & SSIM distributions across 5 splits."""
    per_seed = unified["part1_visual"]["per_seed"]
    splits = [
        ("data/sd7k_1024/test", "SD7K test\n(N=760, C=73)"),
        ("data/kligler/test", "Kligler test*\n(N=28, C=3)"),
        ("data/kligler/train", "Kligler train\n(N=272, C=21)"),
        ("data/jung/test", "Jung test\n(N=20, C=20)"),
        ("data/jung/train", "Jung train\n(N=67, C=65)"),
    ]
    models = ["A0_ssim", "A1", "A4"]
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.4), dpi=300)

    for row, (metric, ylabel) in enumerate([("psnr", "PSNR (dB) ↑"), ("ssim", "SSIM (sk_def) ↑")]):
        for col, (sp, title) in enumerate(splits):
            ax = axes[row, col]
            data_cols = []
            for m in models:
                seeds = sorted(per_seed[m].keys(), key=int)
                data_cols.append([per_seed[m][s][sp][metric] for s in seeds if sp in per_seed[m][s]])

            positions = [0, 1, 2]
            bp = ax.boxplot(
                data_cols,
                positions=positions,
                widths=0.45,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111111", "linewidth": 1.4},
                whiskerprops={"linewidth": 1.1},
                capprops={"linewidth": 1.1},
            )
            for patch, m in zip(bp["boxes"], models):
                patch.set_facecolor(COLORS[m])
                patch.set_alpha(0.30)
                patch.set_edgecolor(COLORS[m])

            rng = np.random.default_rng(42 + col)
            for pos, vals, m in zip(positions, data_cols, models):
                jitter = rng.uniform(-0.10, 0.10, size=len(vals))
                ax.scatter(np.full(len(vals), pos) + jitter, vals, color=COLORS[m], s=26, zorder=4, edgecolors="white", linewidths=0.5)

            # Expand lower y-limit so summary badge never overlaps whiskers
            all_v = np.concatenate(data_cols)
            ymin, ymax = float(all_v.min()), float(all_v.max())
            span = max(ymax - ymin, 1e-4)
            ax.set_ylim(ymin - 0.34 * span, ymax + 0.14 * span)

            # Compact non-overlapping badge at bottom
            a0_m, a1_m, a4_m = [float(np.mean(v)) for v in data_cols]
            if metric == "psnr":
                badge = f"A1−A0: {a1_m - a0_m:+.2f} | A4−A1: {a4_m - a1_m:+.2f}"
            else:
                badge = f"A1−A0: {a1_m - a0_m:+.4f} | A4−A1: {a4_m - a1_m:+.4f}"
            ax.text(
                0.5, 0.03, badge, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.3, bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f7f7f7", "edgecolor": "#cccccc", "alpha": 0.92},
            )

            ax.set_xticks(positions)
            ax.set_xticklabels(models)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            if row == 0:
                ax.set_title(title, fontweight="bold")
            if col == 0:
                ax.set_ylabel(ylabel, fontweight="bold")

    fig.suptitle("Five-Seed Final-Epoch (last.pt) Stability Across A0_ssim, A1 (Stage 1), and A4 (Full)", fontsize=12, fontweight="bold", y=0.99)
    fig.text(0.5, 0.005, "*Kligler test contains C=3 physical documents (descriptive only). Dots show individual training seeds (7, 42, 123, 999, 2026).", ha="center", fontsize=8.2, color="#444444")
    plt.tight_layout(rect=[0, 0.025, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_fig5_stratification(strat_phash: dict, out_path: Path):
    """Post-hoc exploratory GT pHash (τ=8) document-clustered CIELAB ΔPSNR stratification."""
    if not strat_phash:
        print("[SKIP] stratification_phash8 JSON is empty.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), dpi=300)
    panels = [
        (0, 0, "Kligler_all", "p90_dL", "Kligler (N=300, C=24 pHash) — Shadow Severity (p90 ΔL*)"),
        (0, 1, "Kligler_all", "mean_dab", "Kligler (N=300, C=24 pHash) — Chromatic Shift (mean Δab*)"),
        (1, 0, "Jung_all", "p90_dL", "Jung (N=87, C=84 pHash) — Shadow Severity (p90 ΔL*)"),
        (1, 1, "Jung_all", "mean_dab", "Jung (N=87, C=84 pHash) — Chromatic Shift (mean Δab*)"),
    ]
    tertiles = ["Low", "Medium", "High"]
    x = np.arange(len(tertiles))
    w = 0.34

    for r, c, gkey, akey, title in panels:
        ax = axes[r, c]
        if gkey not in strat_phash:
            continue
        comps = strat_phash[gkey]["comparisons"]

        for offset, (ckey, label, col) in zip(
            [-w / 2, w / 2],
            [("A1_minus_A0_ssim", "Stage 1 (A1 − A0_ssim)", COLORS["A1"]), ("A4_minus_A1", "Stage 2 pkg (A4 − A1)", COLORS["A4"])],
        ):
            means, err_lo, err_hi = [], [], []
            for t in tertiles:
                td = comps[ckey][akey]["tertiles"][t]
                mu = td["mean_delta_psnr"]
                lo, hi = td["ci95_1lvl_phash"]
                means.append(mu)
                err_lo.append(max(0.0, mu - lo))
                err_hi.append(max(0.0, hi - mu))
            ax.bar(
                x + offset, means, width=w, label=label, color=col, alpha=0.82,
                yerr=[err_lo, err_hi], capsize=3.5, error_kw={"linewidth": 1.1, "ecolor": "#222222"},
            )

        ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels(tertiles)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        if c == 0:
            ax.set_ylabel("ΔPSNR (dB, pHash 95% CI)", fontweight="bold")
        if r == 0 and c == 0:
            ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Post-Hoc Exploratory GT pHash (τ=8) Document-Clustered CIELAB Stratification (last.pt)", fontsize=11.6, fontweight="bold", y=0.985)
    fig.text(0.5, 0.008, "Error bars show GT pHash (τ=8) document-clustered 95% bootstrap CIs over 5-seed page means (B=10,000, unadjusted exploratory analysis).", ha="center", fontsize=8.1, color="#444444")
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_fig6_ocr(ocr_data: dict, out_path: Path):
    """5-bar (Input, FSENet, A0_ssim, A1, A4) 5-seed last.pt OCR CER & WER plot."""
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
        b1 = ax.bar(x - w / 2, cer_m, width=w, yerr=cer_s, capsize=3, label="CER (↓)", color="#1f78b4", alpha=0.88, error_kw={"linewidth": 1.0})
        b2 = ax.bar(x + w / 2, wer_m, width=w, yerr=wer_s, capsize=3, label="WER (↓)", color="#ff7f00", alpha=0.85, error_kw={"linewidth": 1.0})

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=0)

        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0.0, min(1.18, max(wer_m.max() + 0.14, 0.72)))
        ax.set_title(pan["title"], fontweight="bold")
        ax.set_ylabel("Error Rate (↓)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if ax is axes_flat[0]:
            ax.legend(frameon=True, facecolor="white")

    fig.suptitle("Downstream Dual-Engine OCR Evaluation (5-Seed last.pt on Kligler)", fontsize=12, fontweight="bold", y=0.985)
    fig.text(0.5, 0.008, "Error bars show 5-seed ±1 SD. Two-level pHash bootstrap on EasyOCR Kligler train (C=19) shows no significant pairwise differences; C<8 splits are descriptive.", ha="center", fontsize=8.1, color="#444444")
    plt.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate 300-DPI Figs. 4, 5, and 6 from final 15-run last.pt JSONs.")
    parser.add_argument("--unified-json", type=str, default="results/eval_unified_lastpt/summary_15runs_lastpt.json")
    parser.add_argument("--twolevel-json", type=str, default="results/eval_final_lastpt/two_level_bootstrap_phash8.json")
    parser.add_argument("--strat-json", type=str, default="results/eval_final_lastpt/stratification_phash8.json")
    parser.add_argument("--ocr-json", type=str, default="results/eval_final_lastpt/ocr_for_fig6_3models_lastpt.json")
    parser.add_argument("--fig-dir", type=str, default="paper/figures")
    args = parser.parse_args()

    fig_dir = Path(args.fig_dir)
    if Path(args.unified_json).exists():
        unified = json.loads(Path(args.unified_json).read_text(encoding="utf-8"))
        plot_fig4_multiseed(unified, fig_dir / "fig4_multiseed_stability.png")
    else:
        print(f"[WARN] Missing {args.unified_json}")

    if Path(args.strat_json).exists():
        strat_phash = json.loads(Path(args.strat_json).read_text(encoding="utf-8"))
        plot_fig5_stratification(strat_phash, fig_dir / "fig5_clustered_stratification.png")
    else:
        print(f"[WARN] Missing {args.strat_json}")

    if Path(args.ocr_json).exists():
        ocr_data = json.loads(Path(args.ocr_json).read_text(encoding="utf-8"))
        plot_fig6_ocr(ocr_data, fig_dir / "fig6_ocr_comparison.png")
    else:
        print(f"[WARN] Missing {args.ocr_json}")


if __name__ == "__main__":
    main()
