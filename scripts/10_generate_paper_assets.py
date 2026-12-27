"""Generate publication-ready 300-DPI figures and statistical Markdown tables for PhysStroke-DSR.

Reads the 5-seed evaluation JSON (results/eval_multiseed/summary.json) and produces:
  1) paper/figures/fig4_multiseed_stability.png  (300 DPI strip + IQR box plot, k=5 seeds)
  2) paper/figures/fig6_ocr_comparison.png       (300 DPI EasyOCR & Tesseract CER/WER bars)
  3) results/paper_tables/table6_multiseed_summary.md
  4) results/paper_tables/table7_paired_stats.md (t-CI primary, bootstrap auxiliary,
     paired & Welch p, Holm m=5 and m=20, stdRatio + 95% F-CI, IQR ratio, BF & Levene p)
  5) results/paper_tables/stats_export.json      (machine-readable audit of every printed number)

Usage (from PhysStroke-DSR repo root):
  python scripts/10_generate_paper_assets.py
  python scripts/10_generate_paper_assets.py --multiseed-json results/eval_multiseed/summary.json --ocr-json results/eval_ocr_multiseed/summary.json
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


SPLITS = [
    ("data/sd7k_1024/test", "SD7K test\n(N=760)", "SD7K test (760)"),
    ("data/kligler/test", "Kligler test\n(N=28)", "Kligler test (28)"),
    ("data/kligler/train", "Kligler train\n(N=272)", "Kligler train (272)"),
    ("data/jung/test", "Jung test\n(N=20)", "Jung test (20)"),
    ("data/jung/train", "Jung train\n(N=67)", "Jung train (67)"),
]
METRICS = ("psnr", "ssim", "rmse", "lpips")

# Verified seed=42 OCR baselines (used only when --ocr-json is not provided)
DEFAULT_OCR_SEED42 = {
    "is_multiseed": False,
    "note": "Single-checkpoint (seed=42) evaluation; no seed error bars.",
    "panels": [
        {
            "title": "EasyOCR — Kligler test (N=28)",
            "models": ["Input", "FSENet", "A0_ssim", "A4"],
            "cer_mean": [0.2802, 0.3606, 0.2360, 0.2199],
            "wer_mean": [0.6731, 0.7551, 0.6152, 0.5898],
        },
        {
            "title": "EasyOCR — Kligler train (N=119)",
            "models": ["Input", "FSENet", "A0_ssim", "A4"],
            "cer_mean": [0.2050, 0.2021, 0.1947, 0.1915],
            "wer_mean": [0.4955, 0.5154, 0.4835, 0.4760],
        },
        {
            "title": "Tesseract — Kligler test (N=17)",
            "models": ["Input", "FSENet", "A0_ssim", "A4"],
            "cer_mean": [0.7885, 0.6698, None, 0.5808],
            "wer_mean": [0.9635, 1.0098, None, 0.9028],
        },
        {
            "title": "Tesseract — Kligler train (N=97)",
            "models": ["Input", "FSENet", "A0_ssim", "A4"],
            "cer_mean": [0.7670, 0.3731, 0.4226, 0.4028],
            "wer_mean": [0.8621, 0.5740, 0.6412, 0.6170],
        },
    ],
}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=np.float64)
    m = len(arr)
    idx = np.argsort(arr)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, (m - rank) * arr[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def compute_all_stats(data: dict, base_name: str = "A0_ssim", prop_name: str = "A4", n_boot: int = 10000) -> dict:
    seeds = sorted(
        set(data[base_name]["per_seed"].keys()) & set(data[prop_name]["per_seed"].keys()),
        key=lambda s: int(s),
    )
    rng = np.random.default_rng(2026)

    records = {}
    all_pair_p = []
    all_keys = []

    for metric in METRICS:
        records[metric] = {}
        p_pair_m = []
        p_welch_m = []
        sp_keys = []
        for sp, _, _ in SPLITS:
            b = np.array([data[base_name]["per_seed"][s][sp][metric] for s in seeds], dtype=np.float64)
            p = np.array([data[prop_name]["per_seed"][s][sp][metric] for s in seeds], dtype=np.float64)
            n = len(seeds)
            df = n - 1
            diff = p - b
            mean_d = float(diff.mean())
            sd_d = float(diff.std(ddof=1))
            se_d = sd_d / np.sqrt(n)
            t_crit = float(stats.t.ppf(0.975, df))
            t_ci = [mean_d - t_crit * se_d, mean_d + t_crit * se_d]

            t_pair, p_pair = stats.ttest_rel(p, b)
            t_welch, p_welch = stats.ttest_ind(p, b, equal_var=False)

            idx_boot = rng.integers(0, n, size=(n_boot, n))
            boot_means = diff[idx_boot].mean(axis=1)
            boot_ci = np.percentile(boot_means, [2.5, 97.5]).tolist()

            higher_better = metric in ("psnr", "ssim")
            wins = int(np.sum(diff > 0) if higher_better else np.sum(diff < 0))

            b_std = float(b.std(ddof=1))
            p_std = float(p.std(ddof=1))
            std_ratio = float(b_std / p_std) if p_std > 0 else float("inf")
            # 95% F-based CI on std ratio = sqrt(var_b / var_p)
            f_lo = float(stats.f.ppf(0.025, df, df))
            f_hi = float(stats.f.ppf(0.975, df, df))
            var_ratio = (b_std ** 2) / (p_std ** 2) if p_std > 0 else float("inf")
            std_ratio_ci = [float(np.sqrt(var_ratio / f_hi)), float(np.sqrt(var_ratio / f_lo))]

            b_iqr = float(np.percentile(b, 75) - np.percentile(b, 25))
            p_iqr = float(np.percentile(p, 75) - np.percentile(p, 25))
            iqr_ratio = float(b_iqr / p_iqr) if p_iqr > 0 else float("inf")

            _, bf_p = stats.levene(b, p, center="median")
            _, lev_p = stats.levene(b, p, center="mean")

            records[metric][sp] = {
                "n": n,
                "seeds": seeds,
                "base_mean": float(b.mean()),
                "base_std": b_std,
                "base_iqr": b_iqr,
                "prop_mean": float(p.mean()),
                "prop_std": p_std,
                "prop_iqr": p_iqr,
                "delta": mean_d,
                "t_ci95": t_ci,
                "boot_ci95": boot_ci,
                "wins": wins,
                "paired_t": float(t_pair),
                "paired_p": float(p_pair),
                "welch_t": float(t_welch),
                "welch_p": float(p_welch),
                "std_ratio": std_ratio,
                "std_ratio_f_ci95": std_ratio_ci,
                "iqr_ratio": iqr_ratio,
                "bf_p": float(bf_p),
                "levene_p": float(lev_p),
            }
            p_pair_m.append(float(p_pair))
            p_welch_m.append(float(p_welch))
            sp_keys.append(sp)
            all_pair_p.append(float(p_pair))
            all_keys.append((metric, sp))

        holm_pair_5 = holm_bonferroni(p_pair_m)
        holm_welch_5 = holm_bonferroni(p_welch_m)
        for sp, hp, hw in zip(sp_keys, holm_pair_5, holm_welch_5):
            records[metric][sp]["paired_p_holm5"] = hp
            records[metric][sp]["welch_p_holm5"] = hw

    holm_pair_20 = holm_bonferroni(all_pair_p)
    for (metric, sp), hp20 in zip(all_keys, holm_pair_20):
        records[metric][sp]["paired_p_holm20"] = hp20

    return records


def write_markdown_tables(records: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 6: 5-seed Mean +- Std (IQR)
    t6_lines = [
        "| Split (N) | Model | PSNR (dB) [IQR] | SSIM [IQR] | RMSE [IQR] | LPIPS [IQR] |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for sp, _, sp_lbl in SPLITS:
        for role, label in (("base", "A0_ssim"), ("prop", "A4 (PhysStroke-DSR)")):
            ps = records["psnr"][sp]
            ss = records["ssim"][sp]
            rm = records["rmse"][sp]
            lp = records["lpips"][sp]
            t6_lines.append(
                f"| {sp_lbl} | {label} | "
                f"{ps[f'{role}_mean']:.2f} ± {ps[f'{role}_std']:.2f} [{ps[f'{role}_iqr']:.2f}] | "
                f"{ss[f'{role}_mean']:.4f} ± {ss[f'{role}_std']:.4f} [{ss[f'{role}_iqr']:.4f}] | "
                f"{rm[f'{role}_mean']:.2f} ± {rm[f'{role}_std']:.2f} [{rm[f'{role}_iqr']:.2f}] | "
                f"{lp[f'{role}_mean']:.4f} ± {lp[f'{role}_std']:.4f} [{lp[f'{role}_iqr']:.4f}] |"
            )
    (out_dir / "table6_multiseed_summary.md").write_text("\n".join(t6_lines) + "\n", encoding="utf-8")

    # Table 7: Paired differences, t-CI (primary), bootstrap (aux), Holm m=5 & m=20, Welch, BF & Levene
    t7_lines = [
        "### Table 7a: Seed-Level Differences (A4 − A0_ssim, k=5, df=4)",
        "",
        "| Split (N) | Metric | Δ [95% t-CI] (Primary) | Boot 95% CI (Aux.) | Paired p (Holm m=5 / m=20) | Welch p | Wins |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for sp, _, sp_lbl in SPLITS:
        for metric in METRICS:
            r = records[metric][sp]
            fmt = ".4f" if metric in ("ssim", "lpips") else ".2f"
            t7_lines.append(
                f"| {sp_lbl} | {metric.upper()} | "
                f"{r['delta']:+{fmt}} [{r['t_ci95'][0]:+{fmt}}, {r['t_ci95'][1]:+{fmt}}] | "
                f"[{r['boot_ci95'][0]:+{fmt}}, {r['boot_ci95'][1]:+{fmt}}] | "
                f"{r['paired_p']:.4f} ({r['paired_p_holm5']:.4f} / {r['paired_p_holm20']:.4f}) | "
                f"{r['welch_p']:.4f} | {r['wins']}/{r['n']} |"
            )

    t7_lines += [
        "",
        "### Table 7b: Seed-to-Seed Spread Comparison (PSNR, std(A0_ssim) / std(A4))",
        "",
        "| Split (N) | Std Ratio [95% F-CI] | IQR Ratio | Brown-Forsythe p | Levene (mean) p |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for sp, _, sp_lbl in SPLITS:
        r = records["psnr"][sp]
        t7_lines.append(
            f"| {sp_lbl} | {r['std_ratio']:.2f}× [{r['std_ratio_f_ci95'][0]:.2f}, {r['std_ratio_f_ci95'][1]:.2f}] | "
            f"{r['iqr_ratio']:.2f}× | {r['bf_p']:.4f} | {r['levene_p']:.4f} |"
        )
    (out_dir / "table7_paired_stats.md").write_text("\n".join(t7_lines) + "\n", encoding="utf-8")
    (out_dir / "stats_export.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def plot_fig4_multiseed(data: dict, records: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.4), dpi=300)
    colors = {"A0_ssim": "#5B7C99", "A4": "#D95F02"}
    seeds = records["psnr"]["data/sd7k_1024/test"]["seeds"]

    for row_idx, (metric, ylabel, fmt) in enumerate([("psnr", "PSNR (dB) ↑", ".2f"), ("ssim", "SSIM ↑", ".4f")]):
        for col_idx, (sp, sp_short, _) in enumerate(SPLITS):
            ax = axes[row_idx, col_idx]
            b = np.array([data["A0_ssim"]["per_seed"][s][sp][metric] for s in seeds], dtype=np.float64)
            p = np.array([data["A4"]["per_seed"][s][sp][metric] for s in seeds], dtype=np.float64)

            bp = ax.boxplot(
                [b, p],
                positions=[0, 1],
                widths=0.42,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#222222", "linewidth": 1.3},
                whiskerprops={"color": "#666666", "linewidth": 1.0},
                capprops={"color": "#666666", "linewidth": 1.0},
            )
            for patch, col in zip(bp["boxes"], [colors["A0_ssim"], colors["A4"]]):
                patch.set_facecolor(col)
                patch.set_alpha(0.28)
                patch.set_edgecolor(col)
                patch.set_linewidth(1.1)

            # Paired seed lines + individual seed points
            jitter = np.linspace(-0.07, 0.07, len(seeds))
            for i in range(len(seeds)):
                ax.plot([0 + jitter[i], 1 + jitter[i]], [b[i], p[i]], color="#BBBBBB", linewidth=0.7, zorder=1)
            ax.scatter(0 + jitter, b, color=colors["A0_ssim"], s=24, zorder=3, edgecolors="white", linewidth=0.5)
            ax.scatter(1 + jitter, p, color=colors["A4"], s=24, zorder=3, edgecolors="white", linewidth=0.5)

            # Mean diamonds
            ax.scatter([0, 1], [b.mean(), p.mean()], marker="D", s=34, color="#111111", zorder=4)

            r = records[metric][sp]
            if row_idx == 0:
                ax.set_title(sp_short, fontsize=9.5, fontweight="bold", pad=8)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["A0_ssim", "A4"], fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold")

            ax.grid(axis="y", linestyle="--", alpha=0.35)
            badge = f"Δ={r['delta']:+{fmt}}\nstdR={r['std_ratio']:.2f}×"
            ax.text(
                0.5,
                0.04,
                badge,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.88),
            )

    fig.suptitle(
        "Five-Seed Performance & Spread Comparison: A0_ssim vs. PhysStroke-DSR (A4) across Five Benchmarks",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_ocr(ocr_data: dict, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    panels = ocr_data["panels"]
    is_ms = bool(ocr_data.get("is_multiseed", False))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), dpi=300)
    axes = axes.ravel()

    bar_colors = {"CER": "#3B6E8C", "WER": "#E07A5F"}

    for ax, panel in zip(axes, panels):
        models = panel["models"]
        cer_m = panel["cer_mean"]
        wer_m = panel["wer_mean"]
        cer_s = panel.get("cer_std") if is_ms else None
        wer_s = panel.get("wer_std") if is_ms else None

        valid_idx = [i for i, v in enumerate(cer_m) if v is not None]
        lbls = [models[i] for i in valid_idx]
        c_vals = [cer_m[i] for i in valid_idx]
        w_vals = [wer_m[i] for i in valid_idx]
        c_err = [cer_s[i] for i in valid_idx] if cer_s else None
        w_err = [wer_s[i] for i in valid_idx] if wer_s else None

        x = np.arange(len(lbls))
        w = 0.36
        b1 = ax.bar(x - w / 2, c_vals, width=w, yerr=c_err, capsize=3, label="CER (↓)", color=bar_colors["CER"], alpha=0.9)
        b2 = ax.bar(x + w / 2, w_vals, width=w, yerr=w_err, capsize=3, label="WER (↓)", color=bar_colors["WER"], alpha=0.9)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_title(panel["title"], fontsize=9.8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=8.8)
        ax.set_ylabel("Error Rate (↓ better)", fontsize=8.8)
        ax.set_ylim(0, max(max(c_vals), max(w_vals)) * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].legend(loc="upper right", frameon=True, fontsize=8.5)
    subtitle = (
        "Mean ± std across k=5 seeds (FSENet deterministic)"
        if is_ms
        else "Single-checkpoint (seed=42) evaluation; error bars omitted"
    )
    fig.suptitle(f"Downstream Zero-Shot OCR Accuracy on Kligler ({subtitle})", fontsize=11, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate 300-DPI figures and Markdown tables for PhysStroke-DSR.")
    parser.add_argument("--multiseed-json", type=str, default="results/eval_multiseed/summary.json")
    parser.add_argument("--ocr-json", type=str, default=None, help="Optional 5-seed OCR summary JSON.")
    parser.add_argument("--fig-dir", type=str, default="paper/figures")
    parser.add_argument("--table-dir", type=str, default="results/paper_tables")
    args = parser.parse_args()

    ms_path = Path(args.multiseed_json)
    if not ms_path.exists():
        raise FileNotFoundError(f"Multi-seed summary not found: {ms_path}")
    data = json.loads(ms_path.read_text(encoding="utf-8"))

    records = compute_all_stats(data)
    write_markdown_tables(records, Path(args.table_dir))
    plot_fig4_multiseed(data, records, Path(args.fig_dir) / "fig4_multiseed_stability.png")

    ocr_data = json.loads(Path(args.ocr_json).read_text(encoding="utf-8")) if args.ocr_json else DEFAULT_OCR_SEED42
    plot_fig6_ocr(ocr_data, Path(args.fig_dir) / "fig6_ocr_comparison.png")

    print(f"Generated figures in: {Path(args.fig_dir).resolve()}")
    print(f"Generated tables in:  {Path(args.table_dir).resolve()}")


if __name__ == "__main__":
    main()