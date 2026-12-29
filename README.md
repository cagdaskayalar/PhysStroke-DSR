# PhysStroke-DSR

**PhysStroke-DSR: Physics-Guided Illumination Modeling and Structural Refinement for Mask-Free Document Shadow Removal**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25733454.svg)](https://doi.org/10.5281/zenodo.25733454)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](requirements.txt)

**Author:** Mehmet Çağdaş Kayalarlıoğulları  
Department of Software Engineering, İzmir Kâtip Çelebi University, İzmir, Türkiye  
Email: `y260234042@ogr.ikcu.edu.tr` · ORCID: [0009-0000-2793-7328](https://orcid.org/0009-0000-2793-7328)

![PhysStroke-DSR Architecture](paper/figures/fig0_architecture.png)

## Overview

**PhysStroke-DSR** is a compact (`2.17M` parameters, `281.01 GFLOPs`, `121.73 ms` at `1024×1024`), single-pass, mask-free architecture for camera-captured document shadow removal. It couples a physics-guided illumination estimation branch (`Stage 1`, operating standalone as **`A1`**: `2.15M` parameters, `246.73 GFLOPs`, `94.64 ms`) with a lightweight structural refinement package (`Stage 2`: `GatedStrokeRefiner` + FFT frequency-consistency loss + `StrokePolarityLoss`, forming the full **`A4`** model).

Rather than relying on single-seed test-set checkpoint selection, this repository provides a fully reproducible evaluation framework built on:

- **15 final-epoch (`last.pt`, epoch 50) runs** (`A0_ssim`, `A1`, `A4` × 5 seeds: `7, 42, 123, 999, 2026`), eliminating test-set checkpoint selection bias.
- **64-bit DCT GT pHash (τ = 8) document clustering** (`SD7K test C = 73`, `Kligler test C = 3`, `Kligler train C = 21`, `Jung test C = 20`, `Jung train C = 65`) to account for multi-capture document dependencies.
- **Two-level hierarchical bootstrap** (`C` document clusters × `K = 5` seeds, `B = 10,000`, `seed = 2026`) with **Holm–Bonferroni correction (`m = 4`, `H4`)** across qualifying splits (`C ≥ 8`). Splits with `C < 8` are reported strictly as descriptive.

## Key Results (`last.pt`, 5 Seeds, pHash τ = 8)

### In-Domain Performance — SD7K `test` (`N = 760` pages, `C = 73` documents)

| Model | Params | GFLOPs (1024px) | Latency (1024px) | PSNR (dB) ↑ | SSIM (`sk_def`) ↑ | SSIM (`gr_g11`) ↑ | LPIPS-Alex ↓ | LPIPS-VGG ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FSENet/DocShadow | 29.40M | 160.03 | 48.40 ms | 29.26 | 0.9583 | 0.9681 | 0.0588 | 0.1350 |
| `A0_ssim` (U-Net baseline) | 2.15M | 244.91 | 94.47 ms | 31.31 ± 0.02 | 0.9754 | 0.9811 | 0.0210 | 0.0864 |
| `A1` (Stage-1 operating point) | 2.15M | 246.73 | 94.64 ms | 31.24 ± 0.24 | 0.9747 | 0.9808 | 0.0215 | 0.0880 |
| **`A4` (Full PhysStroke-DSR)** | **2.17M** | **281.01** | **121.73 ms** | **31.33 ± 0.09** | **0.9756** | **0.9817** | **0.0219** | **0.0958** |

### Summary of Statistically Verified Trade-Offs (Two-Level Bootstrap, `Holm m = 4`)

- **Shared parameter efficiency:** With `13.5×` fewer parameters than `FSENet` (`2.17M` vs. `29.40M`), both `A4` (`+2.07 dB` PSNR, `+0.0172` SSIM, `H4 < 10⁻⁴`) and `A0_ssim` (`+2.05 dB` PSNR) substantially outperform `FSENet` in-domain; this margin is shared by the compact NAF-UNet backbone rather than unique to the physics branch. (Note that `FSENet`'s stronger internal downsampling yields lower `1024px` latency and VRAM.)
- **Stage-2 package (`A4 − A1`) & zero-shot generalization:** Adding the Stage-2 package improves SD7K SSIM (`+0.0009`, `H4 < 10⁻⁴`) and zero-shot Jung `train` SSIM (`+0.0022`, `H4 < 10⁻⁴`). Relative to `A0_ssim`, `A4` achieves significant zero-shot SSIM gains on both Jung `test` (`+0.0038`, `H4 = 0.016`) and Jung `train` (`+0.0040`, `H4 = 0.004`), and PSNR on Jung `test` (`+0.53 dB`, `H4 = 0.032`). On Jung `train`, `A4` is the only variant to significantly surpass `FSENet` in SSIM (`+0.0037`, `H4 = 0.0108`).
- **Explicit trade-offs:** The Stage-2 package increases `1024px` latency by `+28.6%` (`94.64 ms → 121.73 ms`) and raises in-domain `LPIPS-VGG` (`+0.0078` vs. `A1`, `H4 < 10⁻⁴`). On zero-shot Kligler `train` EasyOCR (`N = 238, C = 19`), no pairwise CER difference is statistically significant (`A4 − FSENet`: `-0.0154 [-0.0359, +0.0049]`, `p = 0.144`); Tesseract (`C = 7`) and Kligler `test` (`C = 3`) are descriptive only.

## Repository Structure

```text
PhysStroke-DSR/
├── configs/                # Training and ablation YAML configurations (base_sd7k.yaml: 50 ep, 5 seeds)
├── src/                    # Model architectures, physics illumination module, losses, datasets
├── scripts/                # End-to-end pipeline: 02 -> 15 -> 16 -> 17 -> 18 -> 19 -> 10
│   ├── 02_train.py                       # Train A0_ssim, A1, A4 across 5 seeds
│   ├── 10_generate_paper_assets.py       # Regenerates figure files fig4–fig6 (300 DPI) from JSON summaries
│   ├── 15_eval_unified_lastpt.py         # Unified 15-run last.pt evaluation
│   ├── 16_eval_a1_ocr_and_clustered_fsenet.py
│   ├── 17_cache_and_2level_bootstrap.py  # Build .npz caches, GT pHash (τ = 8) audit & 2-level bootstrap
│   ├── 18_eval_ocr_2level_train.py       # Two-level OCR bootstrap on Kligler train
│   └── 19_stratify_phash8.py             # GT pHash (τ = 8) exploratory CIELAB stratification
├── results/                # Tracked final JSON summaries (large .npz caches & weights excluded)
├── paper/                  # Quarto manuscript source (.qmd), IEEE CSL, BibTeX, 300-DPI figures
│   ├── manuscript.qmd
│   ├── sections/           # 01_introduction.qmd ... 06_conclusion.qmd
│   ├── figures/            # fig0_architecture.png ... fig6_ocr_comparison.png
│   ├── references.bib
│   └── build_docx.ps1      # Renders Word (.docx) manuscript via Quarto
├── requirements.txt
└── LICENSE
```

### Tracked JSON Summaries (`results/`)

- `results/eval_unified_lastpt/summary_15runs_lastpt.json` — produced by `scripts/15_eval_unified_lastpt.py` (5-seed `last.pt` aggregates across SD7K, Kligler, and Jung).
- `results/eval_final_lastpt/final_validation_lastpt.json` & `ocr_for_fig6_3models_lastpt.json` — produced by `scripts/16_eval_a1_ocr_and_clustered_fsenet.py` (epoch audit, stroke-edge gradient metrics, and 3-model OCR summary).
- `results/eval_final_lastpt/two_level_bootstrap_summary.json` & `two_level_bootstrap_phash8.json` — produced by `scripts/17_cache_and_2level_bootstrap.py` (default filename-cluster summary from Step A and primary GT `pHash τ = 8` two-level bootstrap summary from Step B).
- `results/eval_final_lastpt/two_level_ocr_kligler_train.json` — produced by `scripts/18_eval_ocr_2level_train.py` (two-level OCR bootstrap on Kligler `train`).
- `results/eval_final_lastpt/stratification_phash8.json` — produced by `scripts/19_stratify_phash8.py` (GT `pHash τ = 8` exploratory CIELAB stratification).

## Quick Start & Full Reproduction (`02 → 15 → 16 → 17 → 18 → 19 → 10`)

### 1. Environment & External Baseline Weights

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the public benchmark datasets (`SD7K`, `Kligler`, `Jung`) into `data/` (pre-resized SD7K `1024px` cache under `data/sd7k_1024/` via `scripts/01b_prepare_cache.py`).  
For the FSENet/DocShadow baseline, clone the official [DocShadow-SD7K](https://github.com/CXH-Research/DocShadow-SD7K) repository under `external/DocShadow-SD7K/` and place the official pretrained weight file at `external/DocShadow-SD7K/weights/SD7K.pth`.

### 2. Train All 15 Primary Runs (`02_train.py`)

```powershell
foreach ($abl in @("A0_ssim", "A1", "A4")) {
  foreach ($s in @(7, 42, 123, 999, 2026)) {
    python scripts/02_train.py --config configs/base_sd7k.yaml --ablation $abl --seed $s --data-dir data/sd7k_1024
  }
}
```

### 3. Unified `last.pt` Evaluation & Two-Level Bootstrap (`15 → 16 → 17 → 18 → 19`)

Large per-page `.npz` caches are excluded from this repository. Run script `17` **without** `--analyze-only` first to build `results/cache_lastpt_npz/cache_*.npz`, then re-run with `--analyze-only` for fast bootstrap recomputation:

```powershell
# Unified 15-run last.pt evaluation across SD7K, Kligler, and Jung
python scripts/15_eval_unified_lastpt.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

# Epoch audit, stroke-edge gradient metrics, and 3-model OCR evaluation
python scripts/16_eval_a1_ocr_and_clustered_fsenet.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

# Step A: Generate per-page/per-seed .npz caches + default two-level bootstrap summary
python scripts/17_cache_and_2level_bootstrap.py --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth

# Step B: Primary GT pHash (τ = 8) two-level bootstrap directly from generated .npz caches
python scripts/17_cache_and_2level_bootstrap.py `
  --analyze-only `
  --cluster-mode phash `
  --phash-thr 8 `
  --out results/eval_final_lastpt/two_level_bootstrap_phash8.json

# Two-level OCR bootstrap on Kligler train (builds cache_ocr_kligler_train.npz; add --analyze-only for fast re-runs)
python scripts/18_eval_ocr_2level_train.py `
  --fsenet-weight external/DocShadow-SD7K/weights/SD7K.pth `
  --cluster-mode phash `
  --phash-thr 8

# GT pHash (τ = 8) exploratory CIELAB stratification (Kligler C=24, Jung C=84)
python scripts/19_stratify_phash8.py
```

### 4. Regenerate Manuscript Figure Files (`fig4`–`fig6`, `10_generate_paper_assets.py`)

Works immediately from the tracked JSON summaries in `results/eval_unified_lastpt/` and `results/eval_final_lastpt/`:

```powershell
python scripts/10_generate_paper_assets.py
```

*Figure provenance note:* `fig4_multiseed_stability.png`, `fig5_clustered_stratification.png`, and `fig6_ocr_comparison.png` are regenerated directly by `scripts/10_generate_paper_assets.py`. The architecture diagram (`fig0_architecture.png`), qualitative/interpretability panels (`fig1_qualitative_comparison.png`, `fig2_physics_interpretability.png`, originally generated via `scripts/06_make_figures.py`), and the Pareto plot (`fig3_efficiency_pareto.png`, plotted from the SD7K benchmark & `scripts/05_benchmark_speed.py` measurements) are provided as static 300-DPI assets in `paper/figures/`.

### 5. Build the Manuscript (`.docx`)

Requires [Quarto](https://quarto.org/) (`>= 1.4`).

```powershell
powershell -ExecutionPolicy Bypass -File .\paper\build_docx.ps1
```

The compiled document is written to `paper/_output/PhysStroke-DSR_Manuscript.docx`.

## Citation

If you use this code or evaluation protocol in your research, please cite:

```bibtex
@article{kayalarliogullari2026physstrokedsr,
  title   = {PhysStroke-DSR: Physics-Guided Illumination Modeling and Structural Refinement for Mask-Free Document Shadow Removal},
  author  = {Kayalarl{\i}o{\u{g}}ullar{\i}, Mehmet {\c{C}}a{\u{g}}da{\c{s}}},
  year    = {2026},
  doi     = {10.5281/zenodo.25733454},
  note    = {Manuscript submitted for publication. Code and v1.0.1 archive available at https://github.com/cagdaskayalar/PhysStroke-DSR}
}
```

## License

This project is released under the [MIT License](LICENSE).
