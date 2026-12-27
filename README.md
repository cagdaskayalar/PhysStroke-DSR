# PhysStroke-DSR

**PhysStroke-DSR: Physics-Guided Illumination and Stroke-Preserving Network for Mask-Free Document Shadow Removal**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

**PhysStroke-DSR** is a lightweight (**2.17M parameters**, **13.5× smaller** than FSENet/DocShadow), single-pass, mask-free neural network for native high-resolution ($1024\times 1024$) document shadow removal.

- **Stage 1 — Physics-Guided Multiplicative Illumination Recovery (`2.15M` params):** A zero-parameter `MultiScaleIllumPrior` guides a compact NAF-UNet backbone (`C=32`, blocks `(2,2,4,2)`) to predict a bounded multiplicative log-illumination gain field $\hat{g} \in [-3.0, +3.0]$ (up to $20.09\times$ local amplification while keeping black ink anchored at zero).
- **Stage 2 — Gradient-Gated Stroke Refiner (`0.02M` params):** Conditioned on fixed Sobel and Laplacian luminance cues, a spatially gated bounded residual ($\le 0.25$) harmonizes penumbra boundaries and non-multiplicative ambient color casts.
- **Mask-Free Composite Objective:** Trained end-to-end without shadow masks using Charbonnier (`1.0`), SSIM (`0.2`), 2D FFT (`0.05`), `StrokePolarityLoss` (`0.10`), and anisotropic illumination TV (`0.01`).

## Key Results (Pure `float32`, NVIDIA RTX 5080)

### In-Domain SD7K Test ($N=760$, `max_side=1024`, `seed=42`)
| Method | Params (M) | 1024px GFLOPs | 1024px Time (ms) | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ | LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Shadowed Input | — | — | — | 15.97 | 0.8965 | 44.02 | 0.1060 |
| FSENet / DocShadow (official `SD7K.pth`) | 29.40 | 160.03 | 48.40 | 29.26 | 0.9583 | 9.12 | 0.0588 |
| A0 (NAF-UNet Base, Charb) | 2.15 | 244.91 | 94.47 | 31.26 | 0.9711 | 7.22 | **0.0170** |
| A0\_ssim (NAF-UNet + SSIM control) | 2.15 | 244.91 | 94.47 | 31.28 | 0.9752 | 7.21 | 0.0207 |
| **PhysStroke-DSR (A4, 50 ep)** | **2.17** | 281.01 | 121.73 | **31.25** | **0.9756** | **7.22** | 0.0221 |

- **vs. FSENet/DocShadow on SD7K:** **+1.99 dB PSNR** ($p = 4.02\times 10^{-91}$), **+0.0173 SSIM**, **760/760 (100%) LPIPS wins**.

### 3-Seed Robustness (`A0_ssim` vs. `A4`, `seeds = {42, 123, 2026}`, `mean ± std`)
| Benchmark Split ($N$) | Model | PSNR (dB) ↑ | SSIM ↑ | RMSE ↓ | LPIPS ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SD7K `test`** (760) | `A0_ssim` | 31.31 ± 0.03 | 0.9754 ± 0.0002 | 7.18 ± 0.03 | **0.0209 ± 0.0001** |
| | **A4 (Ours)** | 31.30 ± 0.11 | **0.9756 ± 0.0001** | 7.19 ± 0.08 | 0.0218 ± 0.0004 |
| **Kligler `test`** (28) | `A0_ssim` | 21.22 ± 1.32 | 0.9231 ± 0.0025 | 24.69 ± 3.04 | 0.0764 ± 0.0060 |
| | **A4 (Ours)** | **21.71 ± 0.94** | **0.9247 ± 0.0034** | **23.61 ± 2.39** | **0.0740 ± 0.0059** |
| **Kligler `train`** (272) | `A0_ssim` | **24.54 ± 1.39** | 0.9409 ± 0.0011 | **16.22 ± 2.50** | **0.0629 ± 0.0030** |
| | **A4 (Ours)** | 23.90 ± 0.16 | **0.9415 ± 0.0002** | 17.32 ± 0.48 | 0.0667 ± 0.0012 |
| **Jung `test`** (20) | `A0_ssim` | 16.76 ± 0.72 | 0.8470 ± 0.0036 | 37.78 ± 3.03 | **0.0769 ± 0.0052** |
| | **A4 (Ours)** | **17.15 ± 0.28** | **0.8495 ± 0.0014** | **36.27 ± 1.18** | 0.0775 ± 0.0026 |
| **Jung `train`** (67) | `A0_ssim` | 18.55 ± 0.52 | 0.9325 ± 0.0032 | 30.80 ± 1.97 | 0.0639 ± 0.0047 |
| | **A4 (Ours)** | **18.91 ± 0.03** | **0.9359 ± 0.0002** | **29.35 ± 0.02** | **0.0607 ± 0.0020** |

- **Zero-shot stability:** Bounded multiplicative physics reduces seed-to-seed zero-shot PSNR standard deviation by **1.4×** (Kligler `test`), **8.8×** (Kligler `train`), **2.5×** (Jung `test`), and **18.7×** (Jung `train`), while winning 3-seed mean SSIM on **all 5 splits** and mean PSNR/RMSE on **3 of 4 zero-shot splits**.

### Zero-Shot vs. FSENet & Dual-Engine OCR (`seed=42`)
- **vs. FSENet/DocShadow across all 3 benchmarks ($N=1,147$):** FSENet attains higher zero-shot global PSNR/RMSE on Kligler and Jung `train`, whereas `A4` achieves **1,142 / 1,147 (99.56%) LPIPS wins** (FSENet degrades zero-shot LPIPS worse than the shadowed input on all 4 splits) and higher or equal SSIM on every split.
- **Neural EasyOCR on Kligler `test` ($N=28$):** `A4` ranks **#1 overall** (**0.2199 CER / 0.5898 WER**), outperforming FSENet (`0.3606` CER / `0.7551` WER) by **-14.07 pp CER** ($p = 1.54\times 10^{-6}$) and `A0_ssim` by **-1.61 pp CER** ($p = 0.039$).
- **Tesseract OCR on Kligler `test` ($N=17$):** `A4` (`0.5808` CER / `0.9028` WER) beats FSENet (`0.6698` CER / `1.0098` WER) by **-8.90 pp CER** and **-10.70 pp WER** ($p = 9.66\times 10^{-3}$).

## Quick Start

```bash
pip install -r requirements.txt

# Train PhysStroke-DSR (A4) or ablations (A0, A0_ssim, A1-A4)
python scripts/02_train.py --ablation A4 --seed 42 --epochs 50 --data-dir data/sd7k_1024

# Multi-seed evaluation (mean ± std across SD7K, Kligler, Jung)
python scripts/09_eval_multiseed.py --seeds 42 123 2026 --models A0_ssim A4

# Paired visual evaluation & Wilcoxon tests
python scripts/03_eval_compare.py --baseline checkpoints/A0_ssim_seed42/best.pt --proposed checkpoints/A4_seed42/best.pt --split-dir data/kligler/test

# Downstream Tesseract & EasyOCR evaluations
python scripts/04_eval_ocr.py --baseline checkpoints/A0_ssim_seed42/best.pt --proposed checkpoints/A4_seed42/best.pt --split-dir data/kligler/train
python scripts/08_eval_easyocr.py

# Render Quarto manuscript to Word (.docx)
quarto render paper/manuscript.qmd --to docx --output-dir _output
```

## License

This project is released under the [MIT License](LICENSE).
