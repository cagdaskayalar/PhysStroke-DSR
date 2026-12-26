# PhysStroke-DSR: Physics-Guided Illumination & Stroke-Preserving Document Shadow Removal

Official PyTorch implementation of **PhysStroke-DSR**, a lightweight (`2.17M` parameters), mask-free deep restoration framework for high-resolution document shadow removal.

## Key Highlights
- **Black-Safe Multiplicative Illumination Field:** Combines a crop-invariant local max-envelope illumination prior with a bounded multiplicative log-gain field ($Y_{\text{illum}} = X \odot \exp(\hat{g}),\; \hat{g} \in [-3, 3]$), lifting deep cast shadows up to `20.1x` while preserving pure black ink and dark backgrounds without additive washout.
- **Gated High-Frequency Stroke Refiner:** A lightweight Sobel/Laplacian-guided gated residual branch that sharpens character boundaries while leaving clean paper untouched.
- **Mask-Free Signed Stroke-Polarity Loss:** Supervises ink-vs-paper gradient polarity directly from paired shadow-free targets without external shadow masks.
- **High-Resolution Efficiency:** Processes `1024px` documents in **`121.7 ms`** (`~8.2 FPS`) with only **`1.33 GB` peak VRAM** on an NVIDIA RTX 5080 (pure `float32`).

## Main Results (50 Epochs, `seed=42`, Pure `float32`, Mask-Free)

### 1. In-Domain Ablation on SD7K (`N = 760`, `max_side = 1024`)
| Model | Components | Params | PSNR (↑) | SSIM (↑) | RMSE (↓) | LPIPS (↓) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A0** | NAF-UNet Baseline (RGB residual, Charbonnier) | 2.15M | 31.26 | 0.9711 | 7.22 | **0.0170** |
| **A1** | + Local-Max Prior + Log-Illum Field + SSIM | 2.15M | **31.31** | 0.9746 | **7.19** | 0.0219 |
| **A2** | A1 + Gated Stroke Refiner | 2.17M | 31.06 | 0.9750 | 7.38 | 0.0232 |
| **A3** | A2 + FFT Frequency Loss | 2.17M | 31.08 | 0.9751 | 7.37 | 0.0231 |
| **A4 (Ours)** | A3 + **StrokePolarityLoss** (`PhysStroke-DSR`) | 2.17M | 31.25 | **0.9756** | 7.22 | 0.0221 |

### 2. Zero-Shot Cross-Dataset Generalization (`A0` vs `A4`, Trained Only on SD7K)
| Dataset (Unseen) | Split | PSNR (`A0 → A4`) | SSIM (`A0 → A4`) | RMSE (`A0 → A4`) | LPIPS (`A0 → A4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kligler** | `test` (`N=28`) | `19.42 →` **22.56 dB** (`+3.15`, $p=1.5\times 10^{-8}$) | `0.9074 →` **0.9262** (`28/28`) | `28.65 →` **21.60** | `0.0804 →` **0.0701** |
| **Kligler** | `train` (`N=272`) | `23.27 →` **24.08 dB** (`+0.81`, $p=2.9\times 10^{-12}$) | `0.9281 →` **0.9415** (`272/272`) | `18.50 →` **16.81** | `0.0624` vs `0.0655` |
| **Jung** | `test` (`N=20`) | `17.35 →` **17.47 dB** (`+0.12`) | `0.8458 →` **0.8510** (`18/20`) | `35.51 →` **34.92** | `0.0758 →` **0.0752** |
| **Jung** | `train` (`N=67`) | `18.59 →` **18.89 dB** (`+0.30`, $p=7.3\times 10^{-5}$) | `0.9294 →` **0.9361** (`67/67`) | `30.41 →` **29.33** | `0.0722 →` **0.0630** |

### 3. Zero-Shot Downstream OCR (`Tesseract`, Kligler `N = 97` Text Pages)
- **CER (↓):** Input `76.70%` → `A0` `46.10%` → **`PhysStroke-DSR (A4)` `40.28%`** (`-5.82` pp, `61/97` wins, $p = 6.65 \times 10^{-4}$)
- **WER (↓):** Input `86.21%` → `A0` `65.11%` → **`PhysStroke-DSR (A4)` `61.70%`** (`-3.41` pp, `51/97` wins)

## Installation & Reproduction
```bash
python -m venv .venv
# Activate virtual environment, then install PyTorch (CUDA) and dependencies:
pip install -r requirements.txt
```

### Dataset Layout
Download SD7K, Kligler, and Jung from the official [DocShadow-SD7K](https://github.com/CXH-Research/DocShadow-SD7K) repository and place them under `data/sd7k/`, `data/kligler/`, and `data/jung/`.

```bash
# 1. Verify datasets & prepare 1024px cache
python scripts/01_verify_datasets.py
python scripts/01b_prepare_cache.py --workers 8

# 2. Train ablations (A0-A4) on SD7K
python scripts/02_train.py --ablation A0 --seed 42 --epochs 50 --batch-size 4
python scripts/02_train.py --ablation A4 --seed 42 --epochs 50 --batch-size 4

# 3. Evaluate & run paired Wilcoxon statistical tests
python scripts/03_eval_compare.py --baseline checkpoints/A0_seed42/best.pt --proposed checkpoints/A4_seed42/best.pt

# 4. Downstream OCR evaluation (requires Tesseract CLI)
python scripts/04_eval_ocr.py --baseline checkpoints/A0_seed42/best.pt --proposed checkpoints/A4_seed42/best.pt --split-dir data/kligler/train

# 5. Latency & VRAM benchmark + 300 DPI publication figures
python scripts/05_benchmark_speed.py
python scripts/06_make_figures.py
```

## License
Released under the [MIT License](LICENSE).
