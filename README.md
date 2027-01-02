# PhysStroke-DSR (v2.0.0)

**Physics-Guided Multiplicative Illumination Recovery and Gradient-Gated Stroke Refinement for Parameter-Efficient Document Shadow Removal**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI v2.0.0](https://zenodo.org/badge/DOI/10.5281/zenodo.25893574.svg)](https://doi.org/10.5281/zenodo.25893574)
[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25733453.svg)](https://doi.org/10.5281/zenodo.25733453)

**Author:** Mehmet Çağdaş Kayalarlıoğulları (Department of Software Engineering, İzmir Kâtip Çelebi University, İzmir, Türkiye)  
**ORCID:** [0009-0000-2793-7328](https://orcid.org/0009-0000-2793-7328)  
**Contact:** `y260234042@ogr.ikcu.edu.tr`

---

## Highlights of v2.0.0 (Major Revision)

- **Parameter-Efficient Two-Stage Architecture (`2.15M–2.17M` params):** $13.5\times$ fewer parameters than FSENet/DocShadow (`29.40M`) and $7.0\times$ fewer than DocRes (`15.20M`), with zero-parameter `MultiScaleIllumPrior` (`in_ch = 6`: 3 RGB + 3 local shading-ratio channels, `ds=4, k=5`) and bounded multiplicative gain (`A1`) + `GatedStrokeRefiner` (`A4`).
- **Official SD7K Cross-Split Leakage Discovery & Clean-461 Benchmark:** 64-bit DCT `pHash` auditing (`0.00%` intra-cluster chaining across all 5 splits) revealed that `299/760` (`39.34%`, `31/73` physical documents) of official SD7K `test` overlap with SD7K `train` at `tau <= 8`. All `v2.0` ablations use a strictly leakage-free internal `5,770/708` split and report both Full-760 and **Clean-461 (`N=461, C=42, d_min > 8`)**.
- **512px Crop-Scale Leap (`A4_crop512`):** Scaling training crops from `256px` to `512px` lifts leakage-free SD7K PSNR from `30.61` to **`32.83 dB`** (**`32.97 dB`** on Clean-461) and zero-shot Kligler `train` PSNR by `+2.26 dB` (`23.86 dB` raw / `31.30 dB` calibrated, LP-VGG `0.1755`).
- **Controlled Component Isolation (Stage 1 & Stage 2):**
  - Stage 1: `MultiScaleIllumPrior` drives `+1.35 dB` on Clean-461 (`B1_prior_only` `31.62` vs. `B2_mult_only` `30.27 dB`), while the multiplicative head provides calibrated log-illumination recovery (synthetic $\rho = 0.853, \text{MAE} = 0.063$; real SD7K $\rho = 0.959$) and strict black-safe zero-anchoring (`A1`).
  - Stage 2: 3-seed leakage-free isolation confirms `StrokePolarityLoss` (`A2_pol_only`) is the strongest single Stage-2 loss contributor (`30.78 dB` SD7K, `31.01 dB` Clean-461, lowest LP-VGG `0.0929` SD7K / `0.1814` Kligler `train`, `+0.48–0.69 dB` Jung PSNR over `A2`), while combining `FFT + Polarity` (`A4`) maximizes Jung SSIM (`0.8477`/`0.9353`).
- **Protocol-Matched External Baselines:** Unified `1024px [0, 1]` RGB evaluation of **Jung'18 Water-Filling**, **Bako'16 Background Division**, official **DocRes (CVPR 2024, `15.20M`)**, and official **FSENet (`29.40M`)**, demonstrating symmetric cross-domain affine white-balance shifts (`+6.20–6.55 dB` for SD7K models on Kligler/Jung; `+6.74 dB` for DocRes on SD7K).
- **Calibrated Two-Level Statistics:** Cluster sign-flip permutation tests, centered two-level `pHash` bootstrap, and global 80-test Benjamini–Hochberg FDR (`q80`).

## Key Results Summary (`float32`, `last.pt`)

| Model | Params | SD7K Full-760 (PSNR / SSIM / LPvgg) | Clean-461 (PSNR / SSIM) | Kligler-tr (Raw [Cal] / LPvgg) | Jung-te (Raw [Cal] / SSIM) | Jung-tr (Raw [Cal] / SSIM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Jung'18 WF (Classical) | — | 16.88 / 0.9082 / 0.1882 | 16.04 / 0.8962 | 18.22 [21.78] / 0.2066 | 13.99 [19.82] / 0.8122 | 16.73 [21.81] / 0.9112 |
| Bako'16 BG (Classical) | — | 19.41 / 0.9132 / 0.1395 | 19.99 / 0.9234 | 26.35 [28.45] / 0.1810 | 18.75 [23.36] / 0.8318 | 21.79 [24.69] / 0.9168 |
| DocRes (CVPR 2024)* | 15.20M | 21.46 [28.20] / 0.9482 / 0.1270 | 21.72 / 0.9527 | 27.56 [31.13] / 0.1699 | 21.54 [24.01] / 0.7866 | 23.34 [25.55] / 0.9319 |
| FSENet / DocShadow | 29.40M | 29.26 / 0.9583 / 0.1350 | — | 27.04 / 0.2386 | 17.45 / 0.8338 | 21.94 / 0.9319 |
| `A0_ssim` (5-seed, 256px) | 2.15M | 31.31±0.02 / 0.9754 / 0.0864 | — | — | — | — |
| `A1` (5-seed, 256px) | 2.15M | 31.24±0.24 / 0.9747 / 0.0880 | — | — | — | — |
| `A4` (5-seed, 256px) | 2.17M | 31.33±0.09 / 0.9756 / 0.0958 | — | — | — | — |
| `A2_pol_only` (3-seed, LF) | 2.17M | 30.78±0.13 / 0.9734 / 0.0929 | 31.01 / 0.9730 | 22.54 [30.68] / 0.1814 | 16.64 [23.32] / 0.8450 | 18.30 [25.37] / 0.9326 |
| `A4_ft512` (s42, LF) | 2.17M | 32.06 / 0.9743 / 0.0965 | 32.27 / 0.9735 | 21.88 [30.55] / 0.1945 | 16.95 [23.48] / 0.8460 | 18.70 [25.41] / 0.9347 |
| **`A4_crop512` (s42, LF)** | **2.17M** | **32.83 / 0.9751 / 0.0954** | **32.97 / 0.9740** | **23.86 [31.30] / 0.1755** | 16.45 [22.91] / 0.8430 | 18.12 [25.13] / 0.9311 |

*DocRes official weights were trained on Kligler + Jung + OSR (so SD7K is zero-shot for DocRes, whereas Kligler/Jung are zero-shot for PhysStroke-DSR).

## Reproducing v2.0 Experiments & Manuscript

```powershell
# Phase 1 audits (pHash leakage, 80-test BH-FDR, physics & M_gate calibration)
powershell -ExecutionPolicy Bypass -File .\run_phase1_audits.ps1

# Phase 2 leakage-free component isolation & 512px crop-scale ablation (float32)
powershell -ExecutionPolicy Bypass -File .\run_phase2_1_2.ps1
powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1

# Phase 3 classical & DocRes external baselines
powershell -ExecutionPolicy Bypass -File .\run_phase3_1_baselines.ps1 -ClassicalOnly -Device cuda
powershell -ExecutionPolicy Bypass -File .\run_phase3_1_baselines.ps1 -EvalExternalDir -Device cuda

# Phase 4.4 CPU-only figure generation & Quarto Word (.docx) manuscript build
python scripts/11_make_fig0_fig3_v2.py
python scripts/12_make_v2_figures_cpu.py --a4-ckpt checkpoints_v2\A4_seed42_crop512\last.pt
powershell -ExecutionPolicy Bypass -File .\paper\build_docx.ps1
```

## Citation

If you use this codebase, the SD7K Clean-461 leakage-free split manifest, or our two-level statistical evaluation scripts, please cite `CITATION.cff` or the Zenodo archive (`v2.0.0`: `https://doi.org/10.5281/zenodo.25893574`; all versions: `https://doi.org/10.5281/zenodo.25733453`).
