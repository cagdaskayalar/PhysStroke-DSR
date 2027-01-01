# Verified Literature Benchmark Reference Table on SD7K (Phase 3.1)

> **Protocol Note (Mandatory Footnote for Manuscript Table):** Published SD7K numbers below are compiled directly from their peer-reviewed primary sources and benchmark papers under their respective evaluation resolutions (`1024x1024` in Li et al. ICCV 2023 [arXiv:2308.14221v4, Table 2]; `768x768` retrained comparison in Liu et al. 2025 [arXiv:2504.00385v1, Table I]). Because input resizing, padding, and color/precision pipelines differ across papers, these numbers serve as **literature context**, whereas direct statistical comparisons in our main table use our identical `[0, 1]` RGB 1024px reflect-pad-to-32 + two-level `pHash` cluster protocol.

## Table A — Published SD7K (`1024x1024`) Benchmark from Li et al. (ICCV 2023, Table 2)

| Method | Venue | Type | Params (M) | SD7K PSNR ↑ | SD7K SSIM ↑ | SD7K RMSE ↓ | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Input (Shadowed) | — | — | — | 15.95 | 0.90 | 44.09 | Official SD7K test (`N=760`) |
| Shah et al. (2018) | ICASSP 2018 | Classical | — | 9.90 | 0.76 | 86.35 | Iterative illumination |
| Wang et al. (2019) | ICIP 2019 | Classical | — | 13.32 | 0.71 | 67.48 | Background estimation |
| Wang et al. (2020) | ICASSP 2020 | Classical | — | 15.31 | 0.85 | 47.88 | Local/global BG colors |
| Jung et al. (2018) | ACCV 2018 | Classical | — | 19.86 | 0.93 | 26.76 | Water-Filling |
| BEDSR-Net (Lin et al.) | CVPR 2020 | Deep (Doc) | 29.44 | 19.81* | 0.85* | 33.03* | *512px + SR upscaling (OOM at 1024px) |
| ShadowFormer (Guo et al.) | AAAI 2023 | Deep (Nat) | 11.35 | 22.69* | 0.84* | 19.65* | *512px + SR upscaling |
| AEFNet (Fu et al.) | CVPR 2021 | Deep (Nat) | 391.10 | 23.00* | 0.90* | 19.14* | *512px + SR upscaling |
| Mask-ShadowGAN (Hu et al.) | ICCV 2019 | Deep (Unp) | 28.29 | 24.82 | 0.85 | 15.43 | Native 1024px |
| BMNet (Zhu et al.) | CVPR 2022 | Deep (Nat) | 2.11 | 24.84* | 0.79* | 15.67* | *512px + SR upscaling |
| DHAN (Cun et al.) | AAAI 2020 | Deep (Nat) | 27.82 | 25.60* | 0.83* | 14.27* | *512px + SR upscaling |
| FSENet / DocShadow (Li et al.) | ICCV 2023 | Deep (Doc) | 29.34 | 28.68 | 0.97 | 9.98 | Native 1024px (`29.26 dB / 0.9583` under our `[0,1]` RGB protocol) |

## Table B — Recent Retrained SD7K (`768x768`) Comparison from Liu et al. (arXiv:2504.00385, Table I)

| Method | Venue | Params (M) | SD7K PSNR ↑ | SD7K SSIM ↑ | SD7K RMSE ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| BEDSR-Net | CVPR 2020 | 29.44 | 17.27 | 0.89 | 40.13 |
| HomoFormer | CVPR 2024 | — | 21.93 | 0.93 | 22.05 |
| ShadowFormer | AAAI 2023 | 11.35 | 26.32 | 0.97 | 13.01 |
| DocRes (Zhang et al.) | CVPR 2024 | 15.20 | 27.91 | 0.98 | 10.71 |
| BGShadowNet (Zhang et al.) | CVPR 2023 | — | 28.04 | 0.97 | 10.85 |
| ShadowDiffusion | CVPR 2023 | — | 29.41 | 0.97 | 9.69 |
| DocShadow / FSENet | ICCV 2023 | 29.34 | 29.99 | 0.98 | 8.38 |
| BMNet | CVPR 2022 | 2.11 | 30.23 | 0.97 | 8.31 |
| Contrast-Guided Diffusion (Liu et al.) | arXiv 2025 | — | 32.10 | 0.98 | 6.76 |

## Direct Controlled Evaluation in This Study (`[0, 1]` RGB, 1024px, Identical Protocol)

- **FSENet / DocShadow (ICCV 2023, `29.40M`, official weights):** SD7K `29.26 dB / 0.9583 SSIM / 0.1350 LP-VGG`
- **Jung et al. (2018) Water-Filling (classical, `0M`):** To be filled by `scripts/25_eval_classical_baselines.py`
- **Bako et al. (2016) Local/Global BG Division (classical, `0M`):** To be filled by `scripts/25_eval_classical_baselines.py`
- **DocRes (CVPR 2024, `15.20M`, official weights):** To be filled by `scripts/26_eval_external_preds.py`
- **PhysStroke-DSR `B1_prior_only` (`2.15M`, leakage-free 3-seed):** SD7K `31.15 ± 0.07 dB / 0.9727 SSIM / 0.0746 LP-VGG` (Clean-461: `31.62 dB / 0.9728`)
- **PhysStroke-DSR `A4` (`2.17M`, v1.0.1 5-seed):** SD7K `31.33 ± 0.095 dB / 0.9756 SSIM / 0.0958 LP-VGG`
