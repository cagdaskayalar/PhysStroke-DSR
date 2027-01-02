# Changelog

## [2.0.0] - 2027-01-02 (Major Revision)

### Added
- **Phase 1 Audits (`scripts/20`, `21`, `22`):**
  - 64-bit DCT `pHash` intra-cluster chaining (`0.00%`) and official SD7K `train`/`test` overlap audit (`299/760 = 39.34%` at `tau <= 8`), defining the **Clean-461** (`N=461, C=42, d_min > 8`) leakage-free evaluation manifest.
  - Paired cluster sign-flip permutation tests, centered two-level bootstrap, and global 80-test Benjamini–Hochberg FDR (`q80`).
  - Synthetic known-illumination calibration ($N=50$) and 3-region `M_gate` selectivity/dark-ink audit.
- **Phase 2 Leakage-Free Component Isolation & Crop-Scale Ablation (`scripts/23`, `24`, `configs/v2_phase2_*.yaml`):**
  - Strictly `pHash`-disjoint internal SD7K validation split (`5,770` train / `708` val, zero SD7K `test` access).
  - Stage-1 isolation (`B1_prior_only`, `B2_mult_only`, `B3_mult_tv`, `A1_tv`, `P1_prior_k9`, `P2_prior_ds2`).
  - 3-seed Stage-2 isolation (`A2`, `A3`, `A2_pol_only` × seeds `42, 123, 2026` vs. `A4_256`).
  - `512px` crop-scale ablation (`A4_ft512`, `A4_crop512`, `batch_size=2, grad_accum_steps=4, float32`).
- **Phase 3 External Baselines (`scripts/25`, `26`):**
  - Protocol-matched `1024px` evaluation of Jung'18 Water-Filling, Bako'16 Background Division, and official DocRes (CVPR 2024, `15.20M`).
- **Phase 4 Manuscript, Figures & Reviewer Response:**
  - Synchronized `in_ch = 6` (`ds=4, k=5`) and loss weights (`ssim=0.10, fft=0.02, stroke_pol=0.03, tv=0.0`) across text and `fig0_architecture.png`.
  - Updated `fig1_qualitative_comparison.png`, `fig3_efficiency_pareto.png`, and `fig6_ocr_comparison.png` (300 DPI).
  - Reframed OCR evaluation as *OCR Consistency Against Clean-GT Transcripts*, separated detailed tables into `paper/supplementary.qmd`, added `Table 1` Related Work comparison, Generative AI & Dataset Licensing declarations, and `RESPONSE_TO_REVIEWERS.md`.

## [1.0.1] - 2026-12-28
- Initial Zenodo archival release (`https://doi.org/10.5281/zenodo.25733454`) with 5-seed `A0_ssim`, `A1`, `A4` (`last.pt`) and FSENet benchmark.
