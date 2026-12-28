# PhysStroke-DSR — Final `v1` Manuscript Source Package

Modular **Quarto (`.qmd`) + Zotero-compatible BibTeX (`references.bib`) + offline IEEE CSL (`styles/ieee.csl`)** manuscript source package for:

> **PhysStroke-DSR: Physics-Guided Illumination Modeling and Structural Refinement for Mask-Free Document Shadow Removal**  
> Mehmet Çağdaş Kayalarlıoğulları (Department of Software Engineering, İzmir Kâtip Çelebi University, İzmir, Türkiye)

## Package Contents
- `paper/manuscript.qmd` — Root manuscript YAML, calibrated Abstract, Declarations, and section includes.
- `paper/sections/01_introduction.qmd` through `06_conclusion.qmd` — Full IMRaD sections grounded in the 15-run `last.pt` (`A0_ssim`, `A1`, `A4` × 5 seeds) + GT `pHash` ($\tau=8$) two-level bootstrap (`Holm m=4`) protocol.
- `paper/references.bib` & `paper/styles/ieee.csl` — Verified 30-entry BibTeX library (including 2024–2026 baselines) and offline IEEE citation style.
- `paper/build_docx.ps1` — PowerShell helper to compile `paper/_output/PhysStroke-DSR_Manuscript.docx`.
- `scripts/10_generate_paper_assets.py` — Updated 300-DPI figure generator reading your final JSON outputs (`summary_15runs_lastpt.json`, `two_level_bootstrap_phash8.json`, and `ocr_for_fig6_3models_lastpt.json`) to produce sequential `fig4_multiseed_stability.png` (3 groups: `A0_ssim`, `A1`, `A4`), `fig5_clustered_stratification.png`, and `fig6_ocr_comparison.png` (5 bars: `Input`, `FSENet`, `A0_ssim`, `A1`, `A4`).

## Quick Reproduction Steps (Windows PowerShell, from Repo Root)

### 1. Regenerate 300-DPI Figs. 4, 5, and 6 from Your Saved JSONs
Make sure your existing qualitative/efficiency figures are named in `paper/figures/` as:
- `fig0_architecture.png` (included)
- `fig1_qualitative_comparison.png`
- `fig2_physics_interpretability.png`
- `fig3_efficiency_pareto.png` (rename your existing `fig4_efficiency_pareto.png` to `fig3_efficiency_pareto.png` for clean sequential numbering)

Then run:
```powershell
python scripts/10_generate_paper_assets.py `
  --unified-json results/eval_unified_lastpt/summary_15runs_lastpt.json `
  --twolevel-json results/eval_final_lastpt/two_level_bootstrap_phash8.json `
  --ocr-json results/eval_final_lastpt/ocr_for_fig6_3models_lastpt.json `
  --fig-dir paper/figures
```

### 2. Compile Word (`.docx`) Manuscript
```powershell
.\paper\build_docx.ps1
```
Output is written to `paper/_output/PhysStroke-DSR_Manuscript.docx`.
