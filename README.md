PhysStroke-DSRPhysStroke-DSR: Physics-Guided Illumination Modeling and Structural Refinement for Mask-Free Document Shadow RemovalLicense: MIT
Python 3.10+
PyTorchAuthor: Mehmet Çağdaş KayalarlıoğullarıDepartment of Software Engineering, İzmir Kâtip Çelebi University, İzmir, TürkiyeEmail: y260234042@ogr.ikcu.edu.tr · ORCID: 0009-0000-2793-7328OverviewPhysStroke-DSR is a compact (2.17M parameters, 281.01 GFLOPs, 121.73 ms at 1024×1024), single-pass, mask-free architecture for camera-captured document shadow removal. It couples a physics-guided illumination estimation branch (Stage 1, operating standalone as A1: 2.15M parameters, 246.73 GFLOPs, 94.64 ms) with a lightweight structural refinement package (Stage 2: GatedStrokeRefiner + FFT frequency-domain loss + StrokePolarityLoss, forming the full A4 model).Rather than relying on single-seed test-set checkpoint selection, this repository provides a fully reproducible evaluation framework built on:15 final-epoch (last.pt, epoch 50) runs (A0_ssim, A1, A4 × 5 seeds: 7, 42, 123, 999, 2026), eliminating test-set checkpoint selection bias.64-bit DCT GT pHash (τ = 8) document clustering (SD7K test C = 73, Kligler test C = 3, Kligler train C = 21, Jung test C = 20, Jung train C = 65) to account for multi-capture document dependencies.Two-level hierarchical bootstrap (C document clusters × K = 5 seeds, B = 10,000, seed = 2026) with Holm–Bonferroni correction (m = 4, H4) across qualifying splits (C ≥ 8). Splits with C < 8 are reported strictly as descriptive.Key Results (last.pt, 5 Seeds, pHash τ = 8)In-Domain Performance — SD7K test (N = 760 pages, C = 73 documents)ModelParamsGFLOPs (1024px)Latency (1024px)PSNR (dB) ↑SSIM (sk_def) ↑SSIM (gr_g11) ↑LPIPS-Alex ↓LPIPS-VGG ↓FSENet/DocShadow29.40M160.0348.40 ms29.260.95830.96810.05880.1350A0_ssim (U-Net baseline)2.15M246.7394.47 ms31.31 ± 0.020.97540.98110.02100.0864A1 (Stage-1 operating point)2.15M246.7394.64 ms31.24 ± 0.240.97470.98080.02150.0880A4 (Full PhysStroke-DSR)2.17M281.01121.73 ms31.33 ± 0.090.97560.98170.02190.0958Summary of Statistically Verified Trade-Offs (Two-Level Bootstrap, Holm m = 4)Shared parameter efficiency: With 13.5× fewer parameters than FSENet (2.17M vs. 29.40M), both A4 (+2.07 dB PSNR, +0.0172 SSIM, H4 < 10⁻⁴) and A0_ssim (+2.05 dB PSNR) substantially outperform FSENet in-domain; this margin is shared by the compact NAF-UNet backbone rather than unique to the physics branch. (Note that FSENet's stronger internal downsampling yields lower 1024px latency and VRAM.)Stage-2 package (A4 − A1) & zero-shot generalization: Adding the Stage-2 package improves SD7K SSIM (+0.0009, H4 < 10⁻⁴) and zero-shot Jung train SSIM (+0.0022, H4 < 10⁻⁴). Relative to A0_ssim, A4 achieves significant zero-shot SSIM gains on both Jung test (+0.0038, H4 = 0.016) and Jung train (+0.0040, H4 = 0.004), and PSNR on Jung test (+0.53 dB, H4 = 0.032). On Jung train, A4 is the only variant to significantly surpass FSENet in SSIM (+0.0037, H4 = 0.0108).Explicit trade-offs: The Stage-2 package increases 1024px latency by +28.6% (94.64 ms → 121.73 ms) and raises in-domain LPIPS-VGG (+0.0078 vs. A1, H4 < 10⁻⁴). On zero-shot Kligler train EasyOCR (N = 238, C = 19), no pairwise CER difference is statistically significant (A4 − FSENet: -0.0154 [-0.0359, +0.0049], p = 0.144); Tesseract (C = 7) and Kligler test (C = 3) are descriptive only.Repository StructurePhysStroke-DSR/
├── configs/                # Training and ablation YAML configurations
├── src/                    # Model architectures, physics illumination module, losses, datasets
├── scripts/                # Training, evaluation, two-level bootstrap, and figure scripts
│   ├── 10_generate_paper_assets.py       # Regenerates Figs. 3–6 (300 DPI) from JSON summaries
│   ├── 15_eval_unified_lastpt.py         # Unified 15-run last.pt evaluation
│   ├── 16_eval_a1_ocr_and_clustered_fsenet.py
│   ├── 17_cache_and_2level_bootstrap.py  # GT pHash (τ = 8) audit & two-level bootstrap
│   └── 18_eval_ocr_2level_train.py       # Two-level OCR bootstrap on Kligler train
├── results/                # JSON evaluation summaries (large .npz caches & weights excluded)
├── paper/                  # Quarto manuscript source (.qmd), IEEE CSL, BibTeX, 300-DPI figures
│   ├── manuscript.qmd
│   ├── sections/           # 01_introduction.qmd ... 06_conclusion.qmd
│   ├── figures/            # fig0_architecture.png ... fig6_ocr_comparison.png
│   ├── references.bib
│   └── build_docx.ps1      # Renders Word (.docx) manuscript via Quarto
├── requirements.txt
└── LICENSE
Quick Start & Reproduction1. Environment Setuppython -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
2. Re-run Two-Level pHash Bootstrap (from Cached Metrics)python scripts/17_cache_and_2level_bootstrap.py `
  --analyze-only `
  --cluster-mode phash `
  --phash-thr 8 `
  --out results/eval_final_lastpt/two_level_bootstrap_phash8.json
3. Regenerate Manuscript Figures (Figs. 3–6, 300 DPI)python scripts/10_generate_paper_assets.py
4. Build the Manuscript (.docx)Requires Quarto (>= 1.4).powershell -ExecutionPolicy Bypass -File .\paper\build_docx.ps1
The compiled document is written to paper/_output/PhysStroke-DSR_Manuscript.docx.CitationIf you use this code or evaluation protocol in your research, please cite:@article{kayalarliogullari2026physstrokedsr,
  title   = {PhysStroke-DSR: Physics-Guided Illumination Modeling and Structural Refinement for Mask-Free Document Shadow Removal},
  author  = {Kayalarl{\i}o{\u{g}}ullar{\i}, Mehmet {\c{C}}a{\u{g}}da{\c{s}}},
  year    = {2026},
  note    = {Manuscript submitted for publication. Code available at https://github.com/cagdaskayalar/PhysStroke-DSR}
}
LicenseThis project is released under the MIT License.