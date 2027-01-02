# Point-by-Point Response to Reviewers — PhysStroke-DSR (Major Revision v2.0)

We thank both reviewers for their thorough, constructive, and technically thorough evaluations. Every concern raised by Reviewer 1 and Reviewer 2 has been addressed through new leakage-free experiments, quantitative audits, additional external baselines, and comprehensive manuscript revisions. Below we provide a point-by-point response citing exact sections, tables, scripts, and verified numerical results.

---

## Summary of Major Revisions (v2.0)

1. **Official SD7K Cross-Split Leakage Discovery & Leakage-Free Internal Validation Split (`scripts/20_audit_phash_leakage_and_clusters.py`, `scripts/02_train.py`):**
   - Audited 64-bit DCT `pHash` across all five evaluation splits and SD7K `train` ($6{,}478$ pages, $4{,}855$ clusters): intra-cluster chaining is strictly **$0.00\%$** across all five splits (`max=0` on SD7K `test`, Kligler `test`, Jung `test`; `max=2` on Kligler `train`, Jung `train`).
   - Discovered substantial physical-document overlap in the official SD7K `train`/`test` split: `tau<=0`: $7/760$ ($0.92\%$), `tau<=4`: $145/760$ ($19.08\%$), `tau<=8`: **$299/760$ ($39.34\%$, $31/73$ clusters)**.
   - Established both a strictly leakage-free internal train/val split (`5,770` train / `708` `pHash`-disjoint val, zero SD7K `test` access) and a strictly leakage-free SD7K test subset (**Clean-461**, $N=461, C=42, d_{\min} > 8$).
2. **Calibrated Two-Level Permutation + Global Cross-Family BH-FDR (`scripts/21_recompute_stats_perm_fdr.py`):**
   - Added paired cluster sign-flip permutation tests, centered two-level bootstrap, and global 80-test Benjamini--Hochberg FDR ($q_{80}$). All primary Jung `A4 − A0_ssim` and Kligler `A1 − A0_ssim` findings survive $q_{80} < 0.05$.
3. **Physics Calibration, `M_gate` 3-Region Audit & Black-Safe Scope (`scripts/22_verify_physics_and_gate.py`):**
   - Synthetic known-illumination calibration ($N=50$): `A1` achieves Spearman $\rho = 0.853, \text{MAE} = 0.063$ (real SD7K $\rho = 0.959$); `A4` preserves $\rho = 0.843$ with offset $\text{MAE} = 0.391$.
   - 3-region `M_gate` audit showed near-saturation ($0.935$--$0.973$) across dark ink, edges, and paper, shifting dark ink by $+0.0474$ on SD7K. Strict *"black-safe"* claims are now restricted exclusively to `A1`.
4. **Controlled Component Isolation (`scripts/23_eval_phase2_isolation.py`, `scripts/24_eval_phase2_stage2_and_crop.py`) & Crop-Scale Ablation (`256px` vs. `512px`):**
   - Stage-1 isolation (`B1_prior_only`, `B2_mult_only`, `B3_mult_tv`, `A1_tv`, `P1_prior_k9`, `P2_prior_ds2`) proves `MultiScaleIllumPrior` is the primary driver (`B1` beats `B2` by $+1.35\text{ dB}$ on Clean-461), while the multiplicative head trades $\sim 0.9\text{ dB}$ for black-safe calibration and TV is negligible.
   - Stage-2 isolation (`A2`, `A3`, `A2_pol_only` × 3 seeds, leakage-free `float32`): `A2_pol_only` (`+ StrokePolarityLoss`) is the strongest single Stage-2 loss contributor, improving over `A2` across all splits (SD7K `30.67 → 30.78 dB`, Clean-461 `30.95 → 31.01 dB`, best SD7K LP-VGG `0.0929`, best Kligler `train` LP-VGG `0.1814`, Jung `test` `+0.48 dB` / `+0.0049` SSIM / LP-VGG `0.1818 → 0.1716`, Jung `train` `+0.69 dB` / `+0.0042` SSIM / LP-VGG `0.1879 → 0.1724`); `A3` (`+ FFT`) adds a smaller complementary Jung gain (`+0.26/+0.49 dB`), and combining both (`A4_256`) maximizes Jung raw PSNR/SSIM (`17.19 / 0.8477`, `18.87 / 0.9353`) at a mild SD7K/Kligler LP-VGG trade-off.
   - Crop-scale ablation (`seed=42`, leakage-free `float32`): scaling $256\text{px} \to 512\text{px}$ lifts `A4` from $30.61$ to **$32.83\text{ dB}$** on Full-760 (**$32.97\text{ dB}$** on Clean-461, $+2.21\text{ dB}$) and $+2.26\text{ dB}$ on Kligler `train` ($23.86\text{ dB}$; calibrated $31.30\text{ dB}$).
5. **Expanded External Baselines (`scripts/25`, `scripts/26`) & Symmetric White-Balance Proof:**
   - Evaluated **Jung Water-Filling**, **Bako Background Division**, official **DocRes (CVPR 2024, 15.20M)**, and official **FSENet (29.40M)** under the identical `[0, 1]` RGB $1024\text{px}$ + Clean-461 protocol, plus a verified published SD7K reference table.
   - Affine calibration demonstrates a symmetric cross-domain white-balance shift ($+6.20$--$6.55\text{ dB}$ for SD7K-trained models on Kligler/Jung; $+6.74\text{ dB}$ for Kligler/Jung-trained DocRes on SD7K).
6. **Code--Paper Synchronization, OCR Reframing & Editorial Polish:**
   - Synchronized `in_ch = 6` (`3 RGB + 3 local_ratio`, `ds=4, k=5`) and exact loss weights (`ssim=0.10, fft=0.02, stroke_pol=0.03, tv=0.0`) in Section 3.
   - Reframed Section 4.7 as **"OCR Consistency Against Clean-GT Transcripts"** with explicit Limitations.
   - Clarified **parameter efficiency** vs. higher GFLOPs/latency/VRAM relative to FSENet in Abstract, Introduction, Experiments, and Limitations.
   - Removed self-praising adjectives, moved detailed CIELAB tertile numbers to Supplementary Material, added the Related Work comparison table (`Table 1`), and added Generative AI and Dataset Licensing declarations.

---

## Detailed Responses to Reviewer 1

- **R1-M1 / External Baselines:** Expanded from 1 external baseline (`FSENet`) to **4 protocol-matched external baselines** (`Jung'18 WF`, `Bako'16 BG`, official `DocRes CVPR 2024`, official `FSENet`) plus a contextual 11-method published SD7K table (Section 4.6, Tables 10--11).
- **R1-M2 / Crop-Scale Mismatch (`256px` vs. `1024px`) & `A4-FT` Documentation:** Fully documented `A4_ft512` (15ep, `lr=5e-5`, `bs=2x4`) and `A4_crop512` (50ep, `lr=3e-4`, `bs=2x4`) in Section 3.4 and evaluated in Section 4.3.3 (Table 7), showing $+2.21\text{ dB}$ on Clean-461 ($32.97\text{ dB}$) and $+2.26\text{ dB}$ on zero-shot Kligler `train`.
- **R1-M3 / Component Isolation (Stage 1 & Stage 2):** Added full leakage-free Stage-1 isolation (`B1`, `B2`, `B3`, `A1_tv`, `P1`, `P2`, Section 4.3.1, Table 5) and 3-seed Stage-2 isolation (`A2`, `A3`, `A2_pol_only` vs. `A4_256`, Section 4.3.2, Table 6), confirming `StrokePolarityLoss` as the strongest single Stage-2 loss contributor (`0.0929` SD7K LP-VGG, `0.1814` Kligler `train` LP-VGG, `+0.48`--`+0.69 dB` Jung PSNR over `A2`).
- **R1-M4 / Validation Split & Leakage Audit:** Replaced test-set validation monitoring with a strictly `pHash`-disjoint internal SD7K split (`5,770/708`), audited official SD7K cross-split leakage ($39.34\%$), and verified all gains on Clean-461 ($N=461, C=42$).
- **R1-M5 / Efficiency vs. Parameter Count:** Explicitly distinguished parameter compactness ($13.5\times$ fewer parameters than FSENet) from compute/memory ($281.01$ vs. $160.03$ GFLOPs, $121.73$ vs. $48.40\text{ ms}$, $1{,}361.3$ vs. $568.9\text{ MB}$ VRAM) in Abstract, Introduction, Section 4.2 (Table 4), and Limitations.
- **R1-M6 / Black-Safe Claim & Stage-2 Residual:** Quantified `M_gate` saturation ($0.935$--$0.973$) and dark-ink shift ($+0.0474$) in Section 4.5 and restricted *"black-safe"* strictly to Stage 1 (`A1`).
- **R1-M7 / Code--Paper Discrepancies:** Synchronized `in_ch = 6` (`3 RGB + 3 local_ratio`) and exact loss weights (`ssim=0.10, fft=0.02, stroke_pol=0.03, tv=0.0`) in Section 3.1--3.2.
- **R1-M8 / OCR Evaluation Framing:** Renamed Section 4.7 to *"OCR Consistency Against Clean-GT Transcripts"*, clarified that clean-GT OCR outputs are consistency proxies rather than human transcriptions, and documented this explicitly in Limitations.
- **R1-M9 / Statistical Inference:** Added paired cluster sign-flip permutation testing, centered two-level bootstrap, and global 80-test BH-FDR ($q_{80}$) in Section 3.4 and Section 4.4 (Table 9).
- **R1-M10 / Language & Presentation:** Removed all self-praising adjectives (`rigorously`, `transparently`, `Honest zero-shot`, `sharp, reproducible`, `Crucially`), condensed repetitive narrative in Section 4.4, moved detailed CIELAB stratification tables to Supplementary Material, and added Generative AI and Dataset Licensing declarations.
- **R1-M11 / Reproducibility:** Updated repository and Zenodo `v2.0.0` release (`https://doi.org/10.5281/zenodo.25893574`; Concept DOI `https://doi.org/10.5281/zenodo.25733453`) with all leakage-free split manifests, new audit/evaluation scripts (`20`--`26`), and full per-sample caches.

---

## Detailed Responses to Reviewer 2 (Questions 1–10 & Priority Items)

- **R2-Q1 (`pHash` Chaining & Official SD7K Overlap):** Verified $0.00\%$ intra-cluster chaining across all five splits and documented the $39.34\%$ official SD7K `train`/`test` overlap (`Clean-461` subset) in Section 3.3 (Table 3) and Supplementary Section S1.
- **R2-Q2 (Validation Split Leakage):** Implemented strictly disjoint internal `5,770/708` validation split in `scripts/02_train.py` (zero SD7K `test` access) and retrained all `v2.0` isolation and crop-scale models under this protocol.
- **R2-Q3 (Disentangling Prior vs. Multiplicative Head vs. TV):** Resolved via `B1_prior_only`, `B2_mult_only`, `B3_mult_tv`, `A1_tv`, `P1_prior_k9`, and `P2_prior_ds2` (Section 4.3.1, Table 5).
- **R2-Q4 & Q5 (Bootstrap Calibration, Cross-Family FDR & `A1_seed123` Variance):** Added cluster sign-flip permutation tests and global $m=80$ BH-FDR ($q_{80}$, Section 4.4, Tables 8--9), and documented that `A1`'s SD7K std ($0.240\text{ dB}$) stems solely from `seed=123` ($30.81\text{ dB}$; remaining 4 seeds $31.34 \pm 0.038\text{ dB}$).
- **R2-Q6 (Physical Illumination Verification):** Validated `log_gain` on 50 synthetic known-illumination documents (`A1` $\rho=0.853, \text{MAE}=0.063$; `A4` $\rho=0.843, \text{MAE}=0.391$) and real SD7K (`rho=0.959`) in Section 4.5.
- **R2-Q7 (Why Kligler/Jung `train` Splits Are Used Zero-Shot):** Explained explicitly in Section 3.3 that Kligler and Jung are completely unseen during PhysStroke-DSR training, so their `train` splits provide higher-powered zero-shot testbeds ($C=21, C=65$) than Kligler `test` ($C=3$).
- **R2-Q8 (OCR Reference Proxy):** Reframed as *"OCR Consistency Against Clean-GT Transcripts"* (Section 4.7, Table 12) with explicit Limitations.
- **R2-Q9 (`M_gate` Selectivity & Dark-Ink Shift):** Conducted 3-region gate audit (Section 4.5), directly reporting gate saturation ($0.935$--$0.973$) and dark-ink shift ($+0.0474$), and restricting black-safety to `A1`.
- **R2-Q10 (Stage-2 Sub-Component Multi-Seed Isolation):** Addressed via 3-seed leakage-free `A2`, `A3`, and `A2_pol_only` runs (`results/eval_v2/phase2_3_4_summary.json`, Section 4.3.2, Table 6): `A2_pol_only` outperforms `A2` across every split and achieves the lowest LP-VGG on SD7K (`0.0929`), Kligler `train` (`0.1814`), and Jung `test` (`0.1716`), while combining `FFT + Polarity` (`A4_256`) maximizes Jung SSIM (`0.8477`/`0.9353`).
- **R2-Sec. 10 (Related Work Systematic Comparison Table):** Added Table 1 (`@tbl-related-work`) comparing 10 representative classical and deep document shadow-removal methods.
