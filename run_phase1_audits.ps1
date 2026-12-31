$ErrorActionPreference = "Stop"
Write-Host "=== Running Phase 1.1: SD7K Cross-Split pHash Leakage & Cluster Audit ===" -ForegroundColor Cyan
python scripts/20_audit_phash_leakage_and_clusters.py

Write-Host "`n=== Running Phase 1.2: Calibrated Permutation, H0-Bootstrap & FDR Stats ===" -ForegroundColor Cyan
python scripts/21_recompute_stats_perm_fdr.py

Write-Host "`n=== Running Phase 1.3: Physics Gain, 3-Region Gate & Calibration Audit ===" -ForegroundColor Cyan
python scripts/22_verify_physics_and_gate.py

Write-Host "`n=== ALL PHASE 1 AUDITS COMPLETE ===" -ForegroundColor Green
Write-Host "Outputs saved under results\eval_v2\"
