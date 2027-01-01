# PhysStroke-DSR v2.0 — Phase 2.3 (Stage-2 Isolation) & Phase 2.4 (512px Crop-Scale)
# All runs strictly use float32 and leakage-free internal val (zero SD7K/test access).
# Completed runs (existing last.pt) are automatically skipped so you can safely resume.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1              # Full Phase 2.3 + 2.4
#   powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1 -Stage2Only  # Only Phase 2.3 (A2, A3, A2_pol_only, A4_256)
#   powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1 -Crop512Only # Only Phase 2.4 (A4_256 + A4_ft512 + A4_crop512)
#   powershell -ExecutionPolicy Bypass -File .\run_phase2_3_4.ps1 -EvalOnly    # Only run evaluation script

param(
    [switch]$Stage2Only,
    [switch]$Crop512Only,
    [switch]$EvalOnly
)

$ErrorActionPreference = "Stop"

$Cfg256 = "configs/v2_phase2_256.yaml"
$Cfg512 = "configs/v2_phase2_512.yaml"
$Stage2Seeds = @(42, 123, 2026)

function Run-IfMissing {
    param(
        [string]$CkptPath,
        [string]$Label,
        [string[]]$PyArgs
    )
    if (Test-Path $CkptPath) {
        Write-Host "[SKIP] $Label already finished ($CkptPath)" -ForegroundColor DarkGray
        return
    }
    Write-Host "`n>>> Training $Label [float32, leakage-free]..." -ForegroundColor Green
    python scripts/02_train.py @PyArgs
}

if (-not $EvalOnly) {
    if (-not $Crop512Only) {
        Write-Host "=== Phase 2.3: Stage-2 Component Isolation (float32, leakage-free) ===" -ForegroundColor Cyan
        Write-Host "Variants (3 seeds: 42, 123, 2026): A2, A3, A2_pol_only | Anchor (seed 42): A4" -ForegroundColor Yellow

        foreach ($var in @("A2", "A3", "A2_pol_only")) {
            foreach ($s in $Stage2Seeds) {
                $ckpt = "checkpoints_v2\${var}_seed${s}\last.pt"
                Run-IfMissing -CkptPath $ckpt -Label "${var} (seed=$s)" -PyArgs @(
                    "--config", $Cfg256,
                    "--ablation", $var,
                    "--seed", "$s"
                )
            }
        }
    }

    # Leakage-free A4 (256px, seed=42) anchor is needed for both Phase 2.3 comparison & Phase 2.4 A4-FT init
    Run-IfMissing -CkptPath "checkpoints_v2\A4_seed42\last.pt" -Label "A4_256 anchor (seed=42)" -PyArgs @(
        "--config", $Cfg256,
        "--ablation", "A4",
        "--seed", "42"
    )

    if (-not $Stage2Only) {
        Write-Host "`n=== Phase 2.4: Crop-Scale Ablation (512px Fine-Tune & From-Scratch, float32) ===" -ForegroundColor Cyan
        Write-Host "1) A4_ft512   : 15 epochs @ 512px from A4_seed42/last.pt (lr=5e-5, bs=4x2)" -ForegroundColor Yellow
        Write-Host "2) A4_crop512 : 50 epochs @ 512px from scratch           (lr=3e-4, bs=4x2)" -ForegroundColor Yellow

        Run-IfMissing -CkptPath "checkpoints_v2\A4_seed42_ft512\last.pt" -Label "A4_ft512 (15ep fine-tune @ 512px)" -PyArgs @(
            "--config", $Cfg512,
            "--ablation", "A4",
            "--seed", "42",
            "--epochs", "15",
            "--lr", "5e-5",
            "--val-every", "5",
            "--init-from", "checkpoints_v2/A4_seed42/last.pt",
            "--tag-suffix", "ft512"
        )

        Run-IfMissing -CkptPath "checkpoints_v2\A4_seed42_crop512\last.pt" -Label "A4_crop512 (50ep scratch @ 512px)" -PyArgs @(
            "--config", $Cfg512,
            "--ablation", "A4",
            "--seed", "42",
            "--tag-suffix", "crop512"
        )
    }
}

Write-Host "`n=== Evaluating Phase 2.3 + 2.4 checkpoints (incl. 461-page clean SD7K & calibrated PSNR) ===" -ForegroundColor Cyan
python scripts/24_eval_phase2_stage2_and_crop.py --ckpt-dir checkpoints_v2 --ckpt-name last.pt

Write-Host "`n=== PHASE 2.3 + 2.4 COMPLETE ===" -ForegroundColor Green
Write-Host "Summary saved to results\eval_v2\phase2_3_4_summary.json" -ForegroundColor Green
