param(
    [switch]$SmokeTest,
    [switch]$QuickSingleSeed,
    [switch]$FiveSeeds
)

$ErrorActionPreference = "Stop"

if ($SmokeTest) {
    Write-Host "=== Smoke Test (1 epoch, float32): verifying B2_mult_only converges cleanly ===" -ForegroundColor Cyan
    python scripts/02_train.py --config configs/v2_phase2_256.yaml --ablation B2_mult_only --seed 42 --epochs 1 --tag-suffix smoke
    Write-Host "Check Epoch 1 val_PSNR above: it should be ~24-28 dB (NOT 4.69 dB)." -ForegroundColor Green
    exit 0
}

# Default: 3 seeds for primary isolation (B1_prior_only, B2_mult_only) + 1 seed (42) for TV & prior sweep = 10 runs (~13-14h)
# -QuickSingleSeed: 1 seed (42) for all 6 variants = 6 runs (~8h)
# -FiveSeeds: 5 seeds for B1/B2/B3/A1_tv + 1 seed for P1/P2 = 22 runs (~30h)
if ($QuickSingleSeed) {
    $primarySeeds = @(42)
    $auxSeeds = @(42)
} elseif ($FiveSeeds) {
    $primarySeeds = @(7, 42, 123, 999, 2026)
    $auxSeeds = @(7, 42, 123, 999, 2026)
} else {
    $primarySeeds = @(42, 123, 2026)
    $auxSeeds = @(42)
}

$primaryVariants = @("B1_prior_only", "B2_mult_only")
$auxVariants = @("B3_mult_tv", "A1_tv", "P1_prior_k9", "P2_prior_ds2")

Write-Host "=== Phase 2.1 + 2.2 (float32, leakage-free internal val) ===" -ForegroundColor Cyan
Write-Host "Primary isolation ($($primarySeeds -join ',')): $($primaryVariants -join ', ')"
Write-Host "TV & Prior sweep  ($($auxSeeds -join ',')): $($auxVariants -join ', ')"

foreach ($var in $primaryVariants) {
    foreach ($sd in $primarySeeds) {
        $ckpt = "checkpoints_v2\${var}_seed${sd}\last.pt"
        if (Test-Path $ckpt) {
            Write-Host "[SKIP] Already finished: $ckpt" -ForegroundColor Yellow
            continue
        }
        Write-Host "`n>>> Training $var (seed=$sd) [float32, leakage-free]..." -ForegroundColor Green
        python scripts/02_train.py --config configs/v2_phase2_256.yaml --ablation $var --seed $sd
    }
}

foreach ($var in $auxVariants) {
    foreach ($sd in $auxSeeds) {
        $ckpt = "checkpoints_v2\${var}_seed${sd}\last.pt"
        if (Test-Path $ckpt) {
            Write-Host "[SKIP] Already finished: $ckpt" -ForegroundColor Yellow
            continue
        }
        Write-Host "`n>>> Training $var (seed=$sd) [float32, leakage-free]..." -ForegroundColor Green
        python scripts/02_train.py --config configs/v2_phase2_256.yaml --ablation $var --seed $sd
    }
}

Write-Host "`n=== Evaluating all Phase 2.2 checkpoints (including SD7K leakage-free subset) ===" -ForegroundColor Cyan
python scripts/23_eval_phase2_isolation.py --ckpt-dir checkpoints_v2 --ckpt-name last.pt

Write-Host "`n=== PHASE 2.1 + 2.2 COMPLETE ===" -ForegroundColor Green
Write-Host "Summary saved to results\eval_v2\phase2_isolation_summary.json"
