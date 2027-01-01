# PhysStroke-DSR v2.0 — Phase 3.1 External Baselines Runner
#
# Modes:
#   -ClassicalOnly   : Runs Jung (2018) Water-Filling + Bako (2016) BG Division on CPU
#                      (safe to run in parallel while GPU trains Phase 2.3/2.4!).
#   -EvalExternalDir : Evaluates open-source deep model outputs placed under
#                      results/external_preds/<method>/<split>/<stem>.png
#   -ShowDocResGuide : Prints copy-paste commands to run official DocRes (CVPR 2024)
#                      deshadowing inference on all 5 splits.

param(
    [switch]$ClassicalOnly,
    [switch]$EvalExternalDir,
    [switch]$ShowDocResGuide,
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

if ($ShowDocResGuide) {
    Write-Host @"
=== Official DocRes (CVPR 2024, 15.2M) Setup & Inference Guide ===
Repo: https://github.com/ZZZHANG-jx/DocRes

1) Clone official repo alongside PhysStroke-DSR:
   git clone https://github.com/ZZZHANG-jx/DocRes external_baselines/DocRes
   # Download official `docres.pkl` checkpoint from the DocRes README link
   # and place it at: external_baselines/DocRes/checkpoints/docres.pkl

2) Run DocRes deshadowing on all 5 splits (once GPU is free):
   foreach (`$pair in @(
       @("sd7k_test",     "data/sd7k_1024/test/input"),
       @("kligler_test",  "data/kligler/test/input"),
       @("kligler_train", "data/kligler/train/input"),
       @("jung_test",     "data/jung/test/input"),
       @("jung_train",    "data/jung/train/input")
   )) {
       `$slug = `$pair[0]; `$inDir = `$pair[1]
       `$outDir = "results/external_preds/DocRes/`$slug"
       New-Item -ItemType Directory -Force -Path `$outDir | Out-Null
       python external_baselines/DocRes/inference.py --task deshadowing --im_path `$inDir --out_folder `$outDir
   }

3) Evaluate DocRes under identical PhysStroke-DSR [0,1] RGB 1024px + Clean-461 protocol:
   powershell -ExecutionPolicy Bypass -File .\run_phase3_1_baselines.ps1 -EvalExternalDir -Device cuda
"@ -ForegroundColor Cyan
    exit 0
}

if ($ClassicalOnly -or (-not $EvalExternalDir)) {
    Write-Host "=== Phase 3.1a: Classical Baselines (Jung Water-Filling + Bako BG Division) ===" -ForegroundColor Cyan
    Write-Host "Running with --device $Device (zero GPU impact if device=cpu)..." -ForegroundColor Yellow
    python scripts/25_eval_classical_baselines.py --methods jung_wf bako_bg --device $Device
}

if ($EvalExternalDir) {
    Write-Host "`n=== Phase 3.1b: Evaluating External Deep Baseline Predictions ===" -ForegroundColor Cyan
    python scripts/26_eval_external_preds.py --preds-root results/external_preds --device $Device
}

Write-Host "`n=== PHASE 3.1 RUN COMPLETE ===" -ForegroundColor Green
