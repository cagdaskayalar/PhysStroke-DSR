# Build Word (.docx) manuscript from paper/manuscript.qmd
# Usage (from repo root): .\paper\build_docx.ps1

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $RepoRoot "paper")

if (-not (Test-Path "_output")) {
    New-Item -ItemType Directory -Path "_output" | Out-Null
}

Write-Host "Rendering manuscript.qmd -> _output/PhysStroke-DSR_Manuscript.docx ..." -ForegroundColor Cyan
quarto render manuscript.qmd --to docx --output-dir _output

Write-Host "Done! Output saved to paper\_output\PhysStroke-DSR_Manuscript.docx" -ForegroundColor Green
Pop-Location
