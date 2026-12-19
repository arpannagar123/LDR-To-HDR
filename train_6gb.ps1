$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
$env:PYTHONUNBUFFERED = "1"

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = (Get-Command python -ErrorAction Stop).Source
}

$manifest = Join-Path $projectRoot "processed_dataset\train_metadata.parquet"
if (-not (Test-Path $manifest)) {
    throw "Training manifest not found: $manifest. Prepare the HDRTV1K dataset first."
}

Write-Host "Starting paired SDR-to-HDR AI training on the available device."
& $python (Join-Path $projectRoot "generate_gainmaps_npz.py")
if ($LASTEXITCODE -ne 0) {
    throw "HDR target preparation failed with exit code $LASTEXITCODE."
}

& $python (Join-Path $projectRoot "train_gm_diffusion.py") `
    --epochs 10 `
    --batch_size 8 `
    --patch_size 256
if ($LASTEXITCODE -ne 0) {
    throw "AI training failed with exit code $LASTEXITCODE."
}

Write-Host "Best model saved to checkpoints\hdrtv1k_pq_rgb\final_model\model.pt"
Write-Host "Restart the website to load the trained model."
