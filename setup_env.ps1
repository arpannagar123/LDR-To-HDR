# ==============================================================================
# Script: setup_env.ps1
# Description: Automated Environment Setup for GM-Diffusion (6 GB VRAM Optimization)
# Target Hardware: Windows 11 / NVIDIA RTX GPU (6 GB VRAM, e.g., RTX 4050/3060)
# ==============================================================================

[CmdletBinding()]
param(
    [string]$VenvPath = ".venv",
    [string]$CudaVersion = "cu118"
)

$ErrorActionPreference = "Stop"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " GM-Diffusion: Automated Environment Setup (6 GB VRAM Mode)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

# 1. Verify Python Installation
Write-Host "`n[Step 1/6] Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonCmd = Get-Command python -ErrorAction Stop
    $pyVersion = & python --version 2>&1
    Write-Host "Found Python: $pyVersion at $($pythonCmd.Source)" -ForegroundColor Green
} catch {
    Write-Error "Python was not found in PATH! Please install Python 3.10+ (64-bit) from https://www.python.org"
    exit 1
}

# 2. Create Python Virtual Environment (.venv)
Write-Host "`n[Step 2/6] Configuring Virtual Environment at '$VenvPath'..." -ForegroundColor Yellow
if (-not (Test-Path $VenvPath)) {
    Write-Host "Creating new virtual environment..." -ForegroundColor Gray
    python -m venv $VenvPath
    Write-Host "Virtual environment successfully created." -ForegroundColor Green
} else {
    Write-Host "Virtual environment already exists at '$VenvPath'. Re-using existing environment." -ForegroundColor Green
}

$venvPython = Join-Path $VenvPath "Scripts\python.exe"
$venvPip = Join-Path $VenvPath "Scripts\pip.exe"

if (-not (Test-Path $venvPython)) {
    Write-Error "Could not locate virtual environment python executable at '$venvPython'!"
    exit 1
}

# 3. Upgrade Core Packaging Utilities
Write-Host "`n[Step 3/6] Upgrading pip, setuptools, and wheel..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip setuptools wheel --quiet
Write-Host "Core packaging utilities upgraded." -ForegroundColor Green

# 4. Install PyTorch with CUDA 11.8 Support
Write-Host "`n[Step 4/6] Installing PyTorch with CUDA 11.8 support..." -ForegroundColor Yellow
Write-Host "Index URL: https://download.pytorch.org/whl/$CudaVersion" -ForegroundColor Gray
& $venvPip install torch torchvision torchaudio --index-url "https://download.pytorch.org/whl/$CudaVersion"

# 5. Install Core ML Libraries and Hardware-Optimization Packages
Write-Host "`n[Step 5/6] Installing ML & Low-VRAM Optimization Libraries..." -ForegroundColor Yellow

# Low-VRAM Attention Optimizer: xformers (matching CUDA 11.8 index)
Write-Host "--> Installing xformers (Memory-Efficient Attention)..." -ForegroundColor Gray
& $venvPip install xformers --index-url "https://download.pytorch.org/whl/$CudaVersion"

# Core Hugging Face and ML packages
Write-Host "--> Installing diffusers, transformers, accelerate, datasets, peft, opencv-python, pandas..." -ForegroundColor Gray
& $venvPip install diffusers transformers accelerate datasets peft opencv-python pandas

# 8-bit Optimizer: bitsandbytes (critical for 6 GB Adam optimizer states)
Write-Host "--> Installing bitsandbytes (8-bit AdamW optimizer)..." -ForegroundColor Gray
try {
    & $venvPip install bitsandbytes
} catch {
    Write-Host "[WARN] Standard bitsandbytes installation failed; attempting Windows-specific wheel..." -ForegroundColor Yellow
    & $venvPip install bitsandbytes-windows
}

# Fast Parquet manifest and IO utilities
Write-Host "--> Installing fast Parquet and numerical IO helpers (pyarrow, fastparquet, imageio, scipy, tqdm)..." -ForegroundColor Gray
& $venvPip install pyarrow fastparquet imageio scipy tqdm

# 6. Verify Installation and Hardware VRAM Budget
Write-Host "`n[Step 6/6] Verifying environment & GPU compute capacity..." -ForegroundColor Yellow

$verifyScript = @"
import sys
import torch

print(f'Python Version      : {sys.version.split()[0]}')
print(f'PyTorch Version     : {torch.__version__}')
cuda_available = torch.cuda.is_available()
print(f'CUDA Available      : {cuda_available}')

if cuda_available:
    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'Device Name         : {device_name}')
    print(f'Total VRAM          : {vram_gb:.2f} GB')
    
    if vram_gb <= 6.5:
        print('[STATUS] 6 GB VRAM detected. Strict low-VRAM optimizations (8-bit Adam, xformers, tiling) are REQUIRED.')
    else:
        print(f'[STATUS] VRAM budget: {vram_gb:.2f} GB.')
else:
    print('[WARNING] CUDA is NOT available to PyTorch! Training on GPU will fail.')

# Test xformers
try:
    import xformers
    print(f'xformers Version    : {xformers.__version__} (Enabled)')
except ImportError:
    print('[WARN] xformers not loaded. Memory-efficient attention may fallback to SDPA.')

# Test bitsandbytes
try:
    import bitsandbytes as bnb
    print(f'bitsandbytes        : {bnb.__version__} (8-bit Adam Available)')
except ImportError:
    print('[WARN] bitsandbytes not loaded.')

# Test Diffusers
try:
    import diffusers
    print(f'diffusers Version   : {diffusers.__version__}')
except ImportError:
    print('[ERROR] Diffusers failed to import!')
"@

& $venvPython -c $verifyScript

Write-Host "`n==================================================================" -ForegroundColor Green
Write-Host " Environment setup complete! Activate using: .venv\Scripts\Activate.ps1" -ForegroundColor Green
Write-Host "==================================================================" -ForegroundColor Green

