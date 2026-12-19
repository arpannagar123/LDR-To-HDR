param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip

if ($CpuOnly) {
    & ".\.venv\Scripts\pip.exe" install torch --index-url https://download.pytorch.org/whl/cpu
    & ".\.venv\Scripts\pip.exe" install numpy opencv-python
} else {
    & ".\.venv\Scripts\pip.exe" install -r requirements.txt
}

& ".\.venv\Scripts\python.exe" -c "import torch, cv2, numpy; print('Setup OK | CUDA:', torch.cuda.is_available())"
Write-Host "`nDone! Run .\run_website.bat or: .\.venv\Scripts\python.exe app.py" -ForegroundColor Green
