@echo off
title Train SDR-to-HDR AI Model
cd /d "%~dp0"
set PYTHONUNBUFFERED=1

echo ================================================================
echo   Paired SDR-to-HDR AI Training
echo ================================================================

if not exist "processed_dataset\train_metadata.parquet" (
    echo [ERROR] Training manifest not found:
    echo         processed_dataset\train_metadata.parquet
    pause
    exit /b 1
)

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" generate_gainmaps_npz.py
if errorlevel 1 (
    echo.
    echo [ERROR] Could not prepare the paired HDR targets.
    pause
    exit /b 1
)

"%PYTHON%" train_gm_diffusion.py --epochs 10 --batch_size 8 --patch_size 256

if errorlevel 1 (
    echo.
    echo [ERROR] AI training failed. Check the error above.
) else (
    echo.
    echo [SUCCESS] Best model saved to:
    echo           checkpoints\hdrtv1k_pq_rgb\final_model\model.pt
    echo Restart the website to load the trained model.
)

pause
