@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup_new_laptop.ps1 first, or using system python...
    python app.py
) else (
    ".venv\Scripts\python.exe" app.py
)
pause
