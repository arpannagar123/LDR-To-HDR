# Portable Pretrained SDR-to-HDR Diffusion Models

This folder is a self-contained copy of **only** the two pretrained diffusion models and the inference code needed to run them on another laptop (with an NVIDIA GPU or CPU-only):

- **GM-Diffusion (Gain-Map SOTA)** — `checkpoints/hdrtv1k_sota/final_model/model.pt` (`gain-map-diffusion`, Epoch 8, 52.6 MB)
- **Conditional Diffusion** — `checkpoints/hdrtv1k_diffusion/final_model/model.pt` (`conditional-diffusion`, Epoch 12, 21.4 MB)

No training scripts, dataset files, or other baseline models are included.

## Quick Setup on the New Laptop

1. Copy this entire `portable_diffusion_models` folder (or extract `portable_diffusion_models.zip`) onto the new laptop.
2. Open PowerShell inside the folder and create the Python environment (Python 3.10+ required):

   - **If the new laptop has an NVIDIA GPU (CUDA) or default PyPI PyTorch:**
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\setup_new_laptop.ps1
     ```
   - **If the new laptop has no NVIDIA GPU (CPU-only, smaller download):**
     ```powershell
     powershell -ExecutionPolicy Bypass -File .\setup_new_laptop.ps1 -CpuOnly
     ```

   *(On macOS/Linux, run `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

## Run the Local Website

Double-click `run_website.bat`, or run:

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open **http://127.0.0.1:8001** in a browser, upload an SDR image, and choose **GM-Diffusion (Gain-Map SOTA)** or **Conditional Diffusion**.

## Run from Command Line

```powershell
# GM-Diffusion (Gain-Map SOTA)
.\.venv\Scripts\python.exe run_inference.py --model gm-diffusion --input_sdr "path\to\image.png"

# Conditional Diffusion
.\.venv\Scripts\python.exe run_inference.py --model diffusion --input_sdr "path\to\image.png"
```
