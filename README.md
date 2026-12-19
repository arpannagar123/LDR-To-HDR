# SDR-to-HDR AI Training and Local Website

This project trains three image-to-image models on paired SDR/HDR examples from HDRTV1K: a supervised L1 baseline, a Pix2Pix-style conditional GAN, and an SDR-conditioned diffusion model. All predict the paired HDR image in its PQ-encoded Rec.2020 representation; inference decodes PQ to linear light before saving a Radiance HDR file. Training and conversion run locally on Windows.

## What the AI learns

`SDRToHDRNet` is a compact U-Net generator. The supervised baseline uses L1 loss; the Pix2Pix variant also trains a conditional PatchGAN discriminator and an L1 reconstruction loss. The conditional diffusion model learns to denoise a noisy HDR target while conditioning each denoising step on the SDR input, and uses DDIM sampling for inference. HDRTV1K uses HDR10, Rec.2020, and PQ ([dataset notes](https://github.com/chxy95/HDRTVNet)); the HDR PNG code values are not linear RGB and must not be divided by the SDR pixels or shown as ordinary SDR. Training uses random crops, flips, and validation frames held out by source image. Each model has its own checkpoint and records its target encoding.

The output is decoded from PQ to absolute luminance, converted from Rec.2020 to linear sRGB, and stored in Radiance RGBE format relative to a 100-nit reference white. The website preview is tone-mapped for SDR displays; use an HDR-capable viewer to inspect the downloaded HDR file.

## Project files

```text
HDRTV1K_Dataset/
  train_sdr/ and train_hdr/       Raw paired training images
  test_set/                       Held-out sample images
processed_dataset/
  sdr_patches/                    Preprocessed SDR image patches
  hdr_pq_patches/                 Paired PQ HDR target NPZ files
  train_metadata.parquet          Patch-to-pair manifest
checkpoints/
  hdrtv1k_pq_rgb/final_model/model.pt
  hdrtv1k_pix2pix/final_model/model.pt
app.py                            Local website server
website/                          Browser interface
prepare_hdrtv1k.py                Paired dataset preprocessing
generate_gainmaps_npz.py          Legacy-named PQ HDR target generator
train_gm_diffusion.py             Supervised SDR-to-HDR training
train_pix2pix_hdr.py              Pix2Pix conditional GAN training
train_diffusion_hdr.py            SDR-conditioned DDPM training
diffusion_hdr_model.py            Time-conditioned U-Net and DDIM sampling
sdr_hdr_model.py                  Shared model and tiled inference code
train_6gb.bat                     Windows training launcher
run_inference.py                  Trained-model command-line inference
run_approximate_inference.py      Optional non-AI comparison tool
```

## Clone the project

Install Git and Git LFS, then run these commands in PowerShell:

```powershell
git lfs install
git clone https://github.com/arpannagar123/LDR-To-HDR.git
cd LDR-To-HDR
git lfs pull
```

Git LFS downloads the trained model weights. Check that the `.pt` files are megabytes in size rather than small pointer files:

```powershell
Get-ChildItem -Recurse -Filter *.pt | Select-Object FullName, Length
```

The processed training dataset and generated inference results are excluded from the repository. Download HDRTV1K separately if you plan to retrain.

## 1. Environment

Use the project's Python environment:

```powershell
.\.venv\Scripts\python.exe -c "import torch, cv2, pandas, numpy; print('CUDA:', torch.cuda.is_available())"
```

The training environment needs PyTorch, OpenCV, NumPy, pandas, and tqdm. The website uses Python's built-in HTTP server and does not need a web framework.

## 2. Prepare paired data

Download [HDRTV1K](https://huggingface.co/datasets/chxy95/HDRTV1K) and place the paired training images in `HDRTV1K_Dataset/train_sdr` and `HDRTV1K_Dataset/train_hdr`. To rebuild the processed patches and metadata:

```powershell
.\.venv\Scripts\python.exe prepare_hdrtv1k.py --dataset_dir ".\HDRTV1K_Dataset" --output_dir ".\processed_dataset"
```

Generate the paired PQ targets before training. Despite its legacy filename, this script creates PQ HDR targets, not gain maps. It migrates an older manifest's `gain_map` column to `hdr_target`; old ratio archives remain unused. It can take several minutes because it reads the paired HDR frames:

```powershell
.\.venv\Scripts\python.exe generate_gainmaps_npz.py
```

## 3. Train the AI

Double-click `train_6gb.bat`, or run:

```powershell
.\.venv\Scripts\python.exe train_gm_diffusion.py --epochs 10 --batch_size 8 --patch_size 256
```

The script reports train and held-out validation L1 losses in PQ-code space after each epoch. It saves the checkpoint with the best validation loss to:

```text
checkpoints\hdrtv1k_pq_rgb\final_model\model.pt
```

Training time depends on GPU and storage speed. The website does not switch back to approximate math if this model has not been trained.

Train the additional GAN into its own checkpoint, leaving the supervised model untouched. On a 6 GB GPU the default batch size is 8:

```powershell
.\.venv\Scripts\python.exe train_pix2pix_hdr.py --epochs 50 --batch_size 8 --num_workers 4 --patch_size 256
```

The best GAN generator is saved to `checkpoints\hdrtv1k_pix2pix\final_model\model.pt`, selected by held-out PQ L1 validation loss. The website offers both models when their checkpoints are available.

Train the separate conditional diffusion model with:

```powershell
.\.venv\Scripts\python.exe train_diffusion_hdr.py --epochs 50 --batch_size 8 --num_workers 4 --patch_size 256
```

It trains a noise-prediction objective over 1,000 cosine-schedule diffusion timesteps and saves the checkpoint with the lowest held-out PQ HDR L1 error (evaluated on a fixed 64-image subset using 10 DDIM steps) to `checkpoints\hdrtv1k_diffusion\final_model\model.pt`. Batch size 8 was smoke-tested on a 6 GB GPU; reduce it if your device runs out of memory. Diffusion training and inference are substantially more compute-intensive than direct prediction; inference uses 20 DDIM steps by default. A diffusion model is not guaranteed to outperform the other models without suitable training and evaluation. The website enables this choice after the diffusion checkpoint exists.

## 4. Convert images in the website

Start the local server:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:8001`, choose or drop a PNG/JPEG/WebP/BMP image, select a trained model, and download the model-generated Radiance `.hdr` file. There is no upload file-size cap; images above 20 megapixels are rejected to limit processing memory. The comparison preview is intentionally tone-mapped for an SDR browser; it is not a screenshot of HDR display output. The website shows whether each checkpoint is loaded. Port 8001 avoids conflicts with older local app instances; set `$env:PORT=8000` before launch if you prefer another available port. Restart it after training if it was already running.

## 5. Convert from the command line

```powershell
.\.venv\Scripts\python.exe run_inference.py --input_sdr "HDRTV1K_Dataset\test_set\test_sdr\001.png"
```

Replace the sample path with a real image path on your computer. Outputs are written to `inference_results`. The `.hdr` output contains scene-linear radiance in RGBE encoding; the PNG preview is tone-mapped for standard displays. AI conversion is an estimate based on HDRTV1K training examples and cannot recover details that were lost when the input was clipped.

Select the GAN or diffusion model for command-line inference with `--model pix2pix` or `--model diffusion`; the default `--model supervised` keeps using the original baseline:

```powershell
.\.venv\Scripts\python.exe run_inference.py --model pix2pix --input_sdr "HDRTV1K_Dataset\test_set\test_sdr\001.png"
```

The diffusion model defaults to 20 DDIM steps and 256-pixel tiles to limit inference memory; adjust the quality/speed tradeoff with `--diffusion_steps`:

```powershell
.\.venv\Scripts\python.exe run_inference.py --model diffusion --diffusion_steps 20 --input_sdr "HDRTV1K_Dataset\test_set\test_sdr\001.png"
```

`run_approximate_inference.py` remains available for a non-AI highlight-expansion comparison, but neither the website nor `run_inference.py` uses it.
