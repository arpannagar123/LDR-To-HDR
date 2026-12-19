"""Train the SOTA Gain-Map Diffusion model for SDR-to-HDR PQ RGB reconstruction.

Based on GM-Diffusion (ICCV 2024) + X2HDR (NeurIPS 2023) + DiffHDR (ECCV 2023).

This is a NEW 4th model. It does NOT modify any existing checkpoints.
Saves to: checkpoints/hdrtv1k_sota/final_model/model.pt
Model type key: "gain-map-diffusion"
"""

import argparse
import os
import random
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import cv2

from gain_map_diffusion_model import (
    SOTA_CHANNELS,
    SOTA_TIMESTEPS,
    SOTA_Q_MAX,
    SOTA_ALPHA,
    GainMapDiffusionUNet,
    compute_gain_map,
    sota_alpha_cumprod,
    sample_ddim_gainmap,
)
from sdr_hdr_model import TARGET_ENCODING
from train_gm_diffusion import split_by_frame


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class GainMapDataset(Dataset):
    """Returns (sdr_patch, gain_map_target) pairs for training the SOTA model.

    The gain map G = clamp((hdr + alpha) / (sdr + alpha) - 1, 0, q_max) / q_max
    is the actual training target, computed on-the-fly from the PQ HDR patch.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        dataset_root: Path,
        patch_size: int = 256,
        training: bool = True,
        q_max: float = SOTA_Q_MAX,
        alpha: float = SOTA_ALPHA,
    ) -> None:
        self.rows = rows.reset_index(drop=True)
        self.root = Path(dataset_root)
        self.patch_size = patch_size
        self.training = training
        self.q_max = q_max
        self.alpha = alpha

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[idx]
        sdr_path = self.root / str(row["sdr_image"])
        hdr_path = self.root / str(row["hdr_target"])

        # Load SDR (8-bit PNG)
        bgr = cv2.imread(str(sdr_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Cannot read SDR patch: {sdr_path}")
        sdr_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load HDR PQ (NPZ)
        hdr_np = np.load(str(hdr_path))["hdr_pq"].astype(np.float32)

        # Crop a random patch_size × patch_size sub-patch during training
        h, w = sdr_np.shape[:2]
        ps = self.patch_size
        if h > ps and w > ps:
            if self.training:
                y = random.randint(0, h - ps)
                x = random.randint(0, w - ps)
            else:
                y = (h - ps) // 2
                x = (w - ps) // 2
            sdr_np = sdr_np[y : y + ps, x : x + ps]
            hdr_np = hdr_np[y : y + ps, x : x + ps]
        elif h < ps or w < ps:
            # Pad if smaller than patch size
            pad_h = max(0, ps - h)
            pad_w = max(0, ps - w)
            sdr_np = np.pad(sdr_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            hdr_np = np.pad(hdr_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            sdr_np = sdr_np[:ps, :ps]
            hdr_np = hdr_np[:ps, :ps]

        # Augmentation during training
        if self.training:
            if random.random() < 0.5:
                sdr_np = sdr_np[:, ::-1].copy()
                hdr_np = hdr_np[:, ::-1].copy()
            if random.random() < 0.3:
                sdr_np = sdr_np[::-1].copy()
                hdr_np = hdr_np[::-1].copy()

        sdr_t = torch.from_numpy(sdr_np.transpose(2, 0, 1)).contiguous()
        hdr_t = torch.from_numpy(np.clip(hdr_np.transpose(2, 0, 1), 0, 1)).contiguous()

        # Compute gain map target
        gain_t = compute_gain_map(sdr_t, hdr_t, self.alpha, self.q_max)

        return sdr_t, gain_t, hdr_t


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def sota_loss(
    pred_hdr: torch.Tensor,
    target_hdr: torch.Tensor,
    pred_gain: torch.Tensor | None = None,
    target_gain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Multi-scale color-preserving loss.

    Components:
      - L1 on HDR PQ prediction (1.0)
      - Cosine chroma similarity on HDR PQ (0.3)  → eliminates color cast
      - Spatial gradient L1 for edge sharpness (0.1)
      - Gain map L1 (0.2, only when targets provided) → regularizes gain estimation
    """
    # 1. Pixel L1
    l1 = F.l1_loss(pred_hdr, target_hdr)

    # 2. Cosine chroma similarity
    pred_norm = F.normalize(pred_hdr + 1e-6, dim=1)
    target_norm = F.normalize(target_hdr + 1e-6, dim=1)
    chroma_loss = (1.0 - (pred_norm * target_norm).sum(dim=1)).mean()

    # 3. Spatial gradient loss
    pred_dx = (pred_hdr[:, :, :, 1:] - pred_hdr[:, :, :, :-1]).abs().mean()
    pred_dy = (pred_hdr[:, :, 1:, :] - pred_hdr[:, :, :-1, :]).abs().mean()
    tgt_dx = (target_hdr[:, :, :, 1:] - target_hdr[:, :, :, :-1]).abs().mean()
    tgt_dy = (target_hdr[:, :, 1:, :] - target_hdr[:, :, :-1, :]).abs().mean()
    grad_loss = ((pred_dx - tgt_dx).abs() + (pred_dy - tgt_dy).abs())

    # 4. Gain map regularization
    gain_loss = torch.tensor(0.0, device=pred_hdr.device)
    if pred_gain is not None and target_gain is not None:
        gain_loss = F.l1_loss(pred_gain, target_gain)

    total = l1 + 0.3 * chroma_loss + 0.1 * grad_loss + 0.2 * gain_loss
    return total, l1.item(), chroma_loss.item()


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def run_train_epoch(
    model: GainMapDiffusionUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    alpha_cumprod: torch.Tensor,
    device: torch.device,
    label: str,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc=label, leave=False)

    for sdr, gain_target, hdr_target in progress:
        sdr = sdr.to(device, non_blocking=True)
        gain_target = gain_target.to(device, non_blocking=True)
        hdr_target = hdr_target.to(device, non_blocking=True)

        # Sample random diffusion timestep
        timesteps = torch.randint(0, SOTA_TIMESTEPS, (sdr.shape[0],), device=device)
        noise = torch.randn_like(gain_target)
        alpha = alpha_cumprod[timesteps].view(-1, 1, 1, 1)

        # Forward diffusion on the gain map
        noisy_gain = alpha.sqrt() * gain_target + (1.0 - alpha).clamp(1e-5).sqrt() * noise

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            # Model predicts clean HDR (internally via gain map)
            pred_hdr = model(noisy_gain, sdr, timesteps)
            # Recompute predicted gain from pred_hdr for the gain regularizer
            pred_gain_approx = compute_gain_map(sdr, pred_hdr, model.alpha, model.q_max)
            loss, l1_val, chroma_val = sota_loss(pred_hdr, hdr_target, pred_gain_approx, gain_target)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = sdr.shape[0]
        total_loss += loss.detach().float().item() * bs
        total_samples += bs
        progress.set_postfix(loss=f"{loss.item():.4f}", l1=f"{l1_val:.4f}", chroma=f"{chroma_val:.4f}")

    return total_loss / max(total_samples, 1)


def evaluate_sota(
    model: GainMapDiffusionUNet,
    loader: DataLoader,
    alpha_cumprod: torch.Tensor,
    device: torch.device,
    max_samples: int = 64,
    sampling_steps: int = 20,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    gen = torch.Generator(device=device).manual_seed(42)
    with torch.inference_mode():
        for sdr, gain_target, hdr_target in loader:
            remaining = max_samples - total_samples
            if remaining <= 0:
                break
            sdr = sdr[:remaining].to(device, non_blocking=True)
            hdr_target = hdr_target[:remaining].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pred = sample_ddim_gainmap(model, sdr, alpha_cumprod, sampling_steps, generator=gen)
                loss = F.l1_loss(pred, hdr_target)
            bs = sdr.shape[0]
            total_loss += loss.float().item() * bs
            total_samples += bs
    return total_loss / max(total_samples, 1)


def save_sota_checkpoint(
    path: Path,
    model: GainMapDiffusionUNet,
    epoch: int,
    val_l1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_channels": model.channels,
            "model_type": "gain-map-diffusion",
            "target_encoding": TARGET_ENCODING,
            "diffusion_timesteps": SOTA_TIMESTEPS,
            "q_max": model.q_max,
            "alpha": model.alpha,
            "epoch": epoch,
            "validation_l1": val_l1,
        },
        tmp,
    )
    tmp.replace(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SOTA Gain-Map Diffusion for SDR-to-HDR.")
    p.add_argument("--dataset_root", default="./processed_dataset")
    p.add_argument("--dataset_metadata_path", default="./processed_dataset/train_metadata.parquet")
    p.add_argument("--output_dir", default="./checkpoints/hdrtv1k_sota/final_model")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--validation_fraction", type=float, default=0.1)
    p.add_argument("--samples_per_epoch", type=int, default=2400)
    p.add_argument("--sampling_steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch_size must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset_root = Path(args.dataset_root)
    metadata_path = Path(args.dataset_metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training manifest not found: {metadata_path}.")

    rows = pd.read_parquet(metadata_path)
    required = {"sdr_image", "hdr_target", "patch_id"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Training manifest is missing columns: {sorted(missing)}")

    # Filter to files that actually exist
    available = [
        (dataset_root / str(r["sdr_image"])).is_file()
        and (dataset_root / str(r["hdr_target"])).is_file()
        for _, r in rows.iterrows()
    ]
    rows = rows.loc[available].reset_index(drop=True)
    if len(rows) < 2:
        raise ValueError("Fewer than two paired SDR/HDR patches available.")

    train_rows, val_rows = split_by_frame(rows, args.validation_fraction, args.seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    model = GainMapDiffusionUNet(SOTA_CHANNELS, q_max=SOTA_Q_MAX, alpha=SOTA_ALPHA).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    # Cosine annealing: decay LR to 1% over all epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    alpha_cumprod = sota_alpha_cumprod(device=device)

    checkpoint_path = Path(args.output_dir) / "model.pt"
    best_val = float("inf")

    val_data = GainMapDataset(val_rows, dataset_root, args.patch_size, training=False)
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=min(args.num_workers, 2), pin_memory=use_cuda,
    )

    print("=" * 60)
    print("SOTA Gain-Map Diffusion: SDR → PQ Rec.2020 HDR")
    print(f"Architecture: GM-Diffusion (ICCV) + X2HDR (NeurIPS) + DiffHDR (ECCV)")
    print(f"Device: {device}", flush=True)
    if use_cuda:
        props = torch.cuda.get_device_properties(device)
        print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB)", flush=True)
    print(f"Model parameters: {n_params:,}")
    print(f"Channels: {SOTA_CHANNELS} | Q_max: {SOTA_Q_MAX} | Alpha: {SOTA_ALPHA:.4f}")
    print(f"Patches: {len(rows):,} | Train: {len(train_rows):,} | Val: {len(val_rows):,}")
    print(f"Batch: {args.batch_size} | Epochs: {args.epochs} | LR: {args.learning_rate}")
    print(f"Saving to: {checkpoint_path.resolve()}")
    print("=" * 60)

    # Per-frame balanced sampling helper
    train_rows_stem = train_rows.copy()
    train_rows_stem["frame_stem"] = train_rows_stem["patch_id"].apply(
        lambda s: str(s).rsplit("_y", 1)[0]
    )

    for epoch in range(1, args.epochs + 1):
        # Balanced per-scene sampling
        if 0 < args.samples_per_epoch < len(train_rows):
            n_per = max(1, args.samples_per_epoch // train_rows_stem["frame_stem"].nunique())
            epoch_rows = (
                train_rows_stem.groupby("frame_stem")
                .apply(lambda g: g.sample(min(len(g), n_per)))
                .reset_index(drop=True)
            )
            if len(epoch_rows) > args.samples_per_epoch:
                epoch_rows = epoch_rows.sample(args.samples_per_epoch).reset_index(drop=True)
        else:
            epoch_rows = train_rows

        train_data = GainMapDataset(epoch_rows, dataset_root, args.patch_size, training=True)
        train_loader = DataLoader(
            train_data, batch_size=args.batch_size, shuffle=True,
            num_workers=min(args.num_workers, 2), pin_memory=use_cuda,
        )

        train_loss = run_train_epoch(
            model, train_loader, optimizer, scaler, alpha_cumprod, device,
            f"Epoch {epoch}/{args.epochs}",
        )
        val_l1 = evaluate_sota(
            model, val_loader, alpha_cumprod, device,
            max_samples=64, sampling_steps=args.sampling_steps,
        )
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{args.epochs} | loss: {train_loss:.5f} | "
            f"val L1: {val_l1:.5f} | lr: {lr_now:.2e}",
            flush=True,
        )

        if val_l1 < best_val:
            best_val = val_l1
            save_sota_checkpoint(checkpoint_path, model, epoch, val_l1)
            print(f"  --> New best SOTA model saved (val L1: {best_val:.5f})", flush=True)

    print(f"\n[DONE] Best SOTA model saved to: {checkpoint_path.resolve()}", flush=True)
    print(f"[DONE] Best validation L1: {best_val:.5f}", flush=True)


if __name__ == "__main__":
    main()

