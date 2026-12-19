"""Train a modern conditional diffusion model for paired SDR-to-HDR PQ RGB reconstruction.

Uses x0-parameterized residual diffusion with a color-preserving multi-objective loss
(L1 + chrominance angle + gradient) to eliminate color cast and produce vibrant, realistic HDR.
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
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffusion_hdr_model import (
    DIFFUSION_CHANNELS,
    DIFFUSION_TIMESTEPS,
    ConditionalDiffusionUNet,
    cosine_alpha_cumprod,
    sample_ddim,
)
from sdr_hdr_model import TARGET_ENCODING
from train_gm_diffusion import PairedHDRDataset, split_by_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a modern SDR-conditioned diffusion model for PQ HDR RGB."
    )
    parser.add_argument("--dataset_root", default="./processed_dataset")
    parser.add_argument(
        "--dataset_metadata_path",
        default="./processed_dataset/train_metadata.parquet",
    )
    parser.add_argument(
        "--output_dir",
        default="./checkpoints/hdrtv1k_diffusion/final_model",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument(
        "--samples_per_epoch",
        type=int,
        default=2400,
        help="Number of diverse patches to train on per epoch (0 for all patches).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_scaler(device: torch.device) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def composite_diffusion_loss(
    pred_hdr: torch.Tensor, target_hdr: torch.Tensor
) -> tuple[torch.Tensor, float, float]:
    """Color-preserving multi-objective loss for HDR reconstruction."""
    l1 = F.l1_loss(pred_hdr, target_hdr)

    # 1. Cosine similarity in color space across channels:
    # Penalizes any hue/chroma deviation (strictly eliminates blue/violet casts)
    pred_norm = F.normalize(pred_hdr + 1e-6, dim=1)
    target_norm = F.normalize(target_hdr + 1e-6, dim=1)
    color_loss = (1.0 - (pred_norm * target_norm).sum(dim=1)).mean()

    # 2. Spatial gradient loss for crisp edges and specular highlight definition
    pred_dx = (pred_hdr[:, :, :, 1:] - pred_hdr[:, :, :, :-1]).abs().mean()
    pred_dy = (pred_hdr[:, :, 1:, :] - pred_hdr[:, :, :-1, :]).abs().mean()
    target_dx = (target_hdr[:, :, :, 1:] - target_hdr[:, :, :, :-1]).abs().mean()
    target_dy = (target_hdr[:, :, 1:, :] - target_hdr[:, :, :-1, :]).abs().mean()
    grad_loss = (pred_dx - target_dx).abs() + (pred_dy - target_dy).abs()

    total = l1 + 0.25 * color_loss + 0.1 * grad_loss
    return total, l1.item(), color_loss.item()


def run_epoch(
    model: ConditionalDiffusionUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    alpha_cumprod: torch.Tensor,
    device: torch.device,
    label: str,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_l1 = 0.0
    total_samples = 0
    progress = tqdm(loader, desc=label, leave=False)

    for sdr, target_hdr in progress:
        sdr = sdr.to(device, non_blocking=True)
        target_hdr = target_hdr.to(device, non_blocking=True)

        timesteps = torch.randint(
            0, DIFFUSION_TIMESTEPS, (sdr.shape[0],), device=device
        )
        noise = torch.randn_like(target_hdr)
        alpha = alpha_cumprod[timesteps].view(-1, 1, 1, 1)

        # Forward diffusion to timestep t on [0, 1] PQ HDR targets
        noisy_hdr = (
            alpha.sqrt() * target_hdr
            + (1.0 - alpha).clamp(min=1e-5).sqrt() * noise
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                # Predict clean HDR target x0 directly
                pred_hdr = model(noisy_hdr, sdr, timesteps)
                loss, l1_val, col_val = composite_diffusion_loss(pred_hdr, target_hdr)

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        batch_size = sdr.shape[0]
        total_loss += loss.detach().float().item() * batch_size
        total_l1 += l1_val * batch_size
        total_samples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}", l1=f"{l1_val:.4f}", color=f"{col_val:.4f}")

    return total_loss / max(total_samples, 1)


def evaluate_pq_l1(
    model: ConditionalDiffusionUNet,
    loader: DataLoader,
    alpha_cumprod: torch.Tensor,
    device: torch.device,
    max_samples: int = 64,
    sampling_steps: int = 15,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    generator = torch.Generator(device=device).manual_seed(42)
    with torch.inference_mode():
        for sdr, target_hdr in loader:
            remaining = max_samples - total_samples
            if remaining <= 0:
                break
            sdr = sdr[:remaining].to(device, non_blocking=True)
            target_hdr = target_hdr[:remaining].to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = sample_ddim(
                    model,
                    sdr,
                    alpha_cumprod,
                    sampling_steps=sampling_steps,
                    generator=generator,
                )
                loss = nn.functional.l1_loss(prediction, target_hdr)
            batch_size = sdr.shape[0]
            total_loss += loss.float().item() * batch_size
            total_samples += batch_size
    return total_loss / max(total_samples, 1)


def save_checkpoint(
    path: Path,
    model: ConditionalDiffusionUNet,
    epoch: int,
    validation_l1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_channels": model.channels,
            "model_type": "conditional-diffusion",
            "target_encoding": TARGET_ENCODING,
            "diffusion_timesteps": DIFFUSION_TIMESTEPS,
            "epoch": epoch,
            "validation_l1": validation_l1,
        },
        temporary_path,
    )
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch_size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num_workers cannot be negative.")
    if args.patch_size < 64 or args.patch_size % 16:
        raise ValueError("--patch_size must be at least 64 and divisible by 16.")
    if args.learning_rate <= 0:
        raise ValueError("--learning_rate must be positive.")
    if not 0 < args.validation_fraction < 1:
        raise ValueError("--validation_fraction must be between 0 and 1.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset_root = Path(args.dataset_root)
    metadata_path = Path(args.dataset_metadata_path)
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Training manifest not found: {metadata_path}. "
            "Run prepare_hdrtv1k.py and generate_gainmaps_npz.py first."
        )
    rows = pd.read_parquet(metadata_path)
    required_columns = {"sdr_image", "hdr_target", "patch_id"}
    missing_columns = required_columns - set(rows.columns)
    if missing_columns:
        raise ValueError(f"Training manifest is missing columns: {sorted(missing_columns)}")
    available = [
        (dataset_root / str(row["sdr_image"])).is_file()
        and (dataset_root / str(row["hdr_target"])).is_file()
        for _, row in rows.iterrows()
    ]
    rows = rows.loc[available].reset_index(drop=True)
    if len(rows) < 2:
        raise ValueError("Fewer than two paired SDR/HDR patches are available.")

    training_rows, validation_rows = split_by_frame(
        rows, args.validation_fraction, args.seed
    )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    model = ConditionalDiffusionUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scaler = make_scaler(device)
    alpha_cumprod = cosine_alpha_cumprod(device=device)
    checkpoint_path = Path(args.output_dir) / "model.pt"
    best_validation_l1 = float("inf")

    validation_data = PairedHDRDataset(
        validation_rows, dataset_root, args.patch_size, training=False
    )
    val_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=use_cuda,
    )

    print("Modern Residual Diffusion: SDR to PQ Rec.2020 HDR", flush=True)
    print(f"Device: {device}", flush=True)
    if use_cuda:
        properties = torch.cuda.get_device_properties(device)
        print(
            f"GPU: {properties.name} ({properties.total_memory / 1024**3:.1f} GB)",
            flush=True,
        )
    print(
        f"Paired patches: {len(rows):,} | Train pool: {len(training_rows):,} | "
        f"Validation: {len(validation_rows):,} | Crop: {args.patch_size} | "
        f"Batch: {args.batch_size} | Epochs: {args.epochs}",
        flush=True,
    )
    print(f"Saving best model to: {checkpoint_path.resolve()}", flush=True)

    training_rows_with_stem = training_rows.copy()
    training_rows_with_stem["frame_stem"] = training_rows_with_stem["patch_id"].apply(
        lambda s: str(s).rsplit("_y", 1)[0]
    )

    for epoch in range(1, args.epochs + 1):
        # Sample diverse balanced patches across scene stems
        if 0 < args.samples_per_epoch < len(training_rows):
            n_per_group = max(1, args.samples_per_epoch // training_rows_with_stem["frame_stem"].nunique())
            epoch_rows = (
                training_rows_with_stem.groupby("frame_stem")
                .apply(lambda g: g.sample(min(len(g), n_per_group)))
                .reset_index(drop=True)
            )
            if len(epoch_rows) > args.samples_per_epoch:
                epoch_rows = epoch_rows.sample(args.samples_per_epoch).reset_index(drop=True)
        else:
            epoch_rows = training_rows

        train_data = PairedHDRDataset(
            epoch_rows, dataset_root, args.patch_size, training=True
        )
        train_loader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=min(args.num_workers, 2),
            pin_memory=use_cuda,
        )

        train_loss = run_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            alpha_cumprod,
            device,
            f"Epoch {epoch}/{args.epochs}",
        )
        val_l1 = evaluate_pq_l1(
            model,
            val_loader,
            alpha_cumprod,
            device,
            max_samples=64,
            sampling_steps=15,
        )
        print(
            f"Epoch {epoch}/{args.epochs} — loss: {train_loss:.5f}, "
            f"val DDIM PQ L1: {val_l1:.5f}",
            flush=True,
        )

        if val_l1 < best_validation_l1:
            best_validation_l1 = val_l1
            save_checkpoint(checkpoint_path, model, epoch, val_l1)
            print(
                f"  --> Saved best diffusion model (val PQ L1: {best_validation_l1:.5f})",
                flush=True,
            )

    print(f"\n[DONE] Training complete. Best diffusion model saved to: {checkpoint_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
