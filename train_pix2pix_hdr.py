"""Train a paired Pix2Pix-style conditional GAN for SDR-to-HDR conversion."""

import argparse
import os
import random
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from sdr_hdr_model import MODEL_CHANNELS, SDRToHDRNet, TARGET_ENCODING
from train_gm_diffusion import PairedHDRDataset, split_by_frame


class PatchDiscriminator(nn.Module):
    """Classify local SDR/HDR patches as real or generated."""

    def __init__(self, base_channels: int = 64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(6, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, 4, stride=1, padding=1),
            nn.InstanceNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 8, 1, 4, stride=1, padding=1),
        )

    def forward(self, sdr: torch.Tensor, hdr: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat((sdr, hdr), dim=1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Pix2Pix conditional GAN on paired HDRTV1K SDR/HDR patches."
    )
    parser.add_argument("--dataset_root", default="./processed_dataset")
    parser.add_argument(
        "--dataset_metadata_path",
        default="./processed_dataset/train_metadata.parquet",
    )
    parser.add_argument(
        "--output_dir",
        default="./checkpoints/hdrtv1k_pix2pix/final_model",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lambda_l1", type=float, default=100.0)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_scaler(device: torch.device) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def run_training_epoch(
    generator: SDRToHDRNet,
    discriminator: PatchDiscriminator,
    loader: DataLoader,
    generator_optimizer: torch.optim.Optimizer,
    discriminator_optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    lambda_l1: float,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    generator.train()
    discriminator.train()
    total_generator_loss = 0.0
    total_l1_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs}", leave=False)

    for sdr, target_hdr in progress:
        sdr = sdr.to(device, non_blocking=True)
        target_hdr = target_hdr.to(device, non_blocking=True)
        batch_size = sdr.shape[0]

        discriminator_optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            with torch.no_grad():
                generated_hdr = generator(sdr)
            real_logits = discriminator(sdr, target_hdr)
            fake_logits = discriminator(sdr, generated_hdr)
            discriminator_loss = 0.5 * (
                nn.functional.binary_cross_entropy_with_logits(
                    real_logits, torch.ones_like(real_logits)
                )
                + nn.functional.binary_cross_entropy_with_logits(
                    fake_logits, torch.zeros_like(fake_logits)
                )
            )
        scaler.scale(discriminator_loss).backward()
        scaler.unscale_(discriminator_optimizer)
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=1.0)
        scaler.step(discriminator_optimizer)

        generator_optimizer.zero_grad(set_to_none=True)
        discriminator_optimizer.zero_grad(set_to_none=True)
        discriminator.requires_grad_(False)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            generated_hdr = generator(sdr)
            generated_logits = discriminator(sdr, generated_hdr)
            l1_loss = nn.functional.l1_loss(generated_hdr, target_hdr)
            adversarial_loss = nn.functional.binary_cross_entropy_with_logits(
                generated_logits, torch.ones_like(generated_logits)
            )
            generator_loss = adversarial_loss + lambda_l1 * l1_loss
        scaler.scale(generator_loss).backward()
        scaler.unscale_(generator_optimizer)
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=1.0)
        scaler.step(generator_optimizer)
        discriminator.requires_grad_(True)
        scaler.update()

        total_generator_loss += generator_loss.detach().float().item() * batch_size
        total_l1_loss += l1_loss.detach().float().item() * batch_size
        total_samples += batch_size
        progress.set_postfix(
            g=f"{generator_loss.item():.3f}",
            d=f"{discriminator_loss.item():.3f}",
            l1=f"{l1_loss.item():.4f}",
        )

    return (
        total_generator_loss / max(total_samples, 1),
        total_l1_loss / max(total_samples, 1),
    )


def evaluate_generator(
    generator: SDRToHDRNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    generator.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.inference_mode():
        for sdr, target_hdr in tqdm(loader, desc="Validation", leave=False):
            sdr = sdr.to(device, non_blocking=True)
            target_hdr = target_hdr.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                prediction = generator(sdr)
                loss = nn.functional.l1_loss(prediction, target_hdr)
            batch_size = sdr.shape[0]
            total_loss += loss.float().item() * batch_size
            total_samples += batch_size
    return total_loss / max(total_samples, 1)


def save_checkpoint(
    path: Path,
    generator: SDRToHDRNet,
    epoch: int,
    validation_l1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": generator.state_dict(),
            "model_channels": MODEL_CHANNELS,
            "model_type": "pix2pix-conditional",
            "target_encoding": TARGET_ENCODING,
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
    if args.learning_rate <= 0 or args.lambda_l1 <= 0:
        raise ValueError("--learning_rate and --lambda_l1 must be positive.")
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
        raise ValueError(
            "Fewer than two paired SDR/HDR patches are available. "
            "Run generate_gainmaps_npz.py to create the PQ-encoded HDR targets."
        )

    training_rows, validation_rows = split_by_frame(
        rows, args.validation_fraction, args.seed
    )
    training_data = PairedHDRDataset(
        training_rows, dataset_root, args.patch_size, training=True
    )
    validation_data = PairedHDRDataset(
        validation_rows, dataset_root, args.patch_size, training=False
    )
    use_cuda = torch.cuda.is_available()
    training_loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=args.num_workers > 0,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device("cuda" if use_cuda else "cpu")
    generator = SDRToHDRNet().to(device)
    discriminator = PatchDiscriminator().to(device)
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    scaler = make_scaler(device)
    checkpoint_path = Path(args.output_dir) / "model.pt"
    best_validation_l1 = float("inf")

    print("Pix2Pix conditional GAN: SDR to PQ Rec.2020 HDR", flush=True)
    print(f"Device: {device}", flush=True)
    if use_cuda:
        properties = torch.cuda.get_device_properties(device)
        print(
            f"GPU: {properties.name} ({properties.total_memory / 1024**3:.1f} GB)",
            flush=True,
        )
    print(
        f"Paired patches: {len(rows):,} | Train: {len(training_rows):,} | "
        f"Validation: {len(validation_rows):,} | Crop: {args.patch_size} | "
        f"Batch: {args.batch_size}",
        flush=True,
    )
    print(f"Saving best generator to: {checkpoint_path.resolve()}", flush=True)

    for epoch in range(1, args.epochs + 1):
        generator_loss, train_l1 = run_training_epoch(
            generator,
            discriminator,
            training_loader,
            generator_optimizer,
            discriminator_optimizer,
            scaler,
            device,
            args.lambda_l1,
            epoch,
            args.epochs,
        )
        validation_l1 = evaluate_generator(generator, validation_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} — generator loss: {generator_loss:.6f}, "
            f"train PQ L1: {train_l1:.6f}, validation PQ L1: {validation_l1:.6f}",
            flush=True,
        )
        if validation_l1 < best_validation_l1:
            best_validation_l1 = validation_l1
            save_checkpoint(checkpoint_path, generator, epoch, validation_l1)
            print(
                f"Saved best GAN generator (validation L1: "
                f"{best_validation_l1:.6f}).",
                flush=True,
            )

    print(f"Training complete. Best GAN generator: {checkpoint_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
