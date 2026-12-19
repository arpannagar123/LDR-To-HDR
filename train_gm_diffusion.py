"""Train the paired SDR-to-HDR PQ-code prediction network."""

import argparse
import os
import random
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sdr_hdr_model import MODEL_CHANNELS, SDRToHDRNet, TARGET_ENCODING


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an AI model to predict PQ HDR values from paired SDR images."
    )
    parser.add_argument("--dataset_root", default="./processed_dataset")
    parser.add_argument(
        "--dataset_metadata_path",
        default="./processed_dataset/train_metadata.parquet",
    )
    parser.add_argument(
        "--output_dir",
        default="./checkpoints/hdrtv1k_pq_rgb/final_model",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--validation_fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def frame_id(patch_id: str) -> str:
    return patch_id.rsplit("_y", 1)[0]


def split_by_frame(
    rows: pd.DataFrame, validation_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = sorted({frame_id(value) for value in rows["patch_id"].astype(str)})
    if len(groups) < 2:
        raise ValueError("At least two paired source frames with HDR targets are required.")
    random.Random(seed).shuffle(groups)
    validation_count = min(
        len(groups) - 1,
        max(1, round(len(groups) * validation_fraction)),
    )
    validation_frames = set(groups[:validation_count])
    ids = rows["patch_id"].astype(str).map(frame_id)
    training = rows.loc[~ids.isin(validation_frames)].reset_index(drop=True)
    validation = rows.loc[ids.isin(validation_frames)].reset_index(drop=True)
    return training, validation


class PairedHDRDataset(Dataset):
    def __init__(
        self,
        rows: pd.DataFrame,
        dataset_root: Path,
        patch_size: int,
        training: bool,
    ):
        self.rows = rows.reset_index(drop=True)
        self.dataset_root = dataset_root
        self.patch_size = patch_size
        self.training = training

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[index]
        sdr_path = self.dataset_root / str(row["sdr_image"])
        target_path = self.dataset_root / str(row["hdr_target"])

        sdr_bgr = cv2.imread(str(sdr_path), cv2.IMREAD_COLOR)
        if sdr_bgr is None:
            raise FileNotFoundError(f"Could not read paired SDR patch: {sdr_path}")
        sdr = cv2.cvtColor(sdr_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        if not target_path.is_file():
            raise FileNotFoundError(f"Paired HDR target not found: {target_path}")
        with np.load(target_path) as archive:
            if "hdr_pq" not in archive:
                raise ValueError(
                    f"HDR target archive has no 'hdr_pq' array: {target_path}. "
                    "Run generate_gainmaps_npz.py to rebuild PQ targets."
                )
            target_hdr = archive["hdr_pq"].astype(np.float32)
        if target_hdr.shape != sdr.shape:
            raise ValueError(
                f"SDR and HDR target shapes do not match for {row['patch_id']}: "
                f"{sdr.shape} != {target_hdr.shape}"
            )

        if not np.isfinite(target_hdr).all():
            raise ValueError(f"HDR PQ target contains non-finite values: {target_path}")
        target_hdr = np.clip(target_hdr, 0.0, 1.0)

        size = self.patch_size
        height, width = sdr.shape[:2]
        if height < size or width < size:
            raise ValueError(f"Training patch is smaller than {size}x{size}: {sdr_path}")
        if self.training:
            top = random.randint(0, height - size)
            left = random.randint(0, width - size)
        else:
            top = (height - size) // 2
            left = (width - size) // 2
        sdr = sdr[top : top + size, left : left + size]
        target_hdr = target_hdr[top : top + size, left : left + size]

        if self.training and random.random() < 0.5:
            sdr = np.flip(sdr, axis=1).copy()
            target_hdr = np.flip(target_hdr, axis=1).copy()
        if self.training and random.random() < 0.5:
            sdr = np.flip(sdr, axis=0).copy()
            target_hdr = np.flip(target_hdr, axis=0).copy()

        image_tensor = torch.from_numpy(sdr).permute(2, 0, 1)
        hdr_tensor = torch.from_numpy(target_hdr).permute(2, 0, 1)
        return image_tensor, hdr_tensor


def run_epoch(
    model: SDRToHDRNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler,
    label: str,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_samples = 0
    progress = tqdm(loader, desc=label, leave=False)

    for images, target_hdr in progress:
        images = images.to(device, non_blocking=True)
        target_hdr = target_hdr.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                predicted_hdr = model(images)
                loss = F.l1_loss(predicted_hdr, target_hdr)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.shape[0]
        total_loss += loss.detach().float().item() * batch_size
        total_samples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(total_samples, 1)


def save_checkpoint(
    path: Path,
    model: SDRToHDRNet,
    epoch: int,
    validation_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_channels": MODEL_CHANNELS,
            "model_type": "sdr-to-hdr-l1",
            "target_encoding": TARGET_ENCODING,
            "epoch": epoch,
            "validation_loss": validation_loss,
        },
        temporary_path,
    )
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch_size must be positive.")
    if args.patch_size < 64 or args.patch_size % 16:
        raise ValueError("--patch_size must be at least 64 and divisible by 16.")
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
        raise FileNotFoundError(f"Training manifest not found: {metadata_path}")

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
    training_loader = DataLoader(
        training_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SDRToHDRNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint_path = Path(args.output_dir) / "model.pt"
    best_loss = float("inf")

    print("Paired SDR-to-HDR PQ Rec.2020 supervised training", flush=True)
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        print(f"GPU: {properties.name} ({properties.total_memory / 1024**3:.1f} GB)", flush=True)
    print(
        f"Paired patches: {len(rows):,} | Train: {len(training_rows):,} | "
        f"Validation: {len(validation_rows):,}",
        flush=True,
    )
    print(
        f"Source frames: {training_rows.patch_id.map(lambda value: frame_id(str(value))).nunique()} "
        f"train / {validation_rows.patch_id.map(lambda value: frame_id(str(value))).nunique()} "
        f"validation | crop: {args.patch_size} | batch: {args.batch_size}",
        flush=True,
    )
    print(f"Saving best model to: {checkpoint_path.resolve()}", flush=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model, training_loader, device, optimizer, scaler, f"Epoch {epoch}/{args.epochs}"
        )
        validation_loss = run_epoch(
            model, validation_loader, device, None, scaler, "Validation"
        )
        print(
            f"Epoch {epoch}/{args.epochs} — train PQ L1: {train_loss:.6f}, "
            f"validation PQ L1: {validation_loss:.6f}",
            flush=True,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            save_checkpoint(checkpoint_path, model, epoch, validation_loss)
            print(f"Saved best checkpoint (validation L1: {best_loss:.6f}).", flush=True)

    print(f"Training complete. Best model: {checkpoint_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
