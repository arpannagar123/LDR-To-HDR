"""Compact image-to-image network and HDR inference helpers."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from diffusion_hdr_model import (
    DIFFUSION_CHANNELS,
    DIFFUSION_TIMESTEPS,
    ConditionalDiffusionUNet,
    cosine_alpha_cumprod,
    sample_ddim,
)
from gain_map_diffusion_model import (
    SOTA_CHANNELS,
    SOTA_TIMESTEPS,
    SOTA_Q_MAX,
    SOTA_ALPHA,
    GainMapDiffusionUNet,
    sota_alpha_cumprod,
    sample_ddim_gainmap,
)


MODEL_CHANNELS = (32, 64, 128, 192)
TARGET_ENCODING = "hdrtv1k-pq-rec2020-rgb-v1"


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs) + self.skip(inputs)


class SDRToHDRNet(nn.Module):
    """Predicts PQ-encoded HDR Rec.2020 RGB conditioned on an SDR RGB image."""

    def __init__(self, channels: tuple[int, ...] = MODEL_CHANNELS):
        super().__init__()
        self.channels = channels
        self.encoder = nn.ModuleList()
        in_channels = 3
        for out_channels in channels:
            self.encoder.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels

        self.bottleneck = ConvBlock(channels[-1], channels[-1])
        self.decoder = nn.ModuleList()
        for skip_channels in reversed(channels[:-1]):
            self.decoder.append(ConvBlock(in_channels + skip_channels, skip_channels))
            in_channels = skip_channels
        self.output = nn.Conv2d(channels[0], 3, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skips = []
        features = image
        for index, block in enumerate(self.encoder):
            features = block(features)
            skips.append(features)
            if index < len(self.encoder) - 1:
                features = F.avg_pool2d(features, kernel_size=2, ceil_mode=True)

        features = self.bottleneck(features)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            features = F.interpolate(
                features, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            features = block(torch.cat([features, skip], dim=1))
        return torch.sigmoid(self.output(features))


def load_trained_model(checkpoint_path: str | Path, device: torch.device) -> nn.Module:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Trained SDR-to-HDR model not found: {checkpoint_path}. "
            "Train the selected model before running inference."
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("target_encoding") != TARGET_ENCODING:
        raise ValueError(
            "Checkpoint target encoding is incompatible. Retrain the model using "
            "the PQ Rec.2020 HDR-target pipeline."
        )
    model_type = checkpoint.get("model_type")
    if model_type not in (
        None,
        "sdr-to-hdr-l1",
        "pix2pix-conditional",
        "conditional-diffusion",
        "gain-map-diffusion",
    ):
        raise ValueError(f"Unsupported SDR-to-HDR checkpoint model type: {model_type}")
    if model_type == "gain-map-diffusion":
        channels = tuple(checkpoint.get("model_channels", SOTA_CHANNELS))
        q_max = float(checkpoint.get("q_max", SOTA_Q_MAX))
        alpha = float(checkpoint.get("alpha", SOTA_ALPHA))
        model = GainMapDiffusionUNet(channels, q_max=q_max, alpha=alpha)
        model.diffusion_timesteps = int(
            checkpoint.get("diffusion_timesteps", SOTA_TIMESTEPS)
        )
    elif model_type == "conditional-diffusion":
        channels = tuple(checkpoint.get("model_channels", DIFFUSION_CHANNELS))
        model = ConditionalDiffusionUNet(channels)
        model.diffusion_timesteps = int(
            checkpoint.get("diffusion_timesteps", DIFFUSION_TIMESTEPS)
        )
    else:
        model = SDRToHDRNet()
    model.model_type = model_type or "sdr-to-hdr-l1"
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device).eval()
    return model


def predict_hdr_pq_sota(
    model: GainMapDiffusionUNet,
    sdr_rgb: np.ndarray,
    device: torch.device,
    tile_size: int | None = None,
    overlap: int = 64,
    diffusion_steps: int = 6,
) -> np.ndarray:
    """Fast batched tiled DDIM inference for GainMapDiffusionUNet — returns PQ HDR in [0,1]."""
    height, width, _ = sdr_rgb.shape
    if tile_size is None:
        tile_size = 768 if max(height, width) >= 1600 else 512
    if tile_size <= overlap or tile_size % 16:
        raise ValueError("tile_size must be divisible by 16 and larger than overlap.")

    total_steps = int(getattr(model, "diffusion_timesteps", SOTA_TIMESTEPS))
    alpha_cumprod = sota_alpha_cumprod(total_steps, device=device)

    pad_bottom = max(0, tile_size - height)
    pad_right = max(0, tile_size - width)
    padded = np.pad(
        sdr_rgb,
        ((0, pad_bottom), (0, pad_right), (0, 0)),
        mode="reflect" if min(height, width) > 1 else "edge",
    )
    padded_height, padded_width = padded.shape[:2]
    stride = tile_size - overlap
    y_starts = list(range(0, max(1, padded_height - tile_size + 1), stride))
    x_starts = list(range(0, max(1, padded_width - tile_size + 1), stride))
    if y_starts[-1] + tile_size < padded_height:
        y_starts.append(padded_height - tile_size)
    if x_starts[-1] + tile_size < padded_width:
        x_starts.append(padded_width - tile_size)

    coords = [(y, x) for y in y_starts for x in x_starts]

    window_1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    window = np.outer(window_1d, window_1d)[..., np.newaxis]
    weighted_hdr = np.zeros((padded_height, padded_width, 3), dtype=np.float32)
    weights = np.zeros((padded_height, padded_width, 1), dtype=np.float32)

    gen = torch.Generator(device=device).manual_seed(42)
    global_noise = torch.randn(
        (1, 3, padded_height, padded_width),
        device=device, dtype=torch.float32, generator=gen,
    )

    batch_size = (2 if tile_size >= 768 else 4) if device.type == "cuda" else 1

    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            chunk = coords[i : i + batch_size]
            tiles = [padded[y : y + tile_size, x : x + tile_size] for y, x in chunk]
            batch_tensor = (
                torch.from_numpy(np.ascontiguousarray(np.stack(tiles, axis=0)))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                batch_noise = torch.cat(
                    [global_noise[:, :, y : y + tile_size, x : x + tile_size] for y, x in chunk],
                    dim=0,
                )
                hdr_pq_batch = sample_ddim_gainmap(
                    model, batch_tensor, alpha_cumprod, diffusion_steps, noise=batch_noise
                ).float()
            hdr_pq_batch = hdr_pq_batch.permute(0, 2, 3, 1).cpu().numpy()
            for idx, (y, x) in enumerate(chunk):
                weighted_hdr[y : y + tile_size, x : x + tile_size] += hdr_pq_batch[idx] * window
                weights[y : y + tile_size, x : x + tile_size] += window

    return np.clip(weighted_hdr / np.maximum(weights, 1e-8), 0.0, 1.0)[:height, :width]


def predict_hdr_pq(
    model: nn.Module,
    sdr_rgb: np.ndarray,
    device: torch.device,
    tile_size: int | None = None,
    overlap: int = 64,
    diffusion_steps: int = 6,
) -> np.ndarray:
    """Run fast overlap-blended tiled inference and return PQ-encoded HDR RGB."""
    is_diffusion = getattr(model, "model_type", None) == "conditional-diffusion"
    height, width, _ = sdr_rgb.shape
    if tile_size is None:
        tile_size = 768 if max(height, width) >= 1600 else 512
    if tile_size <= overlap or tile_size % 16:
        raise ValueError("tile_size must be divisible by 16 and larger than overlap.")

    alpha_cumprod = None
    if is_diffusion:
        total_steps = int(getattr(model, "diffusion_timesteps", DIFFUSION_TIMESTEPS))
        if not 1 <= diffusion_steps <= total_steps:
            raise ValueError(
                f"diffusion_steps must be between 1 and {total_steps}."
            )
        alpha_cumprod = cosine_alpha_cumprod(total_steps, device=device)

    pad_bottom = max(0, tile_size - height)
    pad_right = max(0, tile_size - width)
    padded = np.pad(
        sdr_rgb,
        ((0, pad_bottom), (0, pad_right), (0, 0)),
        mode="reflect" if min(height, width) > 1 else "edge",
    )
    padded_height, padded_width = padded.shape[:2]
    stride = tile_size - overlap
    y_starts = list(range(0, max(1, padded_height - tile_size + 1), stride))
    x_starts = list(range(0, max(1, padded_width - tile_size + 1), stride))
    if y_starts[-1] + tile_size < padded_height:
        y_starts.append(padded_height - tile_size)
    if x_starts[-1] + tile_size < padded_width:
        x_starts.append(padded_width - tile_size)

    coords = [(y, x) for y in y_starts for x in x_starts]

    window_1d = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    window = np.outer(window_1d, window_1d)[..., np.newaxis]
    weighted_hdr = np.zeros((padded_height, padded_width, 3), dtype=np.float32)
    weights = np.zeros((padded_height, padded_width, 1), dtype=np.float32)

    global_noise = None
    if is_diffusion:
        generator = torch.Generator(device=device).manual_seed(42)
        global_noise = torch.randn(
            (1, 3, padded_height, padded_width),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )

    batch_size = (2 if tile_size >= 768 else 4) if device.type == "cuda" else 1

    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            chunk = coords[i : i + batch_size]
            tiles = [padded[y : y + tile_size, x : x + tile_size] for y, x in chunk]
            batch_tensor = (
                torch.from_numpy(np.ascontiguousarray(np.stack(tiles, axis=0)))
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                if is_diffusion:
                    batch_noise = torch.cat(
                        [global_noise[:, :, y : y + tile_size, x : x + tile_size] for y, x in chunk],
                        dim=0,
                    )
                    hdr_pq_batch = sample_ddim(
                        model,
                        batch_tensor,
                        alpha_cumprod,
                        diffusion_steps,
                        noise=batch_noise,
                    ).float()
                else:
                    hdr_pq_batch = model(batch_tensor).float()
            hdr_pq_batch = hdr_pq_batch.permute(0, 2, 3, 1).cpu().numpy()
            for idx, (y, x) in enumerate(chunk):
                weighted_hdr[y : y + tile_size, x : x + tile_size] += hdr_pq_batch[idx] * window
                weights[y : y + tile_size, x : x + tile_size] += window

    return np.clip(weighted_hdr / np.maximum(weights, 1e-8), 0.0, 1.0)[:height, :width]
