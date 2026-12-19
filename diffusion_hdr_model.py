"""Conditional diffusion model for paired SDR-to-HDR reconstruction.

Implements a modern residual x0-parameterized conditional diffusion architecture
with color-space preservation and deterministic DDIM sampling.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


DIFFUSION_CHANNELS = (32, 64, 128, 192)
DIFFUSION_TIMESTEPS = 1000


class SpatialSelfAttention(nn.Module):
    """Multi-Head Self-Attention at bottleneck for long-range spatial context."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        normed = self.norm(x).view(b, c, h * w).permute(0, 2, 1)
        out, _ = self.attn(normed, normed, normed)
        out = out.permute(0, 2, 1).view(b, c, h, w)
        return x + out


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention for global context."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class TimeResidualBlock(nn.Module):
    """Residual block with group normalization and timestep injection."""

    def __init__(self, in_channels: int, out_channels: int, time_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_channels, out_channels)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, inputs: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        features = self.conv1(F.silu(self.norm1(inputs)))
        features = features + self.time_projection(time_embedding)[:, :, None, None]
        features = self.conv2(F.silu(self.norm2(features)))
        return features + self.skip(inputs)


class ConditionalDiffusionUNet(nn.Module):
    """Predicts clean PQ HDR target conditioned on SDR image and timestep.

    Uses an explicit SDR identity prior / residual connection so that the
    network refines dynamic range and gamut rather than generating unguided noise.
    """

    def __init__(self, channels: tuple[int, ...] = DIFFUSION_CHANNELS):
        super().__init__()
        if len(channels) < 2 or any(channel < 8 for channel in channels):
            raise ValueError("Diffusion U-Net needs at least two levels of 8+ channels.")
        self.channels = channels
        time_channels = channels[-1] * 4
        self.time_channels = time_channels
        self.time_mlp = nn.Sequential(
            nn.Linear(time_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        # Input takes 6 channels: noisy HDR state (3) + SDR condition (3)
        self.input = nn.Conv2d(6, channels[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for index, out_channels in enumerate(channels):
            in_channels = channels[index]
            self.down_blocks.append(
                TimeResidualBlock(in_channels, out_channels, time_channels)
            )
            if index < len(channels) - 1:
                self.downsamples.append(
                    nn.Conv2d(out_channels, channels[index + 1], 3, stride=2, padding=1)
                )

        # Bottleneck with global spatial and channel attention
        self.middle1 = TimeResidualBlock(channels[-1], channels[-1], time_channels)
        self.middle_spatial_attn = SpatialSelfAttention(channels[-1], num_heads=4)
        self.middle_attn = ChannelAttention(channels[-1])
        self.middle2 = TimeResidualBlock(channels[-1], channels[-1], time_channels)

        self.up_blocks = nn.ModuleList()
        for in_channels, skip_channels in zip(
            reversed(channels[1:]), reversed(channels[:-1])
        ):
            self.up_blocks.append(
                TimeResidualBlock(
                    in_channels + skip_channels, skip_channels, time_channels
                )
            )

        output_groups = min(8, channels[0])
        while channels[0] % output_groups:
            output_groups -= 1
        self.output_norm = nn.GroupNorm(output_groups, channels[0])
        self.output = nn.Conv2d(channels[0], 3, 3, padding=1)

        # Zero-initialize the final convolution so the network starts as an identity
        # mapping around the SDR input, preventing color drift or divergence
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.time_channels // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timesteps.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        if embedding.shape[1] < self.time_channels:
            embedding = F.pad(embedding, (0, self.time_channels - embedding.shape[1]))
        return self.time_mlp(embedding)

    def forward(
        self,
        noisy_hdr: torch.Tensor,
        sdr_condition: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the clean PQ HDR image in [0, 1]."""
        if noisy_hdr.shape != sdr_condition.shape:
            raise ValueError("Noisy HDR and SDR condition tensors must have the same shape.")

        time_embedding = self.time_embedding(timesteps)
        # Input features concatenate noisy state and SDR condition
        features = self.input(torch.cat((noisy_hdr, sdr_condition), dim=1))

        skips = []
        for index, block in enumerate(self.down_blocks):
            features = block(features, time_embedding)
            skips.append(features)
            if index < len(self.downsamples):
                features = self.downsamples[index](features)

        features = self.middle1(features, time_embedding)
        features = self.middle_spatial_attn(features)
        features = self.middle_attn(features)
        features = self.middle2(features, time_embedding)

        for block, skip in zip(self.up_blocks, reversed(skips[:-1])):
            features = F.interpolate(
                features, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            features = block(torch.cat((features, skip), dim=1), time_embedding)

        residual = self.output(F.silu(self.output_norm(features)))
        # SDR residual prior: HDR target is anchored to SDR condition
        pred_hdr = torch.clamp(sdr_condition + residual, 0.0, 1.0)
        return pred_hdr


def cosine_alpha_cumprod(
    timesteps: int = DIFFUSION_TIMESTEPS,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Stable cumulative alpha schedule with lower bound to avoid numerical blowups."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64, device=device)
    offset = 0.008
    alpha_bar = torch.cos(
        ((steps / timesteps + offset) / (1 + offset)) * math.pi / 2
    ).square()
    alpha_bar = alpha_bar / alpha_bar[0]
    # Bound alphas so alpha_bar never collapses to 0 at large timesteps
    alpha_bar = alpha_bar.clamp(min=0.005, max=0.9995)
    betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-5, 0.999)
    return torch.cumprod(1.0 - betas, dim=0).float()


def sample_ddim(
    model: ConditionalDiffusionUNet,
    sdr: torch.Tensor,
    alpha_cumprod: torch.Tensor,
    sampling_steps: int = 15,
    generator: torch.Generator | None = None,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generate an HDR PQ prediction with stable x0-parameterized DDIM sampling."""
    total_steps = alpha_cumprod.numel()
    sampling_steps = min(max(1, sampling_steps), total_steps)
    alphas = alpha_cumprod.to(device=sdr.device, dtype=torch.float32)

    times = torch.linspace(
        total_steps - 1, 0, sampling_steps, device=sdr.device
    ).long().unique_consecutive()

    if noise is None:
        noise = torch.randn(
            sdr.shape,
            device=sdr.device,
            dtype=sdr.dtype,
            generator=generator,
        )

    # State at time T starts on the trained noisy distribution
    alpha_t_start = alphas[times[0]]
    sample = (
        alpha_t_start.sqrt() * sdr
        + (1.0 - alpha_t_start).clamp(min=1e-5).sqrt() * noise
    )

    for index, timestep in enumerate(times):
        batch_timesteps = timestep.expand(sdr.shape[0])
        # Direct clean HDR target prediction
        pred_x0 = model(sample, sdr, batch_timesteps).clamp(0.0, 1.0)

        if index + 1 == len(times):
            sample = pred_x0
            break

        alpha_t = alphas[timestep]
        next_timestep = times[index + 1]
        alpha_next = alphas[next_timestep]

        # Implied noise: (sample - sqrt(alpha_t) * pred_x0) / sqrt(1 - alpha_t)
        sigma_t = (1.0 - alpha_t).clamp(min=1e-5).sqrt()
        pred_noise = (sample - alpha_t.sqrt() * pred_x0) / sigma_t

        # DDIM update step
        sample = (
            alpha_next.sqrt() * pred_x0
            + (1.0 - alpha_next).clamp(min=1e-5).sqrt() * pred_noise
        )

    return sample.clamp(0.0, 1.0)
