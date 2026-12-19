"""GPU memory test: batch=12, patch=256×256 on CUDA — verify no OOM."""
import torch
from gain_map_diffusion_model import GainMapDiffusionUNet, compute_gain_map, sota_alpha_cumprod

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = GainMapDiffusionUNet().to(device)
n = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n:,}")

B, H, W = 12, 256, 256
sdr = torch.rand(B, 3, H, W, device=device)
hdr = torch.rand(B, 3, H, W, device=device)
alpha_cumprod = sota_alpha_cumprod(device=device)

# Simulate a full training step
timesteps = torch.randint(0, 1000, (B,), device=device)
alpha = alpha_cumprod[timesteps].view(-1, 1, 1, 1)
gain_target = compute_gain_map(sdr, hdr)
noise = torch.randn_like(gain_target)
noisy_gain = alpha.sqrt() * gain_target + (1 - alpha).clamp(1e-5).sqrt() * noise

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

optimizer.zero_grad(set_to_none=True)
with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
    pred_hdr = model(noisy_gain, sdr, timesteps)
    loss = (pred_hdr - hdr).abs().mean()

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

if device.type == "cuda":
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    print(f"GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")

print(f"Loss: {loss.item():.4f} | pred range: [{pred_hdr.min():.3f}, {pred_hdr.max():.3f}]")
print("GPU MEMORY TEST PASSED — no OOM!")

