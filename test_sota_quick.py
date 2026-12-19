"""Quick smoke test for the SOTA Gain-Map Diffusion model."""
import torch
from gain_map_diffusion_model import (
    GainMapDiffusionUNet,
    compute_gain_map,
    reconstruct_hdr_from_gain_map,
    sota_alpha_cumprod,
    sample_ddim_gainmap,
)

def main():
    m = GainMapDiffusionUNet()
    n = sum(p.numel() for p in m.parameters())
    print(f"Model OK — {n:,} parameters")

    sdr = torch.rand(1, 3, 64, 64)
    gain = torch.rand(1, 3, 64, 64)
    t = torch.tensor([100])
    out = m(gain, sdr, t)
    print(f"Forward OK — shape: {out.shape}, range [{out.min():.3f}, {out.max():.3f}]")

    alpha = sota_alpha_cumprod()
    pred = sample_ddim_gainmap(m, sdr, alpha, sampling_steps=3)
    print(f"DDIM OK — shape: {pred.shape}, range [{pred.min():.3f}, {pred.max():.3f}]")

    g = compute_gain_map(sdr, out)
    r = reconstruct_hdr_from_gain_map(sdr, g)
    print(f"Gain map OK — gain range [{g.min():.3f}, {g.max():.3f}], reconstruct [{r.min():.3f}, {r.max():.3f}]")

    # Test sdr_hdr_model import
    from sdr_hdr_model import load_trained_model
    print("sdr_hdr_model import OK")

    print("\nALL CHECKS PASSED")

if __name__ == "__main__":
    main()

