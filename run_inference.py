"""Use the trained SDR-to-HDR model to convert an SDR image."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from hdr_color import pq_rec2020_to_linear_srgb, pq_to_nits, tone_map_for_sdr
from sdr_hdr_model import load_trained_model, predict_hdr_pq, predict_hdr_pq_sota


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert an SDR image with the trained HDRTV1K model."
    )
    parser.add_argument("--input_sdr", required=True, help="PNG, JPEG, WebP or BMP SDR image.")
    parser.add_argument(
        "--checkpoint_path",
        default=None,
        help="Override the selected model's default checkpoint path.",
    )
    parser.add_argument(
        "--model",
        choices=("supervised", "pix2pix", "diffusion", "sota"),
        default="sota",
        help="Select the supervised L1, Pix2Pix GAN, conditional diffusion, or SOTA gain-map diffusion model.",
    )
    parser.add_argument("--output_dir", default="./inference_results")
    parser.add_argument(
        "--tile_size",
        type=int,
        default=None,
        help="Inference tile size (adaptive by default).",
    )
    parser.add_argument("--tile_overlap", type=int, default=64)
    parser.add_argument("--diffusion_steps", type=int, default=6)
    return parser.parse_args()


def save_image(path: Path, extension: str, image: np.ndarray, *params: int) -> None:
    success, encoded = cv2.imencode(extension, image, list(params))
    if not success:
        raise OSError(f"Could not encode output image: {path}")
    path.write_bytes(encoded.tobytes())


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_sdr).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"SDR image not found: {input_path}")
    source = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if source is None:
        raise ValueError(f"Could not decode SDR image: {input_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    default_checkpoints = {
        "supervised": "./checkpoints/hdrtv1k_pq_rgb/final_model/model.pt",
        "pix2pix": "./checkpoints/hdrtv1k_pix2pix/final_model/model.pt",
        "diffusion": "./checkpoints/hdrtv1k_diffusion/final_model/model.pt",
        "sota": "./checkpoints/hdrtv1k_sota/final_model/model.pt",
    }
    checkpoint_path = args.checkpoint_path or default_checkpoints[args.model]
    model = load_trained_model(checkpoint_path, device)
    sdr_rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if args.model == "sota":
        predicted_hdr_pq = predict_hdr_pq_sota(
            model,
            sdr_rgb,
            device,
            tile_size=args.tile_size,
            overlap=args.tile_overlap,
            diffusion_steps=args.diffusion_steps,
        )
    else:
        predicted_hdr_pq = predict_hdr_pq(
            model,
            sdr_rgb,
            device,
            tile_size=args.tile_size,
            overlap=args.tile_overlap,
            diffusion_steps=args.diffusion_steps,
        )
    hdr_linear_srgb = pq_rec2020_to_linear_srgb(predicted_hdr_pq)
    hdr_bgr = cv2.cvtColor(hdr_linear_srgb, cv2.COLOR_RGB2BGR)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    output_suffix = {
        "supervised": "ai",
        "pix2pix": "pix2pix",
        "diffusion": "diffusion",
        "sota": "sota",
    }[args.model]
    hdr_path = output_dir / f"{stem}_{output_suffix}_hdr.hdr"
    preview_path = output_dir / f"{stem}_{output_suffix}_preview.png"
    save_image(hdr_path, ".hdr", hdr_bgr)

    preview_hdr = tone_map_for_sdr(hdr_linear_srgb)
    comparison = np.hstack(
        [
            cv2.resize(sdr_rgb, (sdr_rgb.shape[1], sdr_rgb.shape[0])),
            preview_hdr,
        ]
    )
    save_image(
        preview_path,
        ".png",
        cv2.cvtColor((comparison * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
    )

    print(f"{args.model} SDR-to-HDR inference complete.")
    print(f"Device:  {device}")
    print(f"Predicted peak channel: {float(np.max(pq_to_nits(predicted_hdr_pq))):.1f} nits")
    print(f"HDR:     {hdr_path.resolve()}")
    print(f"Preview: {preview_path.resolve()}")


if __name__ == "__main__":
    main()
