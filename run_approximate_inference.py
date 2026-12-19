"""Create a simple, non-ML HDR estimate from an SDR image."""

import argparse
import os
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np

from hdr_color import linear_to_srgb, srgb_to_linear


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create an approximate HDR estimate from an SDR image."
    )
    parser.add_argument("--input_sdr", required=True, help="Path to an 8-bit SDR image.")
    parser.add_argument("--output_dir", default="./inference_results")
    parser.add_argument(
        "--highlight_strength",
        type=float,
        default=8.0,
        help="Strength of the highlight expansion (default: 8).",
    )
    parser.add_argument(
        "--highlight_threshold",
        type=float,
        default=0.75,
        help="Linear luminance above which highlights are expanded (default: 0.75).",
    )
    return parser.parse_args()


def write_image(path: Path, image: np.ndarray, *params: int) -> None:
    if not cv2.imwrite(str(path), image, list(params)):
        raise OSError(f"Could not write output image: {path}")


def convert_sdr_to_hdr(
    sdr_rgb: np.ndarray,
    highlight_strength: float = 8.0,
    highlight_threshold: float = 0.75,
) -> np.ndarray:
    if highlight_strength < 0:
        raise ValueError("highlight_strength must be non-negative.")
    if not 0 <= highlight_threshold < 1:
        raise ValueError("highlight_threshold must be in [0, 1).")

    linear_sdr = srgb_to_linear(sdr_rgb)
    luminance = np.sum(
        linear_sdr * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32),
        axis=2,
        keepdims=True,
    )
    expanded_luminance = luminance + highlight_strength * np.square(
        np.maximum(luminance - highlight_threshold, 0.0)
    )
    scale = expanded_luminance / np.maximum(luminance, 1e-6)
    return (linear_sdr * scale).astype(np.float32)


def main():
    args = parse_args()

    input_path = Path(args.input_sdr).expanduser()
    if not input_path.is_file():
        sample_path = (
            Path(__file__).resolve().parent
            / "HDRTV1K_Dataset"
            / "test_set"
            / "test_sdr"
            / "001.png"
        )
        message = (
            f"SDR image not found: {input_path}\n"
            "Replace the example path with the path to an image on your computer."
        )
        if sample_path.is_file():
            message += (
                "\nTo try the bundled sample, run:\n"
                ".\\.venv\\Scripts\\python.exe run_approximate_inference.py "
                "--input_sdr \"HDRTV1K_Dataset\\test_set\\test_sdr\\001.png\""
            )
        raise SystemExit(message)

    sdr_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if sdr_bgr is None:
        raise SystemExit(
            f"Could not decode SDR image: {input_path}\n"
            "Check that it is a supported image file, such as PNG or JPEG."
        )

    sdr_rgb = cv2.cvtColor(sdr_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hdr_rgb = convert_sdr_to_hdr(
        sdr_rgb,
        highlight_strength=args.highlight_strength,
        highlight_threshold=args.highlight_threshold,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    exr_path = output_dir / f"{stem}_approximate_hdr.exr"
    hdr_path = output_dir / f"{stem}_approximate_hdr.hdr"
    preview_path = output_dir / f"{stem}_approximate_preview.png"

    hdr_bgr = cv2.cvtColor(hdr_rgb, cv2.COLOR_RGB2BGR)
    if cv2.haveImageWriter(".exr"):
        write_image(exr_path, hdr_bgr, cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_FLOAT)
        print(f"HDR EXR: {exr_path.resolve()}")
    else:
        print("[WARN] This OpenCV build cannot write EXR; skipping the EXR output.")
    write_image(hdr_path, hdr_bgr)

    tone_mapped = hdr_rgb / (1.0 + hdr_rgb)
    preview_rgb = np.clip(linear_to_srgb(tone_mapped), 0.0, 1.0)
    preview_rgb = (preview_rgb * 255.0).astype(np.uint8)
    sdr_preview = (sdr_rgb * 255.0).astype(np.uint8)
    preview = np.hstack([sdr_preview, preview_rgb])
    preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    write_image(preview_path, preview_bgr)

    print("Approximate SDR-to-HDR conversion complete (not an AI reconstruction).")
    print(f"HDR:     {hdr_path.resolve()}")
    print(f"Preview: {preview_path.resolve()}")


if __name__ == "__main__":
    main()
