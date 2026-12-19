"""
prepare_hdrtv1k.py
==================
Preprocessing pipeline for the HDRTV1K dataset tailored for a 6 GB VRAM GPU training environment.

Key Operations:
1. Discovers and matches paired HDRTV1K SDR and HDR10 images.
2. Slices paired images into non-overlapping 512x512 patches.
3. Filters dead/empty zones by discarding patches with SDR variance < 0.005.
4. Stores paired HDRTV1K targets as normalized PQ-encoded Rec.2020 RGB.
5. Exports SDR patches as PNG and HDR targets as compressed float16 NPZ files.
6. Generates Hugging Face compatible manifest: train_metadata.parquet.
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# Crucial: Enable OpenEXR support in OpenCV before importing cv2
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preprocess paired HDRTV1K SDR/PQ-HDR patches for model training."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="./HDRTV1K_Dataset",
        help="Root directory of the raw HDRTV1K dataset.",
    )
    parser.add_argument(
        "--sdr_dir",
        type=str,
        default=None,
        help="Path to SDR directory (optional if subfolder 'sdr' or 'train/sdr' exists in dataset_dir).",
    )
    parser.add_argument(
        "--hdr_dir",
        type=str,
        default=None,
        help="Path to HDR directory (optional if subfolder 'hdr' or 'train/hdr' exists in dataset_dir).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./processed_dataset",
        help="Output directory to store SDR patches, PQ-HDR target NPZ files, and manifest.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=512,
        help="Resolution of the saved image and gain-map patches.",
    )
    parser.add_argument(
        "--min_variance",
        type=float,
        default=0.005,
        help="Minimum normalized SDR variance threshold (patches below this are discarded as dead zones).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="high dynamic range photo with bright highlights",
        help="Text prompt description for the Hugging Face parquet manifest.",
    )
    return parser.parse_args()


def locate_image_pairs(dataset_dir: Path, sdr_dir: Path = None, hdr_dir: Path = None):
    """
    Locates paired SDR and HDR image files across multiple possible directory conventions.
    """
    # Check explicit directories first
    if sdr_dir and hdr_dir and sdr_dir.exists() and hdr_dir.exists():
        sdr_folder, hdr_folder = sdr_dir, hdr_dir
    else:
        # Search common directory structures
        search_paths = [
            (dataset_dir / "train" / "sdr", dataset_dir / "train" / "hdr"),
            (dataset_dir / "sdr", dataset_dir / "hdr"),
            (dataset_dir / "SDR", dataset_dir / "HDR"),
            (dataset_dir / "train_sdr", dataset_dir / "train_hdr"),
            (dataset_dir, dataset_dir),
        ]
        sdr_folder, hdr_folder = None, None
        for s, h in search_paths:
            if s.exists() and h.exists() and s != dataset_dir:
                sdr_folder, hdr_folder = s, h
                break

        if sdr_folder is None:
            sdr_folder = dataset_dir
            hdr_folder = dataset_dir

    print(f"[INFO] Scanning SDR directory: {sdr_folder}")
    print(f"[INFO] Scanning HDR directory: {hdr_folder}")

    sdr_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    # Include .png/.jpg as HDRTV1K provides 16-bit PNG for HDR frames
    hdr_exts = {".hdr", ".exr", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}

    sdr_map = {}
    for p in sdr_folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in sdr_exts:
            # Index by clean stem and raw stem
            clean_stem = p.stem.lower().replace("_sdr", "").replace("-sdr", "")
            sdr_map[clean_stem] = p
            sdr_map[p.stem.lower()] = p

    pairs = []
    for p in hdr_folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in hdr_exts:
            clean_stem = p.stem.lower().replace("_hdr", "").replace("-hdr", "")
            if clean_stem in sdr_map:
                pairs.append((sdr_map[clean_stem], p))
            elif p.stem.lower() in sdr_map:
                pairs.append((sdr_map[p.stem.lower()], p))

    # Also handle single folder where SDR and HDR files share stem with _sdr and _hdr
    if len(pairs) == 0 and sdr_folder == hdr_folder:
        for sdr_path in sdr_folder.glob("*_sdr.*"):
            stem = sdr_path.stem[:-4]
            for ext in hdr_exts:
                hdr_candidate = sdr_folder / f"{stem}_hdr{ext}"
                if hdr_candidate.exists():
                    pairs.append((sdr_path, hdr_candidate))
                    break

    # Deduplicate in case both clean and raw stem matched the same pair
    unique_pairs = []
    seen = set()
    for sdr_p, hdr_p in pairs:
        key = (str(sdr_p.resolve()), str(hdr_p.resolve()))
        if key not in seen:
            seen.add(key)
            unique_pairs.append((sdr_p, hdr_p))

    unique_pairs.sort(key=lambda x: x[0].stem)
    return unique_pairs


def load_sdr_image(path: Path) -> np.ndarray:
    """
    Reads an 8-bit SDR image and normalizes it to float32 in range [0.0, 1.0] (RGB format).
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read SDR image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def load_hdr_image(path: Path) -> np.ndarray:
    """
    Reads an HDRTV1K image and returns normalized PQ code values in RGB order.
    This function does not decode PQ into linear light.
    """
    # OpenCV IMREAD_UNCHANGED | IMREAD_ANYDEPTH reads full 16-bit or 32-bit channels
    hdr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if hdr is None:
        # Fallback to imageio if available
        try:
            import imageio.v3 as iio
            hdr = iio.imread(str(path))
        except Exception as e:
            raise ValueError(f"Failed to read HDR image: {path}. Error: {e}")

    # Normalize based on source bit depth to 32-bit float
    if hdr.dtype == np.uint16:
        # Preserve the normalized code values; HDRTV1K PNG targets are PQ encoded.
        hdr = hdr.astype(np.float32) / 65535.0
    elif hdr.dtype == np.uint8:
        hdr = hdr.astype(np.float32) / 255.0
    else:
        hdr = hdr.astype(np.float32)

    # Check channels and layout
    if hdr.ndim == 2:
        hdr = np.stack([hdr] * 3, axis=-1)
    elif hdr.ndim == 3 and hdr.shape[2] == 4:
        # RGBA -> RGB
        hdr = hdr[:, :, :3]

    if hdr.ndim == 3 and hdr.shape[2] == 3:
        # Convert BGR to RGB
        hdr = cv2.cvtColor(hdr, cv2.COLOR_BGR2RGB)

    return hdr.astype(np.float32)


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir).resolve()
    sdr_dir = Path(args.sdr_dir).resolve() if args.sdr_dir else None
    hdr_dir = Path(args.hdr_dir).resolve() if args.hdr_dir else None
    output_dir = Path(args.output_dir).resolve()

    sdr_patches_dir = output_dir / "sdr_patches"
    hdr_targets_dir = output_dir / "hdr_pq_patches"
    sdr_patches_dir.mkdir(parents=True, exist_ok=True)
    hdr_targets_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print(" HDRTV1K PQ HDR Target Preprocessing Pipeline")
    print("==================================================================")
    print(f"Dataset Root      : {dataset_dir}")
    print(f"Output Directory  : {output_dir}")
    print(f"Patch Resolution  : {args.patch_size}x{args.patch_size} (Non-overlapping)")
    print(f"SDR Var Threshold : {args.min_variance}")
    print("HDR Target Format : Normalized Rec.2020 PQ float16 NPZ")
    print("------------------------------------------------------------------")

    pairs = locate_image_pairs(dataset_dir, sdr_dir, hdr_dir)
    print(f"[INFO] Found {len(pairs)} SDR-HDR image pairs.")

    if len(pairs) == 0:
        print(f"[WARN] No matched SDR-HDR pairs found in '{dataset_dir}'.")
        print("Please place the HDRTV1K dataset files in:")
        print(f"  - SDR: {dataset_dir / 'sdr'} (or {dataset_dir / 'train' / 'sdr'})")
        print(f"  - HDR: {dataset_dir / 'hdr'} (or {dataset_dir / 'train' / 'hdr'})")
        print("Expected formats: SDR (.png/.jpg), HDR (.hdr/.exr)")
        return

    metadata_records = []
    total_extracted = 0
    total_kept = 0
    total_discarded = 0
    patch_size = args.patch_size
    stride = patch_size  # Non-overlapping requirement

    print("\n[INFO] Slicing paired SDR/PQ-HDR frames...")
    for sdr_path, hdr_path in tqdm(pairs, desc="Processing pairs"):
        try:
            sdr_full = load_sdr_image(sdr_path)
            hdr_full = load_hdr_image(hdr_path)
        except Exception as e:
            print(f"\n[ERROR] Skipping pair {sdr_path.name} / {hdr_path.name}: {e}")
            continue

        # Spatial consistency check
        if sdr_full.shape[:2] != hdr_full.shape[:2]:
            h, w = min(sdr_full.shape[0], hdr_full.shape[0]), min(sdr_full.shape[1], hdr_full.shape[1])
            sdr_full = sdr_full[:h, :w]
            hdr_full = hdr_full[:h, :w]

        H, W, _ = sdr_full.shape
        base_name = sdr_path.stem

        # Non-overlapping patch slicing
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                total_extracted += 1
                sdr_patch = sdr_full[y : y + patch_size, x : x + patch_size]
                hdr_patch = hdr_full[y : y + patch_size, x : x + patch_size]

                # Step 2 Constraint: Discard patch if SDR variance < 0.005
                sdr_variance = float(np.var(sdr_patch))
                if sdr_variance < args.min_variance:
                    total_discarded += 1
                    continue

                # Patch filenames
                patch_id = f"{base_name}_y{y}_x{x}"
                sdr_filename = f"{patch_id}.png"
                target_filename = f"{patch_id}.npz"

                sdr_dest = sdr_patches_dir / sdr_filename
                target_dest = hdr_targets_dir / target_filename

                # Save 8-bit SDR patch as PNG
                sdr_uint8 = np.clip(sdr_patch * 255.0, 0.0, 255.0).astype(np.uint8)
                cv2.imwrite(str(sdr_dest), cv2.cvtColor(sdr_uint8, cv2.COLOR_RGB2BGR))

                np.savez_compressed(
                    str(target_dest),
                    hdr_pq=np.clip(hdr_patch, 0.0, 1.0).astype(np.float16),
                )

                # Record metadata with relative paths for portability
                metadata_records.append(
                    {
                        "sdr_image": f"sdr_patches/{sdr_filename}",
                        "hdr_target": f"hdr_pq_patches/{target_filename}",
                        "prompt": args.prompt,
                        "sdr_variance": round(sdr_variance, 6),
                        "patch_id": patch_id,
                    }
                )
                total_kept += 1

    # Generate train_metadata.parquet manifest
    print("\n[INFO] Generating Hugging Face compatible manifest...")
    df = pd.DataFrame(metadata_records)
    parquet_path = output_dir / "train_metadata.parquet"
    df.to_parquet(str(parquet_path), engine="pyarrow", index=False)

    print("==================================================================")
    print(" Preprocessing Complete!")
    print("==================================================================")
    print(f"Total Patches Sliced   : {total_extracted}")
    print(f"Patches Kept (Valid)   : {total_kept}")
    print(f"Patches Discarded (Var): {total_discarded} (variance < {args.min_variance})")
    print(f"Manifest Generated     : {parquet_path}")
    print(f"Parquet Rows Count     : {len(df)}")
    print("==================================================================")


if __name__ == "__main__":
    main()
