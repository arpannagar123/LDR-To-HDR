"""Generate paired PQ-encoded HDR target patches for SDR-to-HDR training."""

import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────
DATASET_ROOT  = Path("./processed_dataset")
PARQUET_PATH  = DATASET_ROOT / "train_metadata.parquet"
HDR_TARGET_DIR = DATASET_ROOT / "hdr_pq_patches"
HDR_DIR       = Path("./HDRTV1K_Dataset/train_hdr")
PATCH_SIZE    = 512
# ──────────────────────────────────────────────────────────────────────────────

# Regex to extract (stem, y, x) from patch IDs such as "samsung_041_y0_x3072".
PATCH_RE = re.compile(r"^(.+)_y(\d+)_x(\d+)$")


def load_hdr_full(hdr_path: Path) -> np.ndarray:
    """Load an HDR frame as normalized PQ RGB code values."""
    img = cv2.imread(str(hdr_path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read HDR file: {hdr_path}")
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
    elif img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    else:
        img = img.astype(np.float32)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32)


def has_hdr_target(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path) as archive:
            return "hdr_pq" in archive.files
    except (OSError, ValueError):
        return False


def load_sdr_patch_normalized(sdr_path: Path) -> np.ndarray:
    """Load an 8-bit SDR PNG patch, normalize to float32 RGB [0,1]."""
    bgr = cv2.imread(str(sdr_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read SDR patch: {sdr_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def main():
    if not PARQUET_PATH.exists():
        print(f"[ERROR] Parquet manifest not found: {PARQUET_PATH}")
        sys.exit(1)
    if not HDR_DIR.exists():
        print(f"[ERROR] HDR directory not found: {HDR_DIR}")
        sys.exit(1)

    HDR_TARGET_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PARQUET_PATH)
    if "hdr_target" not in df.columns:
        if "gain_map" not in df.columns:
            raise ValueError("Manifest must contain an 'hdr_target' column.")
        df["hdr_target"] = df["gain_map"].map(
            lambda value: f"hdr_pq_patches/{Path(str(value)).name}"
        )
        df = df.drop(columns=["gain_map"])
        df.to_parquet(PARQUET_PATH, engine="pyarrow", index=False)
        print("[INFO] Updated the legacy manifest to reference PQ HDR targets.")
    print(f"[INFO] Loaded {len(df)} records from parquet manifest.")

    # Pre-build HDR stem → path lookup
    hdr_map = {p.stem.lower(): p for p in HDR_DIR.glob("*.png")}
    print(f"[INFO] Found {len(hdr_map)} HDR frames in {HDR_DIR}")

    # Group rows by original HDR stem — load each HDR image only ONCE
    groups = defaultdict(list)
    parse_errors = 0
    for _, row in df.iterrows():
        target_rel = row["hdr_target"]
        patch_id = Path(target_rel).stem
        m = PATCH_RE.match(patch_id)
        if not m:
            print(f"[WARN] Cannot parse patch_id '{patch_id}' — skipping.")
            parse_errors += 1
            continue
        stem, y_str, x_str = m.group(1).lower(), m.group(2), m.group(3)
        groups[stem].append((int(y_str), int(x_str), row["sdr_image"], target_rel))

    print(f"[INFO] Grouped into {len(groups)} unique HDR frames. Parse errors: {parse_errors}")

    generated = 0
    skipped   = 0
    errors    = 0

    for stem, patches in tqdm(groups.items(), desc="Processing HDR frames", unit="frame"):
        all_done = all(
            has_hdr_target(DATASET_ROOT / target_path)
            for _, _, _, target_path in patches
        )
        if all_done:
            skipped += len(patches)
            continue

        if stem not in hdr_map:
            print(f"\n[WARN] HDR frame not found for stem '{stem}' — skipping {len(patches)} patches.")
            errors += len(patches)
            continue

        try:
            hdr_full = load_hdr_full(hdr_map[stem])
        except FileNotFoundError as e:
            print(f"\n[ERROR] {e}")
            errors += len(patches)
            continue

        for y, x, sdr_rel, target_rel in patches:
            target_path = DATASET_ROOT / target_rel
            if has_hdr_target(target_path):
                skipped += 1
                continue

            sdr_path  = DATASET_ROOT / sdr_rel
            try:
                sdr_patch  = load_sdr_patch_normalized(sdr_path)
                hdr_patch  = hdr_full[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

                if hdr_patch.shape != sdr_patch.shape:
                    raise ValueError(
                        f"SDR/HDR patch shapes differ: {sdr_patch.shape} != {hdr_patch.shape}"
                    )
                hdr_pq = np.clip(hdr_patch, 0.0, 1.0).astype(np.float16)
                np.savez_compressed(str(target_path), hdr_pq=hdr_pq)
                generated += 1
            except (OSError, ValueError, cv2.error, KeyError) as e:
                print(f"\n[ERROR] Patch {target_rel}: {e}")
                errors += 1

    print("\n==================================================================")
    print(" HDR PQ Target Generation Complete")
    print("==================================================================")
    print(f"  Generated : {generated}")
    print(f"  Skipped   : {skipped} (already existed)")
    print(f"  Errors    : {errors}")
    print(f"  Output    : {HDR_TARGET_DIR} (hdr_pq array, Rec.2020/PQ)")
    print("==================================================================")
    if errors or parse_errors:
        raise RuntimeError(
            f"PQ target generation had {errors} patch errors and {parse_errors} "
            "unparseable manifest rows."
        )


if __name__ == "__main__":
    main()
