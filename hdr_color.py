"""Transfer-function and gamut conversions for HDRTV1K HDR images."""

import numpy as np


PQ_M1 = 2610.0 / 16384.0
PQ_M2 = 2523.0 / 32.0
PQ_C1 = 3424.0 / 4096.0
PQ_C2 = 2413.0 / 128.0
PQ_C3 = 2392.0 / 128.0
REFERENCE_WHITE_NITS = 100.0
REC2020_TO_SRGB = np.array(
    [
        [1.660491, -0.587641, -0.072850],
        [-0.124550, 1.132900, -0.008349],
        [-0.018151, -0.100579, 1.118730],
    ],
    dtype=np.float32,
)


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    return np.where(
        image <= 0.04045,
        image / 12.92,
        ((image + 0.055) / 1.055) ** 2.4,
    )


def linear_to_srgb(image: np.ndarray) -> np.ndarray:
    image = np.maximum(image, 0.0)
    return np.where(
        image <= 0.0031308,
        image * 12.92,
        1.055 * np.power(image, 1.0 / 2.4) - 0.055,
    )


def pq_to_nits(pq_rgb: np.ndarray) -> np.ndarray:
    """Decode SMPTE ST 2084 PQ RGB values to absolute luminance in nits."""
    signal = np.clip(np.asarray(pq_rgb, dtype=np.float32), 0.0, 1.0)
    powered = np.power(signal, 1.0 / PQ_M2)
    numerator = np.maximum(powered - PQ_C1, 0.0)
    denominator = np.maximum(PQ_C2 - PQ_C3 * powered, 1e-8)
    return 10000.0 * np.power(numerator / denominator, 1.0 / PQ_M1)


def pq_rec2020_to_linear_srgb(pq_rgb: np.ndarray) -> np.ndarray:
    """Decode PQ Rec.2020 RGB to linear sRGB, relative to a 100-nit white."""
    rec2020_nits = pq_to_nits(pq_rgb)
    linear_rec2020 = rec2020_nits / REFERENCE_WHITE_NITS
    linear_srgb = np.einsum("...c,dc->...d", linear_rec2020, REC2020_TO_SRGB)
    return np.maximum(linear_srgb, 0.0)


def tone_map_for_sdr(linear_rgb: np.ndarray) -> np.ndarray:
    """Compress HDR highlights while retaining SDR midtones for an SDR preview."""
    positive_rgb = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    luminance = np.sum(
        positive_rgb * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32),
        axis=-1,
        keepdims=True,
    )
    knee = 0.75
    mapped_luminance = np.where(
        luminance <= knee,
        luminance,
        knee + (1.0 - knee) * -np.expm1(-(luminance - knee) / (1.0 - knee)),
    )
    scale = np.divide(
        mapped_luminance,
        luminance,
        out=np.ones_like(mapped_luminance),
        where=luminance > 1e-8,
    )
    return np.clip(linear_to_srgb(positive_rgb * scale), 0.0, 1.0)
