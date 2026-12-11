"""Image preprocessing module for lighting correction and noise removal."""

from __future__ import annotations

import cv2
import numpy as np


def remove_noise(
    frame_bgr: np.ndarray,
    method: str = "bilateral",
    d: int = 5,
    sigma_color: float = 45.0,
    sigma_space: float = 45.0,
) -> np.ndarray:
    """Remove camera sensor noise while preserving facial edges.

    Args:
        frame_bgr: Input image in BGR uint8 format.
        method: Denoising method ('bilateral', 'gaussian', or 'nlm').
        d: Diameter of pixel neighborhood for bilateral filter.
        sigma_color: Filter sigma in color space.
        sigma_space: Filter sigma in coordinate space.

    Returns:
        Denoised BGR uint8 image.
    """
    if method == "bilateral":
        return cv2.bilateralFilter(frame_bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    if method == "gaussian":
        return cv2.GaussianBlur(frame_bgr, (5, 5), sigmaX=1.0)
    if method == "nlm":
        return cv2.fastNlMeansDenoisingColored(frame_bgr, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unsupported denoising method: {method}")


def adaptive_gamma_correction(frame_bgr: np.ndarray, target_brightness: float = 128.0) -> np.ndarray:
    """Normalize global frame brightness using adaptive gamma correction.

    Computes gamma from the mean luminance in HSV Value channel so dark scenes
    are brightened and overexposed scenes are toned down automatically.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_v = max(mean_v, 10.0)

    # Solve (mean_v / 255)^gamma = target_brightness / 255
    gamma = np.log(target_brightness / 255.0) / np.log(mean_v / 255.0)
    gamma = float(np.clip(gamma, 0.45, 2.2))

    if abs(gamma - 1.0) < 0.05:
        return frame_bgr

    inv_lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(frame_bgr, inv_lut)


def apply_clahe_lab(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast and correct uneven lighting via CLAHE on LAB L-channel."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_frame(
    frame_bgr: np.ndarray,
    denoise: bool = True,
    lighting_norm: bool = True,
    denoise_method: str = "bilateral",
) -> np.ndarray:
    """Run full preprocessing pipeline: noise removal followed by lighting normalization.

    Args:
        frame_bgr: Input BGR image (uint8).
        denoise: Whether to apply edge-preserving noise removal.
        lighting_norm: Whether to apply adaptive gamma + CLAHE lighting correction.
        denoise_method: 'bilateral', 'gaussian', or 'nlm'.

    Returns:
        Preprocessed BGR image (uint8).
    """
    out = frame_bgr.copy()
    if denoise:
        out = remove_noise(out, method=denoise_method)
    if lighting_norm:
        out = adaptive_gamma_correction(out)
        out = apply_clahe_lab(out)
    return out


def degrade_image_for_test(
    frame_bgr: np.ndarray,
    gamma: float = 2.4,
    noise_std: float = 18.0,
    seed: int | None = 42,
) -> np.ndarray:
    """Simulate harsh low-light + sensor noise conditions for robustness benchmarking."""
    rng = np.random.default_rng(seed)
    # Darken image (gamma > 1 darkens normalized intensities)
    normalized = frame_bgr.astype(np.float32) / 255.0
    darkened = (normalized ** gamma) * 255.0
    noise = rng.normal(0.0, noise_std, size=frame_bgr.shape).astype(np.float32)
    degraded = np.clip(darkened + noise, 0, 255).astype(np.uint8)
    return degraded
