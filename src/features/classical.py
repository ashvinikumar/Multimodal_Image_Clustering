from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def extract_classical_descriptor(image: Image.Image, color_bins: int = 16, ori_bins: int = 18) -> np.ndarray:
    """
    Compute L2-normalized classical visual descriptor concatenating:
    - Per-channel HSV color histograms (3 * color_bins)
    - Sobel gradient magnitude-weighted orientation histogram (ori_bins)
    - Spatial luminance moments (mean, std, skewness proxy across 2x2 quadrants)
    """
    resized = image.convert("RGB").resize((128, 128))
    hsv = np.asarray(resized.convert("HSV"), dtype=np.float32) / 255.0

    hist_parts = []
    for ch in range(3):
        hist, _ = np.histogram(hsv[:, :, ch], bins=color_bins, range=(0.0, 1.0), density=False)
        hist_parts.append(hist.astype(np.float32) / (128.0 * 128.0))

    gray = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

    mag = np.hypot(gx, gy)
    angle = (np.arctan2(gy, gx) + np.pi) % np.pi  # unsigned [0, pi)
    ori_hist, _ = np.histogram(angle, bins=ori_bins, range=(0.0, np.pi), weights=mag)
    ori_hist = ori_hist.astype(np.float32) / (np.sum(ori_hist) + 1e-8)

    quad_stats = []
    for r_slice in (slice(0, 64), slice(64, 128)):
        for c_slice in (slice(0, 64), slice(64, 128)):
            patch = gray[r_slice, c_slice]
            quad_stats.extend([float(np.mean(patch)), float(np.std(patch))])

    vec = np.concatenate([*hist_parts, ori_hist, np.asarray(quad_stats, dtype=np.float32)])
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def extract_classical_batch(image_paths: Iterable[str | Path]) -> np.ndarray:
    features = []
    for p in image_paths:
        with Image.open(p) as img:
            features.append(extract_classical_descriptor(img))
    return np.vstack(features)
