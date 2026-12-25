"""Portable pixel operations. Regions, reference alignment and timing belong to the caller."""

import cv2
import numpy as np

from ..surface import bounded_detail


def weights(x, shape, low=0, high=1):
    a = np.asarray(x, dtype=np.float32)
    if not np.isfinite(a).all() or np.any(a < low) or np.any(a > high):
        raise ValueError(f"Expected finite weights in [{low},{high}]")
    return np.broadcast_to(a, shape)


def edit(rgb, mask, strength, aligned=None):
    """Bounded luminance enhancement or aligned reference detail transfer."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 THWC RGB")
    a = weights(mask, rgb.shape[:-1]) * weights(strength, rgb.shape[:-1], -3, 3)
    if aligned is not None:
        ref = np.asarray(aligned)
        if ref.dtype != np.uint8:
            raise ValueError("Reference must be uint8")
        ref = np.broadcast_to(ref, rgb.shape)
    result = rgb.copy()
    for i, im in enumerate(rgb):
        if not a[i].any():
            continue

        def bands(x):
            luma = cv2.cvtColor(x.astype("float32") / 255, cv2.COLOR_RGB2Lab)[..., 0]
            return bounded_detail(luma)

        residual = bands(im)
        if aligned is not None:
            residual = bands(ref[i]) - residual
        # Equal channel increments preserve chroma differences before clipping.
        delta = np.rint(2.55 * a[i] * residual)[..., None]
        result[i] = np.clip(im + delta, 0, 255).astype("uint8")
    return result
