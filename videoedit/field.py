"""A single continuous motion field for foreground, contact halo and surroundings."""

import cv2 as cv
import numpy as np


def boxes(masks):
    """Interpolate absent detections within this provisional block only."""
    found = {}
    for j, m in enumerate(masks):
        y, x = np.nonzero(m > 0.55)
        if len(y) >= 100:
            found[j] = (x.min(), y.min(), x.max(), y.max())
    if not found:
        raise ValueError("field requires at least one reliable detection")
    filled = np.stack(
        [
            np.interp(np.arange(len(masks)), list(found), v)
            for v in zip(*found.values(), strict=True)
        ],
        axis=1,
    )
    padded = np.pad(filled, ((1, 1), (0, 0)), mode="edge")
    return (padded[:-2] + 2 * filled + padded[2:]) / 4


def coordinates(box, x, y, h, w):
    x0, y0, x1, y1 = box
    return {
        "u": (x * (w - 1) - x0) / max(1, x1 - x0),
        "v": (y * (h - 1) - y0) / max(1, y1 - y0),
    }


def warp(img, fields, env):
    """Integrate a smooth inverse velocity field by scaling and squaring."""
    h, w = img.shape[:2]
    u, v = env["u"], env["v"]
    # The soft box surrounds body, ground contacts and the base of an attached wake.
    d = np.hypot(
        np.maximum(0, abs(u - 0.5) - 0.50) / 0.44,
        np.maximum(0, abs(v - 0.56) - 0.56) / 0.42,
    )
    a = np.clip(1 - d, 0, 1)
    a = a * a * (3 - 2 * a)
    x, y = env["x"], env["y"]
    sx, sy, bx, by = [np.clip(q, -24, 24) for q in fields]
    scale = -env["t"] * w / (416 * 16)
    dx = (a * sx + (1 - a) * bx) * np.clip(np.minimum(x, 1 - x) * 9, 0, 1) * scale
    dy = (a * sy + (1 - a) * by) * np.clip(np.minimum(y, 1 - y) * 6, 0, 1) * scale
    flow = np.stack([dx, dy], axis=-1).astype(np.float32)
    flow = cv.GaussianBlur(flow, (0, 0), max(1, w / 100))
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    for _ in range(4):
        flow += cv.remap(flow, grid + flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return cv.remap(img, grid + flow, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
