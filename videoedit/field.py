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
    u, v = env["u"], env["v"]
    # The soft box surrounds body, ground contacts and the base of an attached wake.
    d = np.hypot(
        np.maximum(0, abs(u - 0.5) - 0.50) / 0.44,
        np.maximum(0, abs(v - 0.56) - 0.56) / 0.42,
    )
    a = np.clip(1 - d, 0, 1)
    a = a * a * (3 - 2 * a)
    sx, sy, bx, by = [np.clip(q, -24, 24) for q in fields]
    mapping = integrate(a * sx + (1 - a) * bx, a * sy + (1 - a) * by, env)
    return sample(img, mapping)


def integrate(dx, dy, env):
    h, w = dx.shape
    x, y = env["x"], env["y"]
    scale = -env["t"] * w / (416 * 16)
    dx = dx * np.clip(np.minimum(x, 1 - x) * 9, 0, 1) * scale
    dy = dy * np.clip(np.minimum(y, 1 - y) * 6, 0, 1) * scale
    flow = np.stack([dx, dy], axis=-1).astype(np.float32)
    flow = cv.GaussianBlur(flow, (0, 0), max(1, w / 100))
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    for _ in range(4):
        flow += cv.remap(flow, grid + flow, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return grid + flow


def sample(img, mapping):
    return cv.remap(img, mapping, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)


def attached_shadow(img, mask, env):
    """Small dark components contiguous with the subject at its base."""
    u, v = env["u"], env["v"]
    band = (u > -0.75) & (u < 1.75) & (v > 0.57) & (v < 1.48)
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    support = mask > 0.45
    ground = gray[band & ~support]
    if len(ground) < 100:
        return support
    dark = (gray < min(78, np.percentile(ground, 65) * 0.57)) & band
    _, labels, stats, _ = cv.connectedComponentsWithStats((dark & ~support).astype(np.uint8))
    ring = cv.dilate(support.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    touching = np.bincount(labels[ring & dark], minlength=len(stats))
    valid = (touching > 6) & (stats[:, cv.CC_STAT_AREA] < 1.2 * support.sum())
    valid[0] = False
    return support | valid[labels]


def layers(img, mask, fields, env):
    """Keep the pavement in the background, fill thin exposed regions before polish."""
    if env["t"] == 0:
        return img
    sx, sy, bx, by = [np.clip(q, -24, 24) for q in fields]
    back = integrate(bx, by, env)
    if np.array_equal(sx, bx) and np.array_equal(sy, by):
        return sample(img, back)
    if (mask > 0.55).sum() < 100:
        return warp(img, fields, env)
    front = integrate(sx, sy, env)
    solid = attached_shadow(img, mask, env)
    halo = cv.dilate(solid.astype(np.uint8), np.ones((5, 5), np.uint8))
    alpha = cv.GaussianBlur(solid.astype(np.float32), (0, 0), 1.5)
    a = np.clip(sample(alpha, front), 0, 1)
    # Only the newly exposed strip needs reconstruction. Use pixels from outside
    # the whole source silhouette so that inpainting cannot copy the old car.
    h, w = img.shape[:2]
    size = (max(1, w // 3), max(1, h // 3))
    tiny = cv.resize(img, size, interpolation=cv.INTER_AREA)
    tiny_mask = cv.resize(halo.astype(np.float32), size, interpolation=cv.INTER_AREA) > 0.02
    fill = cv.inpaint(tiny, tiny_mask.astype(np.uint8), 3, cv.INPAINT_TELEA)
    repaired = np.where(halo[..., None] > 0, cv.resize(fill, (w, h)), img)
    out = a[..., None] * sample(img, front) + (1 - a[..., None]) * sample(repaired, back)
    return np.rint(out).clip(0, 255).astype(np.uint8)
