"""Coupled scene and subject velocity programs on clean predictions, before VAE writeback."""

import cv2 as cv
import numpy as np

from .field import attached_shadow, integrate, sample


def smooth(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def velocity(img, mask, fields, env, tangent=False):
    """Move the subject and contact collar together in a single field."""
    w = mask.shape[1]
    if (mask > 0.55).sum() < 100:
        raise ValueError("Scenery requires reliable subject masks throughout the block")
    dx, dy, weight, feather = fields[:4]
    scale = w / 416
    solid = attached_shadow(img, mask, env) | (mask > 0.25)
    distance = cv.distanceTransform((~solid).astype(np.uint8), cv.DIST_L2, 5)
    free = smooth((distance / scale - 2) / feather)
    collar = 1 - free if len(fields) == 8 else None
    x, y = env["x"], env["y"]
    xx = smooth(np.minimum(x, 1 - x) * 7)
    yy = smooth(np.minimum(y, 1 - y) * 5)
    v = np.stack((np.clip(dx, -96, 96), np.clip(dy, -60, 60)), axis=-1)
    v *= np.clip(weight, 0, 1)[..., None]
    v = cv.GaussianBlur(v, (0, 0), max(1, scale * 4))
    if tangent:
        v[..., 0] *= xx
        v[..., 1] *= yy
    else:
        free *= xx
        free *= yy
    v *= (free * scale * smooth(env["t"]))[..., None]
    if collar is not None:
        # Feather into the scene velocity, following the same boundary conditions.
        unit = scale * smooth(env["t"])
        for i, edge in enumerate((xx, yy)):
            limit = edge if tangent else xx * yy
            v[..., i] += fields[6 + i] * collar * limit * unit
    return v


def area_bounds(grid):
    """Bound the Jacobian of the bilinear interpolant at all four cell corners."""
    x = np.diff(grid, axis=1)
    y = np.diff(grid, axis=0)
    lo, hi = np.inf, -np.inf
    for a in (x[:-1], x[1:]):
        for b in (y[:, :-1], y[:, 1:]):
            det = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
            lo = min(lo, float(det.min()))
            hi = max(hi, float(det.max()))
    return lo, hi


def reconstruct(frames, flows, stats=None, pan=0):
    """Scale and square without cutting out or synthesizing exposed strips."""
    h, w = frames.shape[1:3]
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    if pan:
        dx = np.full((h, w), pan, dtype=np.float32)
        dy = np.zeros_like(dx)
        env = {"x": grid[..., 0] / (w - 1), "y": grid[..., 1] / (h - 1)}
        cameras = [
            integrate(dx, dy, dict(env, t=j / max(1, len(frames) - 1)))
            for j in range(len(frames))
        ]
    # One shared scale avoids pulsing due to per-frame clipping of the field.
    for gain in (1.0, 0.8, 0.6, 0.45, 0.3, 0.2, 0.125, 0.0625):
        result = []
        measures = []
        for img, v in zip(frames, flows, strict=True):
            d = v * (-gain / 128)
            for _ in range(7):
                d += cv.remap(
                    d, grid + d, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
                )
            mapping = grid + d
            lo, hi = area_bounds(mapping)
            if lo < 0.08 or hi > 10:
                break
            if pan:
                # Compose the two inverse maps, sample RGB once. Keep the intrinsic
                # field and its gain identical to the background-only ablation.
                camera = cameras[len(result)]
                mapping = camera + cv.remap(
                    d, camera, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
                )
                if area_bounds(mapping)[0] <= 0:
                    raise ValueError("Combined scenery and camera map folds")
            size = np.hypot(d[..., 0], d[..., 1]) * (416 / w)
            measures.append((lo, hi, float(size.max()), float((size >= 2).mean())))
            result.append(sample(img, mapping))
        else:
            if stats is not None:
                low, high, peak, coverage = zip(*measures, strict=True)
                stats.update(
                    gain=gain,
                    min_det=min(low),
                    max_det=max(high),
                    peak_px416=max(peak),
                    fraction_ge_2px416=max(coverage),
                )
                if pan:
                    stats["pan_px416"] = pan
            return np.stack(result)
    raise ValueError("Extreme scenery distortion even after reducing velocity")
