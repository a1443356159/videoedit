"""Continuous motion controls. No clip, category, diffusion step or block assumptions."""

import cv2
import numpy as np

from .methods import weights


def trajectory(times, keys, states, velocity=None):
    """Piecewise cubic Hermite curve with explicit or slope-limited tangents."""
    t = np.asarray(times, dtype=np.float64)
    x = np.asarray(keys, dtype=np.float64)
    y = np.asarray(states, dtype=np.float64)
    if (
        x.ndim != 1
        or len(x) < 2
        or not np.all(np.diff(x) > 0)
        or y.shape[:1] != x.shape
        or not all(np.isfinite(a).all() for a in (x, y, t))
    ):
        raise ValueError("Use increasing finite keys and one finite state per key")
    shape = t.shape + y.shape[1:]
    values = y.reshape(len(x), -1)
    if velocity is None:
        h = np.diff(x)[:, None]
        slope = np.diff(values, axis=0) / h
        a, b = slope[:-1], slope[1:]
        # Weighted harmonic mean. A reversal or a stationary interval has zero tangent.
        w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
        inner = np.divide(
            (w1 + w2) * a * b,
            w1 * b + w2 * a,
            out=np.zeros_like(a),
            where=a * b > 0,
        )
        v = np.vstack((slope[0], inner, slope[-1]))
    else:
        v = np.asarray(velocity, dtype=np.float64)
        if v.shape != y.shape or not np.isfinite(v).all():
            raise ValueError("Velocity must match the state array, in units per time")
        v = v.reshape(values.shape)
    q = t.ravel().clip(x[0], x[-1])
    i = (np.searchsorted(x, q, side="right") - 1).clip(0, len(x) - 2)
    dt = (x[i + 1] - x[i])[:, None]
    u = (q - x[i])[:, None] / dt
    z = values[i] + (values[i + 1] - values[i]) * u**2 * (3 - 2 * u)
    z += dt * u * (1 - u) * ((1 - u) * v[i] - u * v[i + 1])
    return z.reshape(shape)


def _inverse_map(h, w, src, dst):
    # Fit target-to-source displacements in normalized coordinates. Evaluate on a
    # sparse grid that also contains the image boundary, then upsample offsets.
    delta = src - dst
    yy, xx = np.indices((h, w), dtype=np.float32)
    xy = np.stack((xx, yy), axis=-1)
    if np.allclose(delta, delta[0], rtol=0, atol=1e-6):
        return xy + delta[0].astype(np.float32)
    size = max(h, w)
    p = dst / size
    affine = np.column_stack([np.ones(len(p)), p])
    if np.linalg.matrix_rank(affine) < 3 or len(np.unique(p, axis=0)) != len(p):
        raise ValueError("Use distinct, non-collinear target points or a translation")

    def kernel(grid):
        r2 = np.sum((grid[..., None, :] - p) ** 2, axis=-1)
        return r2 * np.log(np.maximum(r2, 1e-20))

    lhs = np.block([[kernel(p), affine], [affine.T, np.zeros((3, 3))]])
    coeff = np.linalg.solve(lhs, np.vstack((delta, np.zeros((3, 2)))))
    stride = max(1, size // 160)
    gy, gx = np.mgrid[0 : h + stride - 1 : stride, 0 : w + stride - 1 : stride]
    grid = np.stack((gx, gy), axis=-1) / size
    shift = kernel(grid) @ coeff[:-3] + grid @ coeff[-2:] + coeff[-3]
    return xy + cv2.remap(
        shift.astype(np.float32),
        xy / stride,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def deform(frame, mask, plate, src, dst):
    """Pose one premultiplied layer over a caller-supplied, disoccluded background."""
    image, bg = np.asarray(frame), np.asarray(plate)
    if (
        image.ndim != 3
        or image.shape[-1] != 3
        or image.shape != bg.shape
        or image.dtype != np.uint8
        or bg.dtype != np.uint8
    ):
        raise ValueError("Expected matching uint8 HWC RGB frame and clean plate")
    h, w = image.shape[:2]
    alpha = weights(mask, (h, w))[..., None]
    src, dst = (np.asarray(a, dtype=np.float64) for a in (src, dst))
    if (
        src.ndim != 2
        or not len(src)
        or src.shape[1] != 2
        or src.shape != dst.shape
        or not np.isfinite(src).all()
        or not np.isfinite(dst).all()
    ):
        raise ValueError("Use corresponding finite N x 2 (x, y) controls")
    xy = _inverse_map(h, w, src, dst)
    layer = np.concatenate((image * alpha, alpha), axis=-1)
    warped = cv2.remap(
        layer, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    result = warped[..., :3] + (1 - warped[..., 3:]) * bg
    return np.rint(result).clip(0, 255).astype(np.uint8)
