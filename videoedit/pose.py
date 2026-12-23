"""A bounded pose prior for a rigid tracking shot, applied to a clean prediction."""

import math


def parameters(program, block):
    name, category, args = program.strip().split(":")
    ref, gain, dx, dy = args.split(",")
    ref, gain, dx, dy = int(ref), float(gain), float(dx), float(dy)
    if (
        name not in ("pose", "cabin")
        or category != "car"
        or not 1 <= ref < block
        or not 0 < gain <= 1
        or not all(math.isfinite(v) and abs(v) <= 24 for v in (dx, dy))
    ):
        raise ValueError("Expected pose:car:earlier_block,gain_in_(0,1],dx,dy")
    return ref, gain, dx, dy


def guide(rgb, soft, anchor, support, gain, dx, dy, *, cabin=False):
    """Align the reference to the forecast while damping aspect and framing drift.

    Use only a body prior. Preserve the current roadway, shadow and wheel motion.
    dx,dy are requested endpoint offsets in preview pixels.
    """
    import cv2 as cv
    import numpy as np

    from .field import boxes, coordinates, layers

    n, h, w, _ = rgb.shape
    if not (len(anchor) == len(support) and anchor.shape[1:] == rgb.shape[1:]):
        raise ValueError("Incompatible reference")
    prior, forecast = boxes(support), boxes(soft)
    result = rgb.copy()
    if cabin:
        x, y = np.meshgrid(
            np.linspace(0, 1, w, dtype=np.float32),
            np.linspace(0, 1, h, dtype=np.float32),
        )
        zero = np.zeros((h, w), np.float32)
    for j, (img, box) in enumerate(zip(rgb, forecast, strict=True)):
        t = j / max(1, n - 1)
        # Avoid replaying the full reference arc if it contains an earlier camera turn.
        i = len(prior) - 1 if cabin else round(t * (len(prior) - 1))
        if min((support[i] > 0.55).sum(), (soft[j] > 0.55).sum()) < 100:
            continue
        l, top, r, bottom = prior[i]
        a, b, c, d = box
        scale = np.clip((c - a) / max(r - l, 1), 0.78, 1.22)
        sh = np.clip((d - b) / max(bottom - top, 1), 0.78, 1.22)
        sy = 0.6 * sh + 0.4 * scale
        sx = 0.6 * scale + 0.4 * sh
        dest_x = (a + c) / 2 + (0 if cabin else t * dx * w / 416)
        dest_y = d + (0 if cabin else t * dy * w / 416)
        affine = np.array(
            [[sx, 0, dest_x - sx * (l + r) / 2], [0, sy, dest_y - sy * bottom]],
            np.float32,
        )
        ref = cv.warpAffine(anchor[i], affine, (w, h), flags=cv.INTER_CUBIC)
        alpha = cv.warpAffine(support[i].astype(np.float32), affine, (w, h))
        v = (np.arange(h)[:, None] - dest_y) / max(1, sy * (bottom - top)) + 1
        # Fade the prior over the lowest part of the body, retaining live contacts.
        ramp = np.clip((0.97 - v) / 0.24, 0, 1)
        if cabin:
            # Register in the current frame before moving the body and its shadow.
            # A profile does not safely transfer to a rear view. Fade with mismatch.
            shape = abs(
                math.log(
                    max(c - a, 1)
                    * max(bottom - top, 1)
                    / (max(d - b, 1) * max(r - l, 1))
                )
            )
            overlap = np.minimum(soft[j], alpha).sum() / max(
                1, np.maximum(soft[j], alpha).sum()
            )
            trust = np.clip((overlap - 0.40) / 0.33, 0, 1) * np.clip(
                (0.56 - shape) / 0.32, 0, 1
            )
            ramp = np.clip((0.68 - v) / 0.21, 0, 1)
            alpha *= trust * np.clip(soft[j] * 1.5, 0, 1)
        alpha = cv.GaussianBlur(alpha, (0, 0), max(1, w / 360))
        alpha = np.clip(alpha, 0, 1) * gain * (0.24 + 0.76 * t * (2 - t)) * ramp
        result[j] = np.rint(
            img + alpha[..., None] * (ref.astype(np.float32) - img)
        ).clip(0, 255)
        if cabin and (dx or dy):
            env = dict(x=x, y=y, t=t, **coordinates(box, x, y, h, w))
            result[j] = layers(
                result[j], soft[j], (zero + dx, zero + dy, zero, zero), env
            )
    return result
