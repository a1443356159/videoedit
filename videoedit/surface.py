"""Colour and spatial-detail adjustments in CIE L*a*b*, assuming D65 sRGB."""

import cv2 as cv
import numpy as np


def context(image, mask):
    yy, xx = np.nonzero(mask > 0.5)
    if len(xx) < 300:
        return None
    y, x = np.ogrid[: image.shape[0], : image.shape[1]]
    u = np.clip((x.astype("float32") - xx.min().item()) / max(1, np.ptp(xx).item()), 0, 1)
    v = np.clip((y.astype("float32") - yy.min().item()) / max(1, np.ptp(yy).item()), 0, 1)
    l, a, b = np.moveaxis(cv.cvtColor(image.astype("float32") / 255, cv.COLOR_RGB2LAB), 2, 0)
    return {"l": l, "a": a, "b": b, "u": u, "v": v, "c": np.hypot(a, b)}


def bounded_detail(l):
    """Increase weak, distributed detail. Suppress large edge/halo responses."""
    g1, g2, g3 = (cv.GaussianBlur(l, (0, 0), s) for s in (1.0, 2.5, 4.5))
    band = 0.55 * (l - g1) + (g1 - g2) + 0.35 * (g2 - g3)
    rms2 = cv.GaussianBlur(band * band, (0, 0), 2.0)
    return 4 * np.tanh(band / 4) / (1 + rms2 / 30.0)


def in_gamut(l, a, b):
    fy = (l + 16) / 116

    def inv(s):
        return np.where(s > 6 / 29, s * s * s, (s - 4 / 29) * (108 / 841))

    x = 0.95047 * inv(fy + a / 500)
    y = inv(fy)
    z = 1.08883 * inv(fy - b / 200)
    r = 3.24045 * x - 1.53714 * y - 0.49853 * z
    g = -0.96927 * x + 1.87601 * y + 0.04156 * z
    blue = 0.05564 * x - 0.20403 * y + 1.05723 * z
    return (np.minimum(np.minimum(r, g), blue) >= -1e-5) & (
        np.maximum(np.maximum(r, g), blue) <= 1.00001
    )


def compress(l, a, b):
    outside = ~in_gamut(l, a, b)
    if outside.any():
        ll, aa, bb = l[outside], a[outside], b[outside]
        lo = np.zeros_like(ll)
        hi = np.ones_like(ll)
        for _ in range(8):
            mid = (lo + hi) / 2
            ok = in_gamut(ll, aa * mid, bb * mid)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        a[outside] = aa * lo
        b[outside] = bb * lo
    return np.stack([l, a, b], axis=-1)


def correct(image, mask, ctx, fields):
    dl, da, db, boost = fields
    dl = np.clip(dl, -20, 20)
    if np.any(boost != 0):
        dl = dl + np.clip(boost, -0.6, 3) * bounded_detail(ctx["l"])
    alpha = cv.GaussianBlur(mask.astype("float32"), (0, 0), 2.0)
    alpha = np.clip((alpha - 0.04) / 0.84, 0, 1)
    active = (alpha > 0.001) & ((np.abs(dl) + np.abs(da) + np.abs(db)) > 0.001)
    if not active.any():
        return image.copy()
    w = alpha[active]
    l = np.clip(ctx["l"][active] + dl[active] * w, 0, 100)
    a = ctx["a"][active] + np.clip(da[active], -35, 35) * w
    b = ctx["b"][active] + np.clip(db[active], -35, 35) * w
    lab = compress(l, a, b).astype("float32")
    rgb = cv.cvtColor(lab.reshape(-1, 1, 3), cv.COLOR_LAB2RGB).reshape(-1, 3)
    out = image.copy()
    out[active] = np.rint(np.clip(rgb, 0, 1) * 255).astype("uint8")
    return out


def feedback(frames, masks):
    """Block medians from committed history. No subject colour threshold is used to select pixels."""
    from .appearance_metrics import detail, regions

    measurements = []
    for im, mask in zip(frames, masks, strict=True):
        selected = regions(mask)
        if not selected or min(selected[k].sum() for k in ("core", "lower")) < 120:
            continue
        core = selected["core"]
        leg = selected["lower"]
        lab = cv.cvtColor(im.astype("float32") / 255, cv.COLOR_RGB2LAB)
        light = lab[..., 0][core]
        a, b = lab[leg, 1], lab[leg, 2]
        fine = np.abs(detail(im.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722]))[0][core])
        measurements.append(
            [
                np.median(fine),
                np.percentile(fine, 95),
                fine.mean() ** 2 / (np.mean(fine**2) + 1.0e-6),
                np.median(light),
                np.median(a),
                np.percentile(np.hypot(a, b), 90),
                100 * np.mean((a < -5) & (b > 12)),
            ]
        )
    if not measurements:
        raise ValueError("No visible reference for material feedback")
    keys = ("fmed", "fhigh", "spread", "shade", "legred", "legc", "bad")
    return dict(zip(keys, map(float, np.median(measurements, axis=0)), strict=True))
