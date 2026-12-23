"""Estimate a soft foreground colour residual from previously committed RGB."""

import cv2 as cv
import numpy as np


def stats(rgb, alpha):
    valid = alpha > 200
    if np.count_nonzero(valid) < 1024 or ((valid.sum((1, 2)) > 256).sum() * 2 < len(rgb)):
        return None
    pix = rgb[valid].reshape(-1, 1, 3)
    return np.percentile(cv.cvtColor(pix, cv.COLOR_RGB2YCrCb)[:, 0], [5, 20, 50, 80, 95], axis=0)


def shifts(now, reference, p):
    gains = [p["light_gain"], p["color_gain"], p["color_gain"]]
    caps = [p["light_cap"], p["color_cap"], p["color_cap"]]
    lut = []
    for c in range(3):
        x, rev = np.unique(now[:, c], return_inverse=True)
        d = reference[:, c] - now[:, c]
        y = np.bincount(rev.ravel(), weights=d) / np.bincount(rev.ravel())
        shift = gains[c] * np.interp(np.arange(256), x, y)
        lut.append(np.clip(shift, -caps[c], caps[c]))
    return np.array(lut, np.float32)


def correct(im, mask, risk, lut, sigma):
    inside = np.clip((mask.astype(np.float32) - 130) / 110, 0, 1)
    weight = inside * risk
    if weight.max() < 0.05:
        return im
    lab = cv.cvtColor(im, cv.COLOR_RGB2YCrCb)
    shift = np.stack([lut[i, lab[..., i]] for i in range(3)], axis=2)
    blurred = cv.GaussianBlur(shift * inside[:, :, None], (0, 0), sigma)
    blurred /= np.maximum(cv.GaussianBlur(inside, (0, 0), sigma), 0.15)[:, :, None]
    # Apply just the inverse transform of the difference. No RGB round-trip in clear pixels.
    inverse = np.float32([[1, 1, 1], [1.403, -0.714, 0], [0, -0.344, 1.773]])
    return np.clip(np.rint(im + (blurred @ inverse) * weight[..., None]), 0, 255).astype(np.uint8)
