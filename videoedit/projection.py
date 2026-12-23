"""Geometry and frequency projection for a second conditional read."""

import cv2 as cv
import numpy as np
from torch.nn.functional import avg_pool2d


def align(risk, old, new, size=(104, 60)):
    # Rectangular atlas provides an approximate correspondence only. Avoid uncertain masks.
    x, y, w, h = cv.boundingRect((old > 160).astype(np.uint8))
    a, b, c, d = cv.boundingRect((new > 160).astype(np.uint8))
    blank = np.zeros_like(risk)
    if min(w, h, c, d) < 32 or not (0.55 < c / w < 1.8 and 0.55 < d / h < 1.8):
        return cv.resize(blank, size)
    blank[b : b + d, a : a + c] = cv.resize(risk[y : y + h, x : x + w], (c, d))
    blank *= np.clip((new.astype("float32") - 130) / 120, 0, 1)
    return cv.resize(blank, size, interpolation=cv.INTER_AREA)


def fuse(clean, alternate, weight, static):
    # Preserve the dynamic part of the coarse field before masking.
    diff = alternate.float() - clean.float()
    low = avg_pool2d(diff[0], 5, stride=1, padding=2, count_include_pad=False)[None]
    material = diff - low + static * low.mean(1, keepdim=True)
    # Bound the influence of a different pose or a misplaced feature.
    rms = material.square().mean(2, keepdim=True).sqrt()
    correction = weight * material * (0.60 / rms.clamp_min(0.60))
    return (clean.float() + correction).to(clean.dtype)
