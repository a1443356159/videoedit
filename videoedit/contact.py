"""Support-aware local motion observations. Proxies only, in image coordinates."""

import cv2 as cv
import numpy as np

from .motion import tracks


def local_flow(rgb, masks, *, strata=False):
    width = 416
    height = round(width * rgb.shape[1] / rgb.shape[2])
    size = width, height
    gray = [
        cv.cvtColor(cv.resize(x, size, interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY) for x in rgb
    ]
    values = {k: [] for k in ("body", "base", "left", "right")}
    if strata:
        values.update(upper=[], lower=[])
    y, x = np.ogrid[:height, :width]
    for i, mask in enumerate(masks[:-1]):
        inside = (cv.resize(mask.astype(np.float32), size) > 0.55).astype(np.uint8)
        yy, xx = np.nonzero(inside)
        if len(xx) < 100:
            continue
        l, r, top, bottom = xx.min(), xx.max(), yy.min(), yy.max()
        h = bottom - top
        fg = cv.erode(inside, np.ones((3, 3), np.uint8)).astype(bool)
        band = (y >= bottom - max(10, 0.20 * h)) & (y <= bottom + max(12, 0.25 * h))
        areas = {
            "body": fg & (y < bottom - 0.3 * h),
            "base": fg & (y >= bottom - 0.22 * h),
            "left": band & (x < l - 8) & (x >= l - 135),
            "right": band & (x > r + 8) & (x <= r + 135),
        }
        if strata:
            # Image bands, not depth labels. Exclude the narrow mask boundary.
            areas.update(
                upper=np.broadcast_to(y < top - 4, fg.shape),
                lower=np.broadcast_to(y > bottom + 4, fg.shape),
            )
        for name, region in areas.items():
            offsets = tracks(gray[i], gray[i + 1], region)
            if offsets is not None:
                values[name].append(np.median(offsets, axis=0))
    return {
        name: [
            *np.median(np.asarray(rows, dtype=float), axis=0).round(2).tolist(),
            len(rows),
        ]
        for name, rows in values.items()
        if len(rows) >= 3
    }


class LocalTrace:
    def __init__(self, *, strata=False):
        self.strata = strata
        self.early = []
        self.prior = {}

    def observe(self, rgb, masks):
        return {
            "current": local_flow(rgb, masks, strata=self.strata),
            "prior": self.prior,
            "early": self.early.copy(),
        }

    def commit(self, block, record):
        self.prior = record["current"]
        if block <= 2:
            self.early.append(self.prior)
