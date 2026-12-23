"""Independent temporal and spatial diagnostics on a pre-codec RGB sequence."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from .appearance_metrics import blur, detail, regions


def local_coherence(band):
    """Structure tensor anisotropy, 0 isotropic, 1 dominated by one direction."""
    dx = cv.Sobel(band, cv.CV_32F, 1, 0, scale=0.125)
    dy = cv.Sobel(band, cv.CV_32F, 0, 1, scale=0.125)
    xx, xy, yy = [blur(v, 3) for v in (dx * dx, dx * dy, dy * dy)]
    return np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-6)


def match(previous, current, flow):
    # Estimate displacements on a smoothed image. Score the untouched, signed band.
    g0, m0, a = previous
    g1, m1, b = current
    f = flow.calc(g0, g1, None)
    r = flow.calc(g1, g0, None)
    y, x = np.indices(g0.shape, dtype="float32")

    def warp(v):
        return cv.remap(v, x + f[..., 0], y + f[..., 1], cv.INTER_LINEAR)

    ok = m0 & (warp(m1.astype("float32")) > 0.8) & (np.linalg.norm(f + warp(r), axis=-1) < 1.5)
    if ok.sum() < 120:
        return np.nan, 0.0
    p = a[ok]
    q = warp(b)[ok]
    z = np.corrcoef(p, q)[0, 1] if min(p.std(), q.std()) > 1e-5 else np.nan
    return z, ok.sum() / m0.sum()


def audit(root, name):
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    prev = None
    for path in sorted((root / (name + "_rgb")).glob("b????.npy")):
        masks = np.load(root / (name + "_m") / path.name)
        for j, (im, mask) in enumerate(zip(np.load(path), masks, strict=True), 1):
            record = {
                "run": name,
                "block": int(path.stem[1:]),
                "frame": j,
                "valid": 0,
                "coherence": np.nan,
                "fine_corr": np.nan,
                "coverage": 0.0,
            }
            core = regions(mask / 255.0).get("core")
            if core is None or core.sum() < 120:
                prev = None
                yield record
                continue
            y = im.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722])
            fine = detail(y)[0]
            cur = (blur(y, 1.5).round().astype("uint8"), core, fine)
            record.update(valid=1, coherence=np.median(local_coherence(fine)[core]))
            if prev is not None:
                record["fine_corr"], record["coverage"] = match(prev, cur, flow)
            prev = cur
            yield record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    cv.setNumThreads(1)
    for name in args.names:
        with (args.root / (name + "-texture.csv")).open("x", newline="") as stream:
            records = iter(audit(args.root, name))
            first = next(records)
            writer = csv.DictWriter(stream, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(records)
