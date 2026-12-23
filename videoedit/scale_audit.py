"""Rescale a segmented subject to a common span for a second texture audit."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from .appearance_metrics import blur, detail, regions
from .coat import frame_coords


def canonical(im, m, span=160):
    coords = frame_coords(m)
    core = regions(m).get("core")
    if coords is None or core is None or core.sum() < 120:
        return {}
    _, width, _, _ = coords
    yy, xx = np.nonzero(m > 0.5)
    border = bool(
        xx.min() <= 2 or yy.min() <= 2 or xx.max() >= m.shape[1] - 3 or yy.max() >= m.shape[0] - 3
    )
    zoom = span / width
    if zoom > 3:
        return {}
    y0, x0 = np.maximum([0, 0], np.min(np.argwhere(core), axis=0) - 48)
    y1, x1 = np.max(np.argwhere(core), axis=0) + 49
    y = im[y0:y1, x0:x1].astype("float32") @ np.float32([0.2126, 0.7152, 0.0722])
    y = cv.resize(
        y, None, fx=zoom, fy=zoom, interpolation=cv.INTER_AREA if zoom < 1 else cv.INTER_LINEAR
    )
    sel = (
        cv.resize(
            core[y0:y1, x0:x1].astype("uint8"),
            (y.shape[1], y.shape[0]),
            interpolation=cv.INTER_NEAREST,
        )
        > 0
    )
    if sel.sum() < 50:
        return {}
    fine, medium, _ = detail(y)
    f = np.abs(fine[sel])
    mid = np.abs(medium[sel])
    local_mean = blur(y, 7.0)[sel]
    return {
        "span": width,
        "edge": int(border),
        "area": 100 * len(xx) / m.size,
        "canon_fine": np.median(f),
        "canon_mid": np.median(mid),
        "canon_contrast": np.median(f / (local_mean + 10.0)),
        "canon_spread": f.mean() ** 2 / (np.mean(f**2) + 1e-6),
        "canon_smooth": 100
        * np.mean((blur(fine**2, 4)[sel] < 1.25**2) & (blur(medium**2, 4)[sel] < 1.8**2)),
    }


def rows(root, name):
    for p in sorted((root / (name + "_rgb")).glob("b????.npy")):
        block = int(p.stem[1:])
        prob = np.load(root / (name + "_m") / p.name)
        for j, (im, m) in enumerate(zip(np.load(p), prob, strict=True), 1):
            yield {"block": block, "frame": j, **canonical(im, m.astype("float32") / 255)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    cv.setNumThreads(1)
    for name in args.names:
        data = list(rows(args.root, name))
        if len(data) != 477:
            raise ValueError("Incomplete rollout, expected 477 frames")
        with (args.root / (name + "-scale.csv")).open("x", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in data for k in row))
            )
            writer.writeheader()
            writer.writerows(data)
        print(name, len(data), flush=True)
