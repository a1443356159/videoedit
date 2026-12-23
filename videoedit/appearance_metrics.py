"""Measure colour, spatial detail and matched chroma change on lossless decoded RGB blocks."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np


def regions(prob, threshold=0.5):
    mask = prob >= threshold
    y, x = np.nonzero(mask)
    if len(x) < 300:
        return {}
    y0, y1 = y.min(), y.max()
    x0, x1 = x.min(), x.max()
    row, col = np.ogrid[: prob.shape[0], : prob.shape[1]]
    v = (row - y0) / max(1, y1 - y0)
    u = (col - x0) / max(1, x1 - x0)
    dist = cv.distanceTransform(mask.astype("uint8"), cv.DIST_L2, 5)
    lower = mask & (v >= 0.65)
    core = (dist > 12) & (v > 0.20) & (v < 0.57) & (u > 0.32) & (u < 0.71)
    return {"lower": lower, "inner": lower & (dist > 6), "core": core}


def blur(img, s):
    return cv.GaussianBlur(img, (0, 0), s)


def detail(y):
    g0, g1, g2, g3 = (blur(y, s) for s in (0.7, 1.5, 3.0, 6.0))
    return g0 - g1, g1 - g2, g2 - g3


def stats(rgb, lab, bands, region):
    light, a, b = lab[region].T
    c = np.hypot(a, b)
    hue = np.degrees(np.arctan2(b, a))
    fine, medium, coarse = (np.abs(b[region]) for b in bands)
    p = rgb[region]
    return {
        "pixels": len(c),
        "L50": np.median(light),
        "a50": np.median(a),
        "b50": np.median(b),
        "C90": np.percentile(c, 90),
        "green": 100 * np.mean((a < -5) & (b > 12)),
        "yellowgreen": 100 * np.mean((c > 45) & (hue > 80) & (hue < 150)),
        "floorB": 100 * np.mean(p[:, 2] <= 3),
        "clip": 100 * np.mean(((p <= 3) | (p >= 252)).any(1)),
        "fine50": np.median(fine),
        "fine95": np.percentile(fine, 95),
        "fine_rms": np.mean(fine**2) ** 0.5,
        "fine_spread": (np.mean(fine) ** 2) / (np.mean(fine**2) + 1.0e-6),
        "medium50": np.median(medium),
        "coarse50": np.median(coarse),
        "fine_over_medium": np.median(fine) / max(0.001, np.median(medium)),
    }


def chroma_jump(prev, current, flow):
    # Sample half-resolution flow with a forward/backward check. Exclude lost support.
    g0, a0, m0 = prev
    g1, a1, m1 = current
    f = flow.calc(g0, g1, None)
    r = flow.calc(g1, g0, None)
    y, x = np.indices(g0.shape, dtype="float32")

    def warp(v):
        return cv.remap(v, x + f[..., 0], y + f[..., 1], cv.INTER_LINEAR)

    ok = (np.linalg.norm(f + warp(r), axis=-1) < 1.5) & m0 & (warp(m1.astype("float32")) > 0.8)
    if ok.sum() < 60:
        return np.nan, 0.0
    return float(np.median(np.linalg.norm(a0[ok] - warp(a1)[ok], axis=1))), ok.sum() / max(
        1, m0.sum()
    )


def measure(root, name, threshold=0.5, flow_check=True):
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST) if flow_check else None
    prev = None
    for p in sorted((root / (name + "_rgb")).glob("b????.npy")):
        images = np.load(p)
        masks = np.load(root / (name + "_m") / p.name)
        for j, (img, m) in enumerate(zip(images, masks, strict=True)):
            rois = regions(m / 255.0, threshold)
            if not rois:
                prev = None
                continue
            lab = cv.cvtColor(img.astype("float32") / 255.0, cv.COLOR_RGB2LAB)
            gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
            h, w = m.shape
            current = (
                cv.resize(gray, (w // 2, h // 2), interpolation=cv.INTER_AREA),
                lab[::2, ::2, 1:].copy(),
                rois["lower"][::2, ::2],
            )
            jump, coverage = (
                chroma_jump(prev, current, flow)
                if flow is not None and prev is not None
                else (np.nan, 0.0)
            )
            prev = current
            bands = detail(img.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722]))
            for region, sel in rois.items():
                if sel.sum() < 120:
                    continue
                record = stats(img, lab, bands, sel)
                if region == "lower":
                    record.update(jump=jump, coverage=coverage)
                yield dict(
                    run=name,
                    block=int(p.stem[1:]),
                    frame=j + 1,
                    region=region,
                    **{k: round(float(x), 5) for k, x in record.items()},
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-flow", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    for name in args.names:
        path = args.root / f"{name}-{args.threshold:g}.csv"
        records = iter(measure(args.root, name, args.threshold, not args.no_flow))
        first = next(records, None)
        if first is None:
            raise ValueError(f"No measurable subject in {name}")
        with path.open("x", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(dict.fromkeys([*first, "jump", "coverage"])))
            w.writeheader()
            w.writerow(first)
            w.writerows(records)
        print(path, flush=True)
