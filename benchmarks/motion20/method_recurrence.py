"""Estimate recurrence of an aligned silhouette, separate from instruction compliance."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from videoedit.subject import masks


def occupancy_gain(probabilities, latent_hw):
    """Reduce guidance on intermittently occupied pixels of a tracked shot.

    Inputs live in the current camera coordinates. If the subject moves across the
    frame the caller must align it first. This does not track contact points.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if (
        probabilities.ndim != 3
        or not probabilities.size
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ValueError("Expected THW probabilities in [0,1]")
    p = probabilities.mean(0)
    unit = min(p.shape) / 480
    radius = round(11 * unit)
    intermittent = 1 - np.exp(-7.5 * p * (1 - p))
    kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
    support = cv.GaussianBlur(cv.dilate(intermittent, kernel), (0, 0), 12 * unit)
    h, w = latent_hw
    return 1 - 0.97 * cv.resize(support, (w, h), interpolation=cv.INTER_AREA)


def normalize(prob, lower):
    y, x = np.where(prob > 0.5)
    if len(x) < 300:
        return np.full((112 - lower, 192), np.nan, np.float32)
    crop = prob[y.min() : y.max() + 1, x.min() : x.max() + 1]
    return cv.resize(crop, (192, 112), interpolation=cv.INTER_AREA)[lower:]


def correlation(rows, maximum=60):
    data = rows.reshape(len(rows), -1).astype(np.float32)
    valid = np.isfinite(data).all(axis=1)
    if valid.sum() < maximum + 4:
        raise ValueError("Insufficient detections for the lag range")
    data -= data[valid].mean(axis=0)
    norm = np.linalg.norm(data, axis=1)
    valid &= norm > 1e-6
    data[valid] /= norm[valid, None]
    if valid.sum() < maximum + 4:
        raise ValueError("Insufficient shape change for a normalized comparison")
    values = {}
    for lag in range(1, maximum + 1):
        support = valid[:-lag] & valid[lag:]
        if support.sum() < 24:
            continue
        values[lag] = float(
            (data[:-lag][support] * data[lag:][support]).sum(axis=1).mean()
        )
    return values


def measure(path, category, lower, start, lag):
    cap = cv.VideoCapture(str(path))
    if cap.get(5) != 16 or cap.get(7) != 381:
        raise ValueError("Expected a 381 frame, 16 fps video")
    shapes = []
    segments = []
    for i in range(381):
        ok, img = cap.read()
        if not ok:
            raise ValueError("Incomplete video")
        if i < start:
            continue
        shapes.append(img[:, :, ::-1])
        if len(shapes) == 24 or i == 380:
            batch = masks(np.stack(shapes), category)
            segments.extend(normalize(p, lower) for p in batch)
            shapes.clear()
    cap.release()
    series = np.stack(segments)
    corr = correlation(series)
    first = max((k for k in corr if 8 <= k <= 40), key=corr.get)
    return {
        "frames": len(series),
        "visible": int(np.isfinite(series[:, 0, 0]).sum()),
        "target_lag": lag,
        "at_target": corr[lag],
        "at_double": corr[2 * lag],
        "peak_8_40": first,
        "at_peak": corr[first],
        "correlations": corr,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("category")
    ap.add_argument("out", type=Path)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--start", type=int, default=10, help="First block, 1-based")
    ap.add_argument("--lag", type=int, default=24)
    ap.add_argument(
        "--lower",
        type=int,
        default=69,
        help="First retained row after normalization to height 112",
    )
    args = ap.parse_args()
    results = {}
    for f in args.videos:
        if f.stem in results:
            raise ValueError("Give each input a unique basename")
        start = max(0, 12 * (args.start - 1) - 3)
        results[f.stem] = measure(f, args.category, args.lower, start, args.lag)
        print(f.stem, results[f.stem]["at_target"], flush=True)
        args.out.write_text(
            json.dumps(results, indent=2, allow_nan=False), encoding="utf8"
        )
