"""Side-profile silhouette motion, for an offline paired experiment only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from method_stride import ground_model, schedule

from videoedit.free.motion import trajectory


def landmarks(mask):
    """Two top edges of the back, lower projected extremities, and screen margins."""
    y, x = np.nonzero(mask > 0.5)
    if len(y) < 400:
        return [np.nan] * 6
    left, right = x.min(), x.max()
    p = (x - left) / (right - left + 1)
    top, bottom = np.percentile(y, [1, 99.9])

    def at(lo, hi, frac):
        z = y[(p > lo) & (p < hi)]
        return np.percentile(z, frac) if z.size > 20 else np.nan

    return [
        at(0.33, 0.48, 2),
        at(0.53, 0.66, 2),
        at(0.10, 0.54, 99.9),
        at(0.54, 1.0, 99.9),
        bottom - top,
        min(left, mask.shape[1] - right - 1),
    ]


def extract(path, infer):
    cap = cv.VideoCapture(str(path))
    if cap.get(5) != 16 or cap.get(7) != 381:
        raise ValueError("Check clip format")
    features = []
    batch = []
    for i in range(381):
        ok, im = cap.read()
        if not ok:
            raise ValueError("Truncated clip")
        batch.append(im[:, :, ::-1])
        if len(batch) == 16 or i == 380:
            features.extend(landmarks(m) for m in infer(np.stack(batch), "horse"))
            batch = []
    cap.release()
    return np.asarray(features)


def measure(features):
    # Remove slow camera and scale drift, avoiding any per-clip phase alignment.
    sample = features[21:]
    goals = ground_model(schedule(16, len(features))[21:], trajectory)
    valid = np.isfinite(sample).all(axis=1)
    if valid.sum() < len(sample) * 0.8:
        return {"observed": int(valid.sum())}
    data = np.stack(
        [
            np.interp(np.arange(len(sample)), np.flatnonzero(valid), x[valid])
            for x in sample.T
        ],
        axis=1,
    )
    height = np.median(data[:, 4])
    torso = (data[:, 0] + data[:, 1]) * 0.5
    series = np.column_stack([data[:, 2], data[:, 3], torso])
    moving = np.lib.stride_tricks.sliding_window_view(
        np.pad(series, ((18, 18), (0, 0)), mode="edge"), 37, axis=0
    )
    residual = (np.median(moving, axis=-1) - series)[valid]

    def corr(x, y):
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            return None
        return round(float(np.corrcoef(x, y)[0, 1]), 4)

    return {
        "observed": int(valid.sum()),
        "torso_range_pct": round(
            float(np.diff(np.percentile(residual[:, 2], [10, 90]))[0] * 100 / height), 3
        ),
        "phase_corr": [corr(residual[:, i], goals[valid, i]) for i in range(3)],
        "edge_frames": int(np.sum(data[valid, 5] < 4)),
    }


if __name__ == "__main__":
    from videoedit.subject import masks

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    root = args.manifest.parent
    for key, relative in json.loads(args.manifest.read_bytes()).items():
        if not key.replace("-", "").isalnum():
            raise ValueError("Expected plain label")
        path = root / relative
        output = root / (key + "-metrics.json")
        if not path.exists():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if output.exists() and json.loads(output.read_bytes())["sha256"] == digest:
            continue
        data = extract(path, masks)
        np.save(root / (key + "-features.npy"), data)
        result = dict(label=key, sha256=digest, **measure(data))
        output.write_text(json.dumps(result, allow_nan=False))
        print(result, flush=True)
