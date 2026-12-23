"""Complement material statistics with torso patch coverage and motion diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .appearance_metrics import blur, detail, regions


def read_motion(flow, prev, curr):
    old, core, leg = prev
    f = 2 * flow.calc(old, curr, None)
    if core.sum() < 100 or leg.sum() < 100:
        return {}
    center = np.median(f[core], axis=0)
    speed = np.linalg.norm(f[leg] - center, axis=-1)
    return {
        "relative_motion": np.percentile(speed, 75),
        "torso_speed": np.linalg.norm(center),
        "frame_change": cv.absdiff(old, curr).mean(),
    }


def audit(root, name):
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    prev = None
    for p in sorted((root / (name + "_rgb")).glob("b????.npy")):
        block = int(p.stem[1:])
        ev = root / name / p.stem / "events.json"
        events = json.loads(ev.read_text()) if ev.exists() else {}
        context = events.get(
            "context", sorted({1} | set(range(max(1, block - 5), block))) if block > 1 else []
        )
        masks = np.load(root / (name + "_m") / p.name)
        for j, (im, m) in enumerate(zip(np.load(p), masks, strict=True), 1):
            row = {
                "block": block,
                "frame": j,
                "keep": " ".join(map(str, context)),
                "removed_tokens": events.get("removed_tokens", 0),
                "edited": int(bool(events.get("edits"))),
            }
            roi = regions(m / 255)
            if not roi or min(roi[k].sum() for k in ("core", "lower")) < 120:
                prev = None
                yield row
                continue
            y = im.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722])
            mask = roi["core"]
            yy, xx = np.nonzero(mask)
            y0, y1 = max(0, yy.min() - 32), yy.max() + 33
            x0, x1 = max(0, xx.min() - 32), xx.max() + 33
            sel = mask[y0:y1, x0:x1]
            fine, mid, _ = detail(y[y0:y1, x0:x1])
            fine_rms = np.sqrt(blur(fine * fine, 4))[sel]
            mid_rms = np.sqrt(blur(mid * mid, 4))[sel]
            # Held-out scales and thresholds (not the loss used in the editing program).
            row.update(
                smooth=100 * np.mean((fine_rms < 1.25) & (mid_rms < 1.8)),
                contrast_p25=np.percentile(mid_rms, 25),
                contrast_p90=np.percentile(mid_rms, 90),
                hard=100 * np.mean(fine_rms > 10),
                width=xx.max() - xx.min(),
            )
            gray = (
                cv.resize(y, (y.shape[1] // 2, y.shape[0] // 2), interpolation=cv.INTER_AREA)
                .round()
                .astype("uint8")
            )
            if prev is not None:
                row.update(read_motion(flow, prev, gray))
            prev = (gray, mask[::2, ::2], roi["lower"][::2, ::2])
            yield row


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("names", nargs="+")
    q = a.parse_args()
    cv.setNumThreads(1)
    for name in q.names:
        rows = list(audit(q.root, name))
        if not rows:
            raise ValueError("No decoded frames")
        with (q.root / (name + "-audit.csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), flush=True)
