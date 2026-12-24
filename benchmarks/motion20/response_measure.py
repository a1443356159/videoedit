"""Per-block image-plane measurements, shared by unmodified and edited branches."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from videoedit.contact import local_flow
from videoedit.feedback import paths
from videoedit.subject import masks
from videoedit.viewpoint import crop, median


def observe(root, block, category):
    if not category or category == "none":
        return {}
    frames = np.stack([cv.imread(str(f))[:, :, ::-1] for f in paths(root, block)])
    soft = masks(frames, category)
    shape, boxes, gaps = [], [], []
    for rgb, m in zip(frames, soft, strict=True):
        y, x = np.nonzero(m > 0.55)
        if len(x) < 100:
            gaps.append(None)
            continue
        h, w = m.shape
        l, t, r, b = int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)
        gaps.append(min(l, t, w - r, h - b))
        boxes.append(
            {
                "cx": (l + r) / 2 / w,
                "cy": (t + b) / 2 / h,
                "width": (r - l) / w,
                "height": (b - t) / h,
                "left": l / w,
                "right": 1 - r / w,
                "bottom": 1 - b / h,
                "top": t / h,
            }
        )
        roi = crop(rgb, m)
        if roi:
            shape.append(roi[2])
    features = median(boxes) if len(boxes) > len(frames) / 2 else {}
    if len(shape) > len(frames) / 2:
        features.update({k: v for k, v in median(shape).items() if k not in boxes[0]})
    flow = local_flow(frames, soft, strata=True)
    for k, (x, y, _) in flow.items():
        features[k + "X"], features[k + "Y"] = x, y
    return {
        "gaps": gaps,
        "visible": len(boxes),
        "complete": len(shape),
        "features": features,
    }


def measure(d, name, lo, hi):
    path = d / "output" / name
    task = json.loads((path / "task.json").read_text())
    cv.setNumThreads(1)
    out = d / "stats" / (name + ".json")
    rows = json.loads(out.read_text()) if out.exists() else {}
    for b in range(lo, hi + 1):
        if str(b) not in rows:
            rows[str(b)] = observe(path, b, task.get("director_category"))
    out.with_suffix(".tmp").write_text(json.dumps(rows, allow_nan=False))
    out.with_suffix(".tmp").replace(out)
    print(name, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--end", type=int, default=32)
    a = p.parse_args()
    for k in a.keys:
        measure(a.root, k, a.start, a.end)
