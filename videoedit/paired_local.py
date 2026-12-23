"""Secondary diagnostics: lower-body colour, contact with the frame, seam discontinuity."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from .paired_audit import write_csv


def band(im, mask):
    x, y, w, h = cv.boundingRect((mask > 160).astype("uint8"))
    if w < 64 or h < 32:
        return None
    # Include the underside and limbs. No anatomical keypoints assumed.
    sub = np.s_[y + int(0.55 * h) : y + int(0.93 * h), x : x + w]
    good = cv.erode(mask[sub], np.ones((7, 7), "uint8")) > 190
    if good.sum() < 180:
        return None
    lab = cv.cvtColor(im[sub][good].reshape(-1, 1, 3), cv.COLOR_RGB2Lab)[:, 0].astype("float32")
    return np.percentile(lab, [10, 50, 90], axis=0)


def audit(folder):
    with (folder / "frames.csv").open() as f:
        rows = list(csv.DictReader(f))

    def values(name, first=33, cut=None):
        return [
            float(r[name])
            for r in rows
            if int(r["b"]) >= first and r[name] and (cut is None or (r["j"] == "1") == cut)
        ]

    def q(data, frac=0.5):
        return float(np.quantile(data, frac)) if len(data) else ""

    bands = {}
    for b in [*range(2, 6), *range(33, 41)]:
        a = np.load(folder / f"b{b:04}.npy", mmap_mode="r")
        m = np.load(folder / f"b{b:04}m.npy", mmap_mode="r")
        bands[b] = [z for x, mask in zip(a, m, strict=True) if (z := band(x, mask)) is not None]
    ref = [x for b in range(2, 6) for x in bands[b]]
    late = [x for b in range(33, 41) for x in bands[b]]
    result = {
        "scene": folder.parents[1].name,
        "seed": folder.parent.name,
        "method": folder.name,
        "early_lower_n": len(ref),
        "late_lower_n": len(late),
        "late_edge_n": int(sum(values("edge"))),
        "seam_jump90": q(values("jump", 6, True), 0.9),
        "interior_jump90": q(values("jump", 6, False), 0.9),
    }
    if len(ref) >= 24 and late:
        change = np.stack(late) - np.median(ref, axis=0)
        result["lower_chroma"] = q(np.linalg.norm(change[..., 1:], axis=-1).mean(1))
        result["lower_light"] = q(np.abs(change[..., 0]).mean(1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    result = [audit(path.parent) for path in sorted(args.root.glob("*/*/*/frames.csv"))]
    write_csv(args.out, result)
    print("Audited", len(result), "rollouts")


if __name__ == "__main__":
    main()
