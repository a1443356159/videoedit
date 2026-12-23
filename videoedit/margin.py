"""Sensitivity to subject clearance. Use as an extra audit of framing, never as a gate."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from .paired_audit import write_csv


def clearance(mask):
    h, w = mask.shape
    a, b, c, d = cv.boundingRect((mask > 160).astype(np.uint8))
    return min(a / w, b / h, (w - c - a) / w, (h - d - b) / h) if c and d else -1.0


def audit(path):
    with (path / "frames.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if 6 <= int(r["b"]) <= 40]
    m = np.array(
        [
            clearance(mask)
            for b in range(6, 41)
            for mask in np.load(path / f"b{b:04}m.npy", mmap_mode="r")
        ]
    )
    assert len(rows) == len(m) == 420
    row = {"scene": path.parents[1].name, "seed": path.parent.name, "method": path.name}
    for key in ("pass", "framed"):
        raw = np.array([int(r[key]) for r in rows], bool)
        for pct in (0, 1, 2, 3):
            flags = raw & (m >= pct / 100)
            row[f"{key}_{pct}"] = float(flags.mean())
            row[f"end_{key}_{pct}"] = float(flags[-96:].mean())
            bad = flags.reshape(35, 12).sum(1) < 6
            row[f"alarm_{key}_{pct}"] = next(
                (i + 6 for i, x in enumerate(bad[:-1] & bad[1:]) if x), 41
            )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    rows = [
        audit(x.parent)
        for x in sorted(args.root.glob("*/*/*/frames.csv"))
        if x.parent.name != "early"
    ]
    write_csv(args.out, rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
