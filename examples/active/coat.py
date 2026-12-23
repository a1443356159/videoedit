"""Exploratory warm-region diagnostics for the beach example only.
Run on decoded frame folders before H.264 compression.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np


def measure(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise FileNotFoundError(path)
    rgb = cv2.resize(frame, (416, 240), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    r, g, b = rgb[60:156, 150:230].astype(np.float32).transpose(2, 0, 1)
    mask = (r > g + 12) & (g > b + 6) & (r > b + 28)
    if mask.sum() < 100:
        raise ValueError(f"Lost the warm region in {path}")
    gray = r * 0.2126 + g * 0.7152 + b * 0.0722
    return float(np.median(gray[mask])), float((b[mask] <= 3).mean() * 100)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(["run", "b", "luma", "bluefloor"])
    for folder in map(Path, sys.argv[1:]):
        for p in sorted(folder.glob("b[0-9][0-9][0-9][0-9]")):
            frames = [measure(f) for f in sorted((p / "frames").glob("*.jpg"))]
            if not frames:
                raise ValueError(f"Missing frames in {p}")
            writer.writerow([folder.name, int(p.name[1:]), *np.median(frames, axis=0).round(2)])
