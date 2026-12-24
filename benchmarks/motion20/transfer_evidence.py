"""Read-only, held-out diagnostics. No edits or generation calls. Full runs only."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
from PIL import Image

from videoedit.continuity import survey
from videoedit.generation_protocol import read
from videoedit.observe import sheet


def examine(case, src, dest, spec):
    task = read(src / "task.json")
    receipt = read(src / "receipt.json")
    if (
        (task["seed"], task["prompt"], task["blocks"], task["fps"])
        != (case["seed"], case["prompt"], spec["blocks"], spec["fps"])
        or len(receipt["lengths"]) != task["blocks"]
        or receipt["branch"].get("id") != "baseline"
    ):
        raise ValueError("Expected full matched control")
    rows = []
    prefix, future, whole = [], [], []
    for b, count in enumerate(receipt["lengths"], 1):
        folder = src / f"b{b:04}"
        files = sorted((folder / "frames").glob("*.jpg"))
        if len(files) != count:
            raise ValueError(f"Wrong block length at {b}")
        frames = [cv.imread(str(f))[:, :, ::-1] for f in files]
        data = survey(frames)
        row = {"id": case["id"], "block": b, "count": count}
        row.update(zip(("light", "chroma", "detail"), data["appearance"], strict=True))
        for sector, entry in zip(
            ("left", "center", "right"), data["flow"], strict=True
        ):
            for key, val in zip(
                ("dx", "dy", "spread", "n"), entry or [None] * 4, strict=True
            ):
                row[sector + "_" + key] = val
        rows.append(row)

        def take(j, b=b, frames=frames):
            return f"B{b} F{j + 1}", Image.fromarray(frames[j]).resize(
                (352, 203), Image.Resampling.LANCZOS
            )

        if b <= 6:
            prefix.extend(take(j) for j in [0, count // 2, count - 1])
        elif b <= 10:
            future.extend(take(j) for j in [0, count // 3, 2 * count // 3, count - 1])
        whole.append(take(count - 1))
    for name, tiles in [("prefix", prefix), ("future", future), ("whole", whole)]:
        d = dest / name
        d.mkdir(parents=True, exist_ok=True)
        sheet(tiles, d / (case["id"] + ".jpg"))
    return rows


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("spec", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("roots", type=Path, nargs="+")
    args = a.parse_args()
    spec = read(args.spec)
    cv.setNumThreads(1)
    rows = []
    for case in spec["cases"]:
        paths = [
            r / case["id"]
            for r in args.roots
            if (r / case["id"] / "receipt.json").exists()
        ]
        if len(paths) != 1:
            raise ValueError(f"Need exactly one matched source for {case['id']}")
        rows.extend(examine(case, paths[0], args.dest, spec))
    with (args.dest / "survey.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
