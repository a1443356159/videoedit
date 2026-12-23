"""Append strictly past measurements to an S3 evidence packet for a material-control policy."""

import argparse
import csv
import math
import statistics
from pathlib import Path

from .observe import observe


def packet(run, root, block, dest, category, mode="material"):
    import numpy as np
    from PIL import Image

    if block < 2 or (mode != "material" and block < 4):
        raise ValueError("Need history")
    if mode not in ("material", "history", "memory"):
        raise ValueError("Unknown agent type")
    observe(run, block, 3, dest, ready=False)
    by_block = {}
    with (root / (run.name + "-0.5.csv")).open() as f:
        for row in csv.DictReader(f):
            b = int(row["block"])
            if b >= block:
                break
            by_block.setdefault((b, row["region"]), []).append(row)
    with (dest / "past.tsv").open("w", encoding="utf8") as f:
        for roi, names in [
            ("lower", "L50 a50 b50 C90 green yellowgreen floorB jump coverage"),
            ("core", "L50 fine50 fine95 fine_rms fine_spread medium50 coarse50"),
        ]:
            print(roi, names, file=f)
            for b in range(1, block):
                rows = by_block.get((b, roi), [])
                if rows:
                    values = []
                    for k in names.split():
                        valid = [float(r[k]) for r in rows if math.isfinite(float(r[k]))]
                        values.append(round(statistics.median(valid), 3) if valid else "NA")
                    print(b, *values, file=f)
    for i in sorted({i for i in (3, 7, block - 1) if i < block}):
        frames = np.load(root / (run.name + "_rgb") / f"b{i:04}.npy")
        Image.fromarray(frames[min(5, len(frames) - 1)]).save(dest / f"B{i:02}.png")
    if mode != "material":
        for i in range(1, 4):
            frames = np.load(root / (run.name + "_rgb") / f"b{i:04}.npy")
            Image.fromarray(frames[min(4, len(frames) - 1)]).save(dest / f"ref{i}.png")
    prompt = (Path(__file__).parent / f"prompts/{mode}.md").read_text(encoding="utf8")
    (dest / "system.md").write_text(prompt.replace("{category}", category), encoding="utf8")
    (dest / "READY").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("block", type=int)
    p.add_argument("dest", type=Path)
    p.add_argument("category")
    p.add_argument("--mode", choices=("material", "history", "memory"), default="material")
    packet(**vars(p.parse_args()))
