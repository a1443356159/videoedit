"""Per-frame diagnostics on a fixed paired intervention window. Never a release score."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from videoedit.feedback import paths
from videoedit.media import write_streams
from videoedit.subject import masks


def details(im, soft):
    mask = (soft > 0.55).astype("uint8")
    x, y, w, h = cv2.boundingRect(mask)
    if w < 32 or h < 24:
        return {}
    inside = cv2.erode(mask, np.ones((7, 7), "uint8")) > 0
    if not inside.any():
        return {}
    luma = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype("float32")
    hp = luma - cv2.GaussianBlur(luma, (0, 0), 1.4)
    sat = np.ptp(im, axis=-1)
    return {
        "left": x,
        "right": im.shape[1] - w - x,
        "bottom": im.shape[0] - h - y,
        "top": y,
        "width": w,
        "height": h,
        "texture": np.abs(hp[inside]).mean(),
        "saturation": sat[inside].mean(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("arms", nargs="+")
    cli.add_argument("--keys", nargs="+")
    cli.add_argument("--future", type=int, default=4)
    cli.add_argument("--movies", action="store_true")
    cli.add_argument("--metrics", action="store_true")
    a = cli.parse_args()
    p = a.root
    cv2.setNumThreads(1)
    cases = json.loads((p / "cases.json").read_text())
    (p / "measure").mkdir(exist_ok=True)
    (p / "clips").mkdir(exist_ok=True)
    for k in a.keys or list(cases):
        src, b, _, ctrl, _ = cases[k]
        task = json.loads((Path(src) / "task.json").read_text())
        for arm in a.arms:
            root = Path(ctrl) if arm == "off" else p / arm / k
            pair = f"{k}-{arm}"
            if arm != "off":
                d = json.loads((root / "done.json").read_text())
                if (
                    d["source"] != src
                    or d["plan"]["start"] != b
                    or d["plan"]["timeline"][0]["seed"] != task["seed"]
                ):
                    raise ValueError("Unpaired render")
            clip = p / "clips" / (pair + ".mp4")
            stats = p / "measure" / (pair + ".csv")
            sequence = [f for j in range(b, b + a.future + 1) for f in paths(root, j)]
            if len(sequence) != 12 * (a.future + 1):
                raise ValueError("Incomplete regular blocks")
            if a.movies and not clip.exists():
                write_streams([sequence], clip, task.get("fps", 16), None)
            if a.metrics and not stats.exists():
                frames = np.stack([cv2.imread(str(f))[:, :, ::-1] for f in sequence])
                foreground = masks(frames, task["director_category"])
                rows = []
                for j, (im, soft) in enumerate(zip(frames, foreground, strict=True)):
                    rows.append(
                        dict(
                            key=k,
                            arm=arm,
                            block=b + j // 12,
                            frame=j + 1,
                            **details(im, soft),
                        )
                    )
                with stats.with_suffix(".tmp").open("w", newline="") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=[
                            "key",
                            "arm",
                            "block",
                            "frame",
                            "left",
                            "right",
                            "bottom",
                            "top",
                            "width",
                            "height",
                            "texture",
                            "saturation",
                        ],
                    )
                    w.writeheader()
                    w.writerows(rows)
                stats.with_suffix(".tmp").replace(stats)
            print(pair, flush=True)


if __name__ == "__main__":
    main()
