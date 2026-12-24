"""Post-hoc image-space measurements on the two annotated Motion20 bends only."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from videoedit.generation_protocol import digest, read
from videoedit.render import save


def load(folder, frame):
    img = cv.imread(str(folder / f"{frame:02}.jpg"))
    return cv.resize(img, (416, 240), interpolation=cv.INTER_AREA)


def measure(folder, case):
    # Fixed screen-space windows. Recheck them visually on any new trajectory.
    img = load(folder, 12)
    b, g, r = cv.split(img.astype(float))
    if case == "m09":
        match = (r - g > 10) & (g - b > 25) & (r > 148)
        x0, x1, y0, y1 = 315, 400, 112, 116
        crop = np.s_[10:65, 285:395]
    else:
        match = (r > 154) & (g > 154) & (b > 154)
        x0, x1, y0, y1 = 305, 362, 109, 113
        crop = np.s_[20:100, 373:410]
    rightmost = [
        int(np.flatnonzero(row)[-1]) + x0 for row in match[y0:y1, x0:x1] if row.any()
    ]
    if len(rightmost) < 3 or max(rightmost) >= x1 - 1:
        raise ValueError("Cannot identify the annotated bend")
    high = []
    for k in range(9, 13):
        patch = cv.cvtColor(load(folder, k)[crop], cv.COLOR_BGR2GRAY).astype(np.float32)
        high.append(float(np.mean(abs(patch - cv.GaussianBlur(patch, (0, 0), 1)))))
    stats = {
        "landmark_x": float(np.median(rightmost)),
        "forest_highpass": round(float(np.mean(high)), 4),
    }
    if case == "m09":
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        # Follow the bright near stripe in two visible intervals outside the tires.
        for tag, first, last in (("middle", 247, 299), ("ahead", 355, 410)):
            band = gray[140:206, first : last + 1]
            if np.median(band.max(axis=0)) < 160:
                raise ValueError("Check the near stripe manually")
            y = 140 + np.argmax(band, axis=0)
            stats[tag + "_slope"] = round(
                float(np.polyfit(np.arange(y.size), y, 1)[0]), 4
            )
            stats[tag + "_end_y"] = int(y[-1])
        stats["slope_gap"] = round(abs(stats["ahead_slope"] - stats["middle_slope"]), 4)
    return stats


def report(control, run, case):
    trial = read(run / "result.json")
    if (
        trial["control"] != digest(control / "probe.mp4")
        or (trial["seed"], trial["start"])
        != {"m09": (20272, 6), "m19": (20274, 5)}[case]
    ):
        raise ValueError("Expected a matched control")
    block = f"b{trial['start']:04}"
    return {
        key: measure(folder, case)
        for key, folder in {
            "preview": run / block / "step2",
            "draft": run / block / "draft2",
            "control": control / block / "frames",
            "final": run / block / "frames",
        }.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("m09", "m19"))
    p.add_argument("control", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    save(a.out, report(a.control, a.run, a.case))
