"""Measure visible motion and framing of a single subject on saved RGB frames."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from .appearance_metrics import detail, regions
from .generation_protocol import read
from .motion import motion
from .render import save
from .subject import masks


def frame_stats(frame, mask):
    y, x = np.nonzero(mask > 0.5)
    if len(y) < 300:
        return None
    h, w = mask.shape
    clearance = min(x.min() / w, y.min() / h, (w - 1 - x.max()) / w, (h - 1 - y.max()) / h)
    stats = {"edge": float(clearance), "area": float(len(y) / (h * w))}
    parts = regions(mask)
    lab = cv.cvtColor(frame.astype(np.float32) / 255, cv.COLOR_RGB2LAB)
    fine, medium, _ = detail(lab[:, :, 0])
    for region in ("core", "lower"):
        if parts[region].sum() < 120:
            continue
        sample = parts[region]
        l, a, b = lab[sample].T
        high = np.abs(fine[sample])
        stats[region] = [
            float(x)
            for x in (
                np.median(l),
                np.median(a),
                np.median(b),
                np.median(high),
                np.median(abs(medium[sample])),
                100 * np.mean(np.any((frame[sample] <= 3) | (frame[sample] >= 252), axis=1)),
                100 * np.mean((a < -5) & (b > 12)),
            )
        ]
    return stats


class MaterialTrace:
    """Read from accepted observations only. Each preview stage has its own scale."""

    def __init__(self):
        self.anchors = {}
        self.previous = {}

    @staticmethod
    def median(entries):
        result = {}
        for region in ("core", "lower"):
            rows = [r[region] for r in entries if r and region in r]
            if rows:
                result[region] = np.median(rows, axis=0).round(3).tolist()
        return result

    def measure(self, stage, rgb, soft):
        values = [frame_stats(x, m) for x, m in zip(rgb, soft, strict=True)]
        return {
            "stage": stage,
            "count": sum(r is not None for r in values),
            "current": self.median(values),
            "early": self.median(self.anchors.get(stage, [])),
            "previous": self.previous.get(stage, {}),
        }

    def commit(self, b, records):
        for stage, record in records.items():
            if b <= 3:
                self.anchors.setdefault(stage, []).append(record["current"])
            self.previous[stage] = record["current"]


def measure(run, category, *, contact=False):
    receipt = read(run / "receipt.json")
    blocks = []
    prev = None
    for b, n in enumerate(receipt["lengths"], 1):
        files = sorted((run / f"b{b:04}" / "frames").glob("*.jpg"))
        if len(files) != n:
            raise ValueError("Frame count mismatch")
        rgb = np.stack([cv.imread(str(f))[:, :, ::-1] for f in files])
        mask = masks(rgb, category)
        diag = motion(rgb, mask)
        if contact:
            from .contact import local_flow

            diag["local_flow"] = local_flow(rgb, mask)
        frames = [frame_stats(x, m) for x, m in zip(rgb, mask, strict=True)]
        small = np.stack(
            [
                cv.resize(
                    cv.cvtColor(x, cv.COLOR_RGB2GRAY), (208, 120), interpolation=cv.INTER_AREA
                )
                for x in rgb
            ]
        ).astype(np.float32)
        diag["within_mae"] = round(float(np.mean(abs(np.diff(small, axis=0)))), 3)
        diag["seam_mae"] = None if prev is None else round(float(np.mean(abs(small[0] - prev))), 3)
        prev = small[-1]
        blocks.append({"block": b, "motion": diag, "frames": frames})
    return blocks


def summarize(blocks):
    frames = [f for block in blocks for f in block["frames"]]
    known = [f for f in frames if f]
    margins = [f["edge"] for f in known]
    result = {
        "frames": len(frames),
        "detected": len(known),
        "near_edge": sum(x < 0.02 for x in margins),
        "touching": sum(x <= 0.0 for x in margins),
        "first_three_near": next(
            (
                i + 1
                for i in range(len(frames) - 2)
                if all(f and f["edge"] < 0.02 for f in frames[i : i + 3])
            ),
            None,
        ),
        "first_three_missing": next(
            (i + 1 for i in range(len(frames) - 2) if not any(frames[i : i + 3])), None
        ),
    }
    for name in ("edge", "area", "core", "lower"):
        vals = [f[name] for f in known if name in f]
        result[name] = np.median(vals, axis=0).round(4).tolist() if vals else None
    for name in ("within_mae", "seam_mae", "relative_xy"):
        vals = [b["motion"][name] for b in blocks if b["motion"].get(name) is not None]
        result[name] = np.median(vals, axis=0).round(3).tolist() if vals else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--contact", action="store_true", help="Include image-space flanking and base tracks"
    )
    p.add_argument("--category", choices=["dog", "horse", "car"])
    args = p.parse_args()
    cv.setNumThreads(1)
    category = args.category or read(args.run / "task.json")["director_category"]
    if category == "none":
        p.error("A known single-subject class is required")
    blocks = measure(args.run, category, contact=args.contact)
    save(
        args.output,
        {
            "category": category,
            "all": summarize(blocks),
            "early": summarize(blocks[:5]),
            "late": summarize(blocks[-5:]),
            "blocks": blocks,
        },
    )


if __name__ == "__main__":
    main()
