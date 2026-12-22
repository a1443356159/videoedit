"""Full-rate diagnostics. A screen-space cue cannot establish world-space physics."""

import json
from pathlib import Path

from .media import ordered
from .render import load


def audit(run, width=256):
    import numpy as np
    from PIL import Image

    record = json.loads(load(Path(run) / "receipt.json"))
    lengths = record["lengths"]
    frames = ordered(run, lengths)
    prev, differences, changes = None, [], []
    duplicates = longest = current = 0
    absolute = 0
    for b, n in enumerate(lengths, 1):
        for f in range(1, n + 1):
            absolute += 1
            with Image.open(next(frames)) as im:
                gray = im.convert("L").resize((width, max(1, round(width * im.height / im.width))))
                values = np.asarray(gray, dtype="int16")
            if prev is not None:
                delta = np.abs(values - prev)
                d = float(delta.mean())
                duplicates += int(d == 0)
                current = current + 1 if d < 1.0 else 0
                longest = max(current, longest)
                differences.append(d)
                changes.append(
                    {"block": b, "frame": f, "absolute": absolute, "gray_mae": round(d, 3)}
                )
            prev = values

    def median(group):
        return round(float(np.median(group)), 3) if group else None

    return {
        "frames": absolute,
        "seconds": absolute / record["task"]["fps"],
        "width": width,
        "unchanged_transitions": duplicates,
        "longest_low_change_streak": longest,
        "median_gray_mae": median(differences),
        "median_seam_mae": median([d for d, c in zip(differences, changes) if c["frame"] == 1]),
        "largest_changes": sorted(changes, key=lambda c: c["gray_mae"], reverse=True)[:5],
    }
