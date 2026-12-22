"""Replay decoded frames with bounded image-space edits. No temporal model."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from ..pixels import apply
from ..render import save


def read(folder):
    result = []
    for f in sorted((folder / "frames").glob("*.jpg")):
        with Image.open(f) as img:
            result.append(np.array(img.convert("RGB")))
    return np.stack(result)


def render(task, branch, out, parent):
    if parent is None or "seed" in branch or branch.get("directives"):
        raise ValueError("RGB needs an ingested parent and edits only")
    edits = {e["block"]: e["program"] for e in branch.get("edits", [])}
    for b in range(branch["start"], task["blocks"] + 1):
        p = Path(out) / f"b{b:04}"
        old = Path(parent) / p.name
        if b not in edits:
            shutil.copytree(old / "frames", p / "frames")
            continue
        history = [read(Path(out) / f"b{i:04}") for i in range(max(1, b - 2), b)]
        frames = read(old)
        changed = apply(edits[b], frames, history)
        if np.array_equal(frames, changed):
            raise ValueError("Empty edit")
        (p / "frames").mkdir(parents=True)
        for i, img in enumerate(changed, 1):
            Image.fromarray(img).save(p / "frames" / f"{i:05}.jpg", quality=96)
        save(
            p / "events.json",
            {
                "block": b,
                "step": 1,
                "rgb_mae": float(np.abs(frames.astype("float32") - changed).mean()),
            },
        )
