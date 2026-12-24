"""Same-seed controls for a frozen prompt list. Independent of director outputs."""

import argparse
import gc
from pathlib import Path

from videoedit.generation_protocol import read
from videoedit.media import export
from videoedit.render import dispatch


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("ids", nargs="+")
    a = parser.parse_args()
    spec = read(a.spec)
    ids = {item["id"]: item for item in spec["cases"]}
    for name in a.ids:
        c = ids[name]
        root = a.out / name
        goal = c["prompt"]
        task = {
            "id": "control",
            "seed": c["seed"],
            "goal": goal,
            "prompt": goal,
            "blocks": spec["blocks"],
            "fps": spec["fps"],
            "previews": [],
        }
        if not (root / "receipt.json").exists():
            dispatch(task, root)
        if read(root / "task.json") != task:
            raise ValueError("Native control mismatch")
        movie = a.out / f"{name}.mp4"
        if not movie.exists():
            export([root], movie)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
