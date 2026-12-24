"""GPU isolation test. Same seed, identical no-edit trajectory with/without preview."""

import argparse
import gc
import json
from pathlib import Path

import torch

from videoedit.adapters.self_forcing import render


class Probe:
    history = "full"

    def __init__(self, count):
        self.count = count
        self.log = []

    def wants(self, b, step):
        return False

    def review(self, path, block):
        self.log.append({"forecast": {"preview": self.count if block == 1 else 0}})
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    prompt = (
        "A paper boat moves across a reflecting pond, with ripples trailing behind."
    )
    task = {"seed": 723, "blocks": 4, "prompt": prompt, "previews": []}
    branch = {
        "start": 1,
        "timeline": [{"first": 1, "last": 4, "prompt": prompt, "seed": 723}],
    }
    for count in (3, 0):
        task["experiment"] = {"continuity": True, "lookahead": count}
        render(task, branch, root / str(count), controller=Probe(count))
        gc.collect()
        torch.cuda.empty_cache()
    for b in range(1, 5):
        name = f"b{b:04}/latent.pt"
        a, c = [
            torch.load(root / d / name, map_location="cpu", weights_only=True)
            for d in ("3", "0")
        ]
        if not torch.equal(a, c):
            raise ValueError(f"Changed main trajectory B{b}")
        for f in (root / "3" / f"b{b:04}/frames").glob("*.jpg"):
            if f.read_bytes() != (root / "0" / f.relative_to(root / "3")).read_bytes():
                raise ValueError("Changed main decode")
    meta = json.loads((root / "3/b0001/future.json").read_text())
    assert meta["through"] == 4 and len(meta["rgb_sha256"]) == 3
    print("PASS: four exact latents and decodes")


if __name__ == "__main__":
    main()
