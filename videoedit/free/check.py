"""One GPU contract check, using an existing unmodified same-seed run."""

import sys
from pathlib import Path

import numpy as np
import torch

from ..adapters.wan import Wan
from ..director.session import Session, put, read


def main(ref, root):
    raw = read(ref / "task.json")
    w = Wan(raw["prompt"])
    v = Session(root, {k: raw[k] for k in ["prompt", "seed", "fps", "blocks"]}, w)
    v.render("original", 3)

    def rgb(b, s, x, z):
        if b != 2:
            return None
        x[:, 170:295, 305:535, 1] = 140
        return x

    def latent(b, s, x, z):
        if b != 2:
            return None
        z[:, :, 20:35, 32:57] += 0.25
        return z

    v.render("one", 3, "original", 2, rgb, (2,))
    v.render("two", 3, "original", 2, latent, (4,))
    v.render("rewind", 3, "two", 2, lambda b, s, x, z: x if s < 3 else z)
    for b in [1, 2, 3]:
        p = v._path("original", b)
        assert torch.equal(w.load(p), w.load(ref / p.name))
        assert all(
            f.read_bytes() == (ref / p.name / "frames" / f.name).read_bytes()
            for f in (p / "frames").iterdir()
        )
        assert np.array_equal(v.rgb("rewind", b), v.rgb("original", b))
        assert np.array_equal(v.latent("rewind", b), v.latent("original", b))
    for arm in ["one", "two"]:
        change = read(v._path(arm, 2) / "trace.json")
        next_trace = read(v._path(arm, 3) / "trace.json")
        assert change["edits"][0]["rgb_mae"] > 0
        assert next_trace["history"][-1] == change["latent"]
        assert not next_trace["edits"]
        assert (
            next_trace["latent"]
            != read(v._path("original", 3) / "trace.json")["latent"]
        )
        assert change["latent"] != read(v._path("original", 2) / "trace.json")["latent"]
    put(root / "ok.json", {"replay": True, "history": True, "raw": True})
    print("contract OK")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
