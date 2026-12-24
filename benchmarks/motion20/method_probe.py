"""Matched-noise GPU tests for intervention plumbing. Effects are not quality scores."""

import argparse
from pathlib import Path

import numpy as np
import torch

from videoedit.free.session import Session, put, read
from videoedit.free.wan import Wan


def main(raw, dest, at):
    task = read(raw / "task.json")
    w = Wan(task.get("prompt", task.get("goal")))
    task = {
        "prompt": task.get("prompt", task.get("goal")),
        "seed": task["seed"],
        "blocks": at + 1,
        "limit": 40,
        "fps": 16,
    }
    v = Session(dest / "data", task, w)
    prefix = [raw / f"b{i:04}" for i in range(1, at)]
    root = v.root / "prefix"
    root.mkdir()
    for p in prefix:
        (root / p.name).symlink_to(p.resolve(), target_is_directory=True)
    put(
        root / "branch.json",
        {"task": v._tag, "end": at - 1, "owners": ["prefix"] * len(prefix)},
    )
    seed_state = w.load(prefix[-1]).clone()
    donor = v.latent("prefix", at - 1)
    old = v.latent("prefix", 2)
    # An equal-position, bounded high-frequency perturbation for a KV sensitivity check.
    # No assumption that the two historical subjects are spatially registered.
    hi = old - np.roll(old, 1, axis=-1)
    mask = np.zeros((3, 30, 52), np.float32)
    mask[:, 8:22, 12:39] = 1
    roi = np.repeat(np.repeat(mask, 2, 1), 2, 2)
    altered = donor + np.clip(0.22 * hi, -0.3, 0.3) * roi[:, None]
    rgbmask = np.repeat(np.repeat(roi, 8, 1), 8, 2).repeat(4, 0)

    def branch(label, plan=None, hook=None):
        v.render(
            label,
            at + 1,
            "prefix",
            hook=hook,
            steps=(2,),
            history=lambda b, ids: plan if b == at else None,
        )
        assert torch.equal(seed_state, w.load(prefix[-1]))
        return [v.latent(label, i) for i in (at, at + 1)]

    ref = branch("untouched")
    for i, z in enumerate(ref):
        expected = w.load(raw / f"b{at + i:04}")[0].float().cpu().numpy()
        assert np.array_equal(expected, z), "Raw replay differs"

    def kv(z, a):
        return {"patch_kv": {"block": at - 1, "aligned": z, "weight": a}}

    def reread(a):
        return {"reread": {"ids": [1, 2, at - 1], "weight": a, "steps": (2, 3)}}

    out = {}
    for k, policy, f, change in [
        ("identity", kv(donor, mask), None, False),
        ("empty", kv(altered, 0), None, False),
        ("zero", reread(0), None, False),
        (
            "detail",
            None,
            lambda b, s, x, z: v.detail(x, rgbmask, 1.5) if b == at else None,
            True,
        ),
        ("reread", reread(roi * 0.45), None, True),
        ("kv", kv(altered, mask), None, True),
        ("replay", None, None, False),
    ]:
        got = branch(k, policy, f)
        diffs = [float(np.mean(np.abs(a - b))) for a, b in zip(got, ref, strict=True)]
        assert all((d > 0) == change for d in diffs), (k, diffs)
        out[k] = diffs
        put(dest / "progress.json", out)
    put(
        dest / "checked.json",
        {"latent_mae": out, "block": at, "prefix_unchanged": True},
    )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--at", type=int, default=10)
    args = p.parse_args()
    main(args.raw, args.dest, args.at)
