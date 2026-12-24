"""Sealed no-intervention continuation of same-prompt branches, using original latents."""

import argparse
from pathlib import Path

from videoedit.free.session import put, read


def append(root, rows):
    from videoedit.free.wan import Wan

    net = None
    prompt = None
    for name in rows:
        d = root / name
        task = read(d / "task.json")
        if net is None or prompt != task["prompt"]:
            prompt = task["prompt"]
            if net is not None:
                del net
            net = Wan(prompt)
        for folder in sorted(d.iterdir()):
            if not folder.is_dir() or not (folder / "source.json").exists():
                continue
            data = read(folder / "source.json")
            if data["prompt"] != prompt or data["seed"] != task["seed"]:
                raise ValueError("Unpaired source")
            lo = data["end"] + 1
            end = data["end"] + task["audit"]
            if (folder / "done.json").exists():
                continue
            while lo <= end and (folder / f"b{lo:04}/trace.json").exists():
                lo += 1
            net.restore([folder / f"b{b:04}" for b in range(1, lo)], task["seed"])
            for b in range(lo, end + 1):
                p = folder / f"b{b:04}"
                p.mkdir(exist_ok=True)
                net.block(p, b, None, ())
                print(name, folder.name, b, flush=True)
            put(folder / "done.json", {"end": end})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    append(args.root, args.names)
