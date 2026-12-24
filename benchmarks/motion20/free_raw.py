"""Generate a matched unassisted control, including the continuation."""

import argparse
from pathlib import Path

from free_counterfactual import save_or_load

from videoedit.free.session import put, read
from videoedit.free.wan import Wan


def main(root, key):
    task = read(root / "expts" / key / "task.json")
    d = root / "controls" / key
    folder = d / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    if (d / "task.json").exists() and read(d / "task.json") != task:
        raise ValueError("Different control")
    put(d / "task.json", task)
    w = Wan(task["prompt"])
    w.restore([], task["seed"])
    end = task["blocks"] + task["audit"]
    for b in range(1, end + 1):
        save_or_load(w, folder / f"b{b:04}", b)
        print(key, b, flush=True)
    put(
        folder / "source.json",
        {"prompt": task["prompt"], "seed": task["seed"], "end": task["blocks"]},
    )
    put(folder / "done.json", {"end": end})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("key")
    a = p.parse_args()
    main(a.root, a.key)
