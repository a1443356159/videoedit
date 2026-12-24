"""Offline paired-effects audit. Outputs are never fed to the generator."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from free_review import anonymize, movie, panels

from videoedit.feedback import paths
from videoedit.free.session import put, read
from videoedit.media import write_streams


def delta(folder, ref):
    x, y = [
        np.load(Path(p) / "rgb.npy", allow_pickle=False, mmap_mode="r")
        for p in [folder, ref]
    ]
    if x.shape != y.shape:
        raise ValueError("Misaligned images")
    return round(float(np.abs(x.astype(np.int16) - y).mean()), 4)


def writeback(root, key):
    """RGB target fidelity on the actual selected history, before further updates."""
    report = read(root / "review" / key / "record.json")
    rows = []
    for tr in report["trace"]:
        b = tr["block"]
        folder = root / "controls" / key / "free" / f"b{b:04}"
        for edit in tr["edits"]:
            if edit["kind"] != "rgb":
                continue
            d = folder / f"s{edit['step']}"
            goal = np.load(d / "target.npy", allow_pickle=False).astype(np.float32)
            x = np.load(d / "before.npy", allow_pickle=False).astype(np.float32)
            y = np.load(d / "after.npy", allow_pickle=False).astype(np.float32)
            target = goal - x
            energy = (target**2).sum(dtype=np.float64)
            response = ((y - x) * target).sum(dtype=np.float64)
            changed = np.any(target != 0, axis=-1)
            residual = np.abs(goal - y)
            outside = residual.sum(axis=-1)[~changed].sum(dtype=np.float64)
            rows.append(
                {
                    "block": b,
                    "step": edit["step"],
                    "energy": int(energy),
                    "response": int(response),
                    "mae_before": round(float(np.abs(target).mean()), 5),
                    "mae_after": float(residual.mean(dtype=np.float64)),
                    "fraction_targeted": float(changed.mean()),
                    "mae_outside_full_scale": float(outside / residual.size),
                }
            )
    put(root / "review" / key / "writeback.json", rows)


def evidence(root, key):
    d = root / "controls" / key
    out = root / "review" / key
    report = read(out / "record.json")
    task = report["task"]
    last = task["blocks"]
    end = last + task["audit"]
    dest = root / "ablation" / key
    if (dest / "no-edits.json").is_file():
        put(out / "effects.json", [])
        return
    rows = []
    for r in read(dest / "pairs.json"):
        b = r["block"]
        a, no, an, non = (
            Path(r[k]) for k in ("with", "without", "next_with", "next_without")
        )
        tr, nt, tn, nn = [read(p / "trace.json") for p in (a, no, an, non)]
        if (
            tr["history"] != nt["history"]
            or tn["history"][:-1] != nn["history"][:-1]
            or tn["history"][-1] != tr["latent"]
            or nn["history"][-1] != nt["latent"]
            or nt["edits"]
            or tn["edits"]
            or nn["edits"]
            or not tr["edits"]
            or [s["block"] for s in (tr, nt, tn, nn)] != [b, b, b + 1, b + 1]
            or any(s["seed"] != task["seed"] for s in [tr, nt, tn, nn])
        ):
            raise ValueError("Incorrect counterfactual")
        rows.append({"block": b, "mae": delta(a, no), "next_mae": delta(an, non)})
    if [r["block"] for r in rows] != [
        t["block"] for t in report["trace"] if t["edits"]
    ]:
        raise ValueError("Unpaired action")
    put(out / "effects.json", rows)
    arms = {"raw": d / "raw", "first": dest / "first", "free": d / "free"}
    order = anonymize(arms, key, 60238)
    put(out / "plan_key.json", order)
    panels(arms, out, order, range(1, end + 1), "plan", n=2)
    movie(
        {"first": dest / "first", "free": d / "free"},
        out / "plan.mp4",
        task,
        range(1, end + 1),
        ("First edit only", "Free agent"),
    )
    print(key, len(rows), "edits", flush=True)


def gather(root, key, names, category, mode):
    d = root / "controls" / key
    task = read(d / "task.json")
    for name in names:
        src = root / "ablation" / key / "first" if name == "first" else d / name
        if name == "first" and (src.parent / "no-edits.json").exists():
            continue
        if mode == "stats":
            from response_measure import observe

            folder = root / "stats"
            folder.mkdir(exist_ok=True)
            p = folder / f"{key}-{name}.json"
            data = read(p) if p.is_file() else {}
            for b in range(1, 1 + task["blocks"] + task["audit"]):
                if str(b) not in data:
                    data[str(b)] = observe(src, b, category)
                    if b % 8 == 0:
                        put(p, data)
            put(p, data)
        if mode == "encode":
            folder = root / "movies"
            folder.mkdir(exist_ok=True)
            p = folder / f"{key}-{name}.mp4"
            if not p.exists():
                stream = (
                    f for b in range(1, 1 + task["blocks"]) for f in paths(src, b)
                )
                tmp = p.with_suffix(".work.mp4")
                write_streams([stream], tmp, task["fps"], None)
                tmp.replace(p)
        print(mode, key, name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("key")
    p.add_argument("mode", choices=["evidence", "stats", "encode", "writeback"])
    p.add_argument("names", nargs="*")
    p.add_argument("--category")
    a = p.parse_args()
    cv.setNumThreads(1)
    if a.mode == "writeback":
        writeback(a.root, a.key)
    elif a.mode == "evidence":
        evidence(a.root, a.key)
    else:
        if not a.names or (a.mode == "stats" and not a.category):
            p.error("Specify arms and a detector category for stats")
        gather(a.root, a.key, a.names, a.category, a.mode)
