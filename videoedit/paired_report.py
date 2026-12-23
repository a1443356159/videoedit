"""Collect all arms, including failures. The first persistent alarm is a proxy."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

import numpy as np

from .paired_audit import write_csv


def match(path, full, first):
    """Compare poses to the untreated trajectory only where both subjects are seen."""
    with (path / "frames.csv").open() as f, (full / "frames.csv").open() as g:
        pairs = [
            (a, b)
            for a, b in zip(csv.DictReader(f), csv.DictReader(g), strict=True)
            if int(a["b"]) >= 6 and a.get("area") and b.get("area")
        ]

    def diff(k, a, b):
        return float(a[k]) - float(b[k])

    def movement(a, b):
        return np.hypot(diff("cx", a, b), diff("cy", a, b))

    def average(x):
        return float(np.mean(x)) if x else ""

    if path != full:
        for b in range(6, first or 41):
            key = f"b{b:04}.npy"
            if (path / key).read_bytes() != (full / key).read_bytes():
                raise ValueError(f"Trajectory diverged before first intervention {path} {key}")
    return {
        "shared_frames": len(pairs),
        "center_error": average([movement(a, b) for a, b in pairs]),
        "area_error": average([abs(np.log(float(a["area"]) / float(b["area"]))) for a, b in pairs]),
        "direction_error": average(
            [
                float(a["flow"]) * float(b["flow"]) < 0
                for a, b in pairs
                if a.get("flow") and b.get("flow")
            ]
        ),
    }


def digest(folder, n=5):
    h = hashlib.sha256()
    for b in range(1, n + 1):
        h.update((folder / f"b{b:04}.npy").read_bytes())
    return h.hexdigest()


def collect(path):
    with (path / "frames.csv").open() as f:
        data = [{k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)]
    if len(data) != 477 or [(r["b"], r["j"]) for r in data] != [
        (b, j) for b in range(1, 41) for j in range(1, 10 if b == 1 else 13)
    ]:
        raise ValueError(path)
    meta = [json.loads((path / f"b{b:04}.json").read_text()) for b in range(1, 41)]
    task = json.loads((path / "task.json").read_text())
    on = [e["b"] for e in meta if e.get("action", 0)]
    scores = []
    case = {"scene": task["id"], "seed": task["seed"], "method": path.name}
    for e in meta:
        b = e["b"]
        block = [r for r in data if r["b"] == b]
        scores.append(
            {
                **case,
                "block": b,
                "pass": np.mean([r["pass"] for r in block]),
                "framed": np.mean([r["framed"] for r in block]),
                "action": e.get("action", 0),
                "risk": e.get("risk_mass", e.get("observation", {}).get("score", "")),
                "delta2": e.get("delta2", ""),
                "delta3": e.get("delta3", ""),
            }
        )

    def alarm(key):
        return next(
            (
                x["block"]
                for x, y in itertools.pairwise(scores[5:])
                if x[key] < 0.5 and y[key] < 0.5
            ),
            41,
        )

    def measure(rows, key, avg=False):
        if key in {"active", "positive"}:
            return sum(r.get(key, 0) for r in rows) / len(rows)
        z = [r[key] for r in rows if key in r]
        return (float(np.mean(z)) if avg else median(z)) if z else ""

    late = [r for r in data if r["b"] >= 33]
    post = [r for r in data if r["b"] >= 6]
    ref = [r for r in data if 2 <= r["b"] <= 5]
    result = {
        **case,
        "common_rgb": digest(path),
        "triggers": len(on),
        "first": min(on) if on else "",
        "alarm": alarm("pass"),
        "frame_alarm": alarm("framed"),
        "early_flow": measure(ref, "flow"),
        "post_pass": measure(post, "pass", True),
        "post_framed": measure(post, "framed", True),
        "post_active": measure(post, "active", True),
        "post_material": measure(post, "material"),
        "late_n": sum("material" in r for r in late),
    }
    for k in ["det", "framed", "active", "positive", "pass"]:
        result[k] = measure(late, k, True)
    for k in ["scale", "jump", "offset", "flow", "speed", "tex", "color", "material"]:
        result[k] = measure(late, k)
    return result, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--methods", nargs="+", default=["short", "long", "value", "refresh"])
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    results, blocks = [], []
    for seed in sorted(args.root.glob("*/*")):
        if not (seed / "short/task.json").is_file():
            continue
        prefix = digest(seed / "short")
        for method in args.methods:
            path = seed / method
            if args.partial and not (path / "frames.csv").exists():
                continue
            r, log = collect(path)
            if r["common_rgb"] != prefix:
                raise ValueError(f"Unmatched prefix at {path}")
            if (seed / "long/frames.csv").is_file():
                r.update(match(path, seed / "long", 6 if method == "short" else r["first"]))
            results.append(r)
            blocks.extend(log)
    args.dst.mkdir(parents=True, exist_ok=True)
    write_csv(args.dst / "pairs.csv", results)
    write_csv(args.dst / "traces.csv", blocks)
    for x in results:

        def fmt(key, x=x):
            v = x[key]
            return f"{v:.2f}" if v != "" else " -- "

        print(
            x["scene"][:2],
            x["seed"],
            f"{x['method']:8}",
            x["triggers"],
            x["late_n"],
            x["alarm"],
            *(fmt(k) for k in ("post_pass", "framed", "active", "material", "pass")),
        )


if __name__ == "__main__":
    main()
