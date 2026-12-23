"""Aggregate the single-shot experiment, retaining coverage and separate original vs. resized metrics."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def med(rows, key):
    a = [float(r[key]) for r in rows if r.get(key) and math.isfinite(float(r[key]))]
    return round(statistics.median(a), 5) if a else None


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def select(rows, start, end):
    return [r for r in rows if start <= int(r["block"]) <= end]


def run_stats(root, name):
    audit, raw, flow, scale = [
        load(root / (name + suffix + ".csv")) for suffix in ("-audit", "-0.5", "-texture", "-scale")
    ]
    if any(len(r) != 477 for r in (audit, flow, scale)):
        raise ValueError(f"Incomplete run {name}")
    for label, a, b in [
        ("early", 2, 5),
        ("middle", 16, 23),
        ("late", 29, 36),
        ("end", 37, 40),
        ("final", 38, 40),
    ] + [(str(i), i, i) for i in range(1, 41)]:
        frames = select(audit, a, b)
        rows = select(raw, a, b)
        fl = select(flow, a, b)
        norm = select(scale, a, b)
        core = [r for r in rows if r["region"] == "core"]
        legs = [r for r in rows if r["region"] == "lower"]
        rec = {"run": name, "period": label, "count": len(core), "n": len(frames)}
        for data, fields in [
            (
                frames,
                "smooth hard relative_motion torso_speed frame_change contrast_p25 width removed_tokens",
            ),
            (core, "fine50 fine95 medium50 coarse50 fine_spread L50 a50 b50 clip"),
            (legs, "green yellowgreen"),
            (fl, "coherence fine_corr"),
            (norm, "span area canon_fine canon_mid canon_contrast canon_spread canon_smooth"),
        ]:
            rec.update({k: med(data, k) for k in fields.split()})
        valid = [int(r["edge"]) for r in norm if r.get("edge")]
        rec.update(
            border_rate=round(100 * statistics.mean(valid), 3) if valid else None,
            mean_history=round(statistics.mean(len(r["keep"].split()) for r in frames), 3),
            edits=sum(int(r["edited"]) for r in frames if r["frame"] == "1"),
        )
        for k, group in [("smooth", frames), ("fine50", core), ("green", legs)]:
            xs = [float(r[k]) for r in group if r.get(k)]
            for suffix, edge in [("lo", 0), ("hi", 255 if k == "fine50" else 100)]:
                rec[k + "_" + suffix] = round(
                    statistics.median(xs + [edge] * (len(frames) - len(xs))), 4
                )
        yield rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    out = [row for n in args.names for row in run_stats(args.root, n)]
    args.dest.mkdir(exist_ok=True, parents=True)
    with (args.dest / "summary.csv").open("w", newline="") as fi:
        w = csv.DictWriter(fi, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    (args.dest / "summary.json").write_text(json.dumps(out, allow_nan=False), encoding="utf8")
