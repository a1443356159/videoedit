"""Summarize raw per-frame measurements of the 40-block beach experiment."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def values(rows, k):
    return [float(r[k]) for r in rows if r.get(k) and math.isfinite(float(r[k]))]


def med(rows, k):
    a = values(rows, k)
    return round(statistics.median(a), 5) if a else None


def bounds(observed, total, ceiling):
    """Sharp median bounds for arbitrary missing values in [0, ceiling]."""
    if len(observed) > total:
        raise ValueError("Duplicate observations")
    return [
        round(statistics.median(observed + [edge] * (total - len(observed))), 5)
        for edge in (0, ceiling)
    ]


def aggregate(rows, texture, total):
    fields = {
        "lower": "green yellowgreen L50 a50 b50 C90 floorB jump coverage pixels",
        "core": "L50 a50 b50 fine50 fine95 fine_rms fine_spread medium50 coarse50 pixels",
        "inner": "green yellowgreen pixels",
    }
    out = {"total": total}
    for roi, keys in fields.items():
        subset = [r for r in rows if r["region"] == roi]
        out[roi + "_n"] = len(subset)
        for k in keys.split():
            out[roi + "_" + k] = med(subset, k)
            if k in {"green", "fine50"}:
                lo, hi = bounds(values(subset, k), total, 100 if k == "green" else 255)
                out[roi + "_" + k + "_min"] = lo
                out[roi + "_" + k + "_max"] = hi
    out["pairs"] = len(values(texture, "fine_corr")) if texture else None
    for k in ("coherence", "fine_corr", "coverage"):
        out["texture_" + k] = med(texture, k)
    return out


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def report(root):
    for f in sorted(root.glob("*-0.5.csv")):
        name = f.name.removesuffix("-0.5.csv")
        data = records(f)
        texture = root / (name + "-texture.csv")
        audit = records(texture) if texture.exists() else []
        periods = [
            ("early", 2, 5),
            ("before", 8, 11),
            ("middle", 19, 24),
            ("active", 29, 36),
            ("free", 37, 40),
            ("last", 38, 40),
        ] + [(str(i), i, i) for i in range(1, 41)]
        for label, a, b in periods:

            def select(rows, a=a, b=b):
                return [r for r in rows if a <= int(r["block"]) <= b]

            count = (b - a + 1) * 12 - (3 if a == 1 else 0)
            yield dict(run=name, period=label, **aggregate(select(data), select(audit), count))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = list(report(args.root))
    if not rows:
        parser.error("Expected raw *-0.5.csv tables")
    with (args.root / "periods.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.root / "periods.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf8")
