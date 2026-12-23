"""Paired comparisons on all trajectories, without choosing a winner per seed."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

from .paired_audit import write_csv


def table(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by = {}
    for row in rows:
        key = (row["scene"], row["seed"])
        arm = by.setdefault(row["method"], {})
        if key in arm:
            raise ValueError(f"Duplicate pair {key}")
        arm[key] = row
    if not {"short", "long"}.issubset(by) or not all(
        t.keys() == by["short"].keys() for t in by.values()
    ):
        raise ValueError("Missing paired arms")
    return by


def summarize(by):
    for method, index in by.items():

        def vals(k, index=index):
            return [float(r[k]) for r in index.values() if r[k] != ""]

        row = {"method": method, "n": len(index)}
        for k in (
            "post_pass",
            "post_framed",
            "post_active",
            "pass",
            "framed",
            "active",
            "det",
            "center_error",
            "area_error",
            "direction_error",
        ):
            row[k] = mean(vals(k)) if vals(k) else ""
        row["material_n"] = len(vals("material"))
        for k in ("tex", "color", "material", "alarm", "triggers"):
            row["median_" + k] = median(vals(k)) if vals(k) else ""
        yield row


def comparisons(by):
    for baseline in ("short", "long"):
        for method, index in by.items():
            if method == baseline:
                continue
            for k in (
                "post_pass",
                "post_framed",
                "post_active",
                "alarm",
                "frame_alarm",
                "pass",
                "material",
                "tex",
                "color",
            ):
                vals = []
                for key, r in index.items():
                    ref = by[baseline][key]
                    if r[k] != "" and ref[k] != "":
                        vals.append(float(r[k]) - float(ref[k]))
                sign = -1 if k in ("material", "tex", "color") else 1
                yield {
                    "method": method,
                    "baseline": baseline,
                    "metric": k,
                    "n": len(vals),
                    "wins": sum(d * sign > 1e-9 for d in vals),
                    "ties": sum(abs(d) <= 1e-9 for d in vals),
                    "losses": sum(d * sign < -1e-9 for d in vals),
                    "missing": len(index) - len(vals),
                    "mean_delta": mean(vals) if vals else "",
                    "median_delta": median(vals) if vals else "",
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    by = table(args.root / "pairs.csv")
    write_csv(args.root / "summary.csv", list(summarize(by)))
    write_csv(args.root / "comparisons.csv", list(comparisons(by)))


if __name__ == "__main__":
    main()
