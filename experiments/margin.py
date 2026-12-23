"""Compare warning availability to the single-pulse sweep on unmodified prefixes."""

import argparse
import csv
from pathlib import Path

from videoedit.generation_protocol import read


def trace(folder):
    rows = []
    for raw in sorted(folder.glob("*/raw/metrics.json")):
        data = read(raw)
        event = data["summary"]["first_three_near"]
        for b in data["blocks"]:
            edges = sorted(f["edge"] for f in b["frames"] if f)
            value = edges[2] if len(edges) >= 6 else None
            rows.append(
                {
                    "seed": int(raw.parents[1].name),
                    "after_block": b["block"],
                    "next_edit_frame": 12 * b["block"] - 2,
                    "detected": len(edges),
                    "clearance": round(value, 5) if value is not None else "",
                    "first_three_near": event,
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = trace(args.root)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for seed in sorted({r["seed"] for r in rows}):
        for threshold in (0.04, 0.06, 0.08):
            first = next(
                (
                    r
                    for r in rows
                    if r["seed"] == seed and r["clearance"] != "" and r["clearance"] <= threshold
                ),
                None,
            )
            if first:
                event = first["first_three_near"]
                print(
                    seed,
                    threshold,
                    first["after_block"] + 1,
                    (event - first["next_edit_frame"]) / 16 if event else None,
                )


if __name__ == "__main__":
    main()
