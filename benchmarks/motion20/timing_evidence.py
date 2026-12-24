"""Verify matched prefixes and report diagnostic curves for view_probe continuations."""

import argparse
import csv
import itertools
from pathlib import Path

from videoedit.generation_protocol import read
from videoedit.replay import confirm_blocks


def first_pair(rows, predicate):
    return next(
        (
            a["block"]
            for a, b in itertools.pairwise(rows)
            if predicate(a) and predicate(b)
        ),
        None,
    )


def matched(control, alternatives):
    base = read(control / "probe.json")
    task = base["task"]
    cut = int(base["args"]["cut"])
    for run in [control, *alternatives]:
        spec = read(run / "probe.json")
        prefix = int(spec["args"]["cut"])
        if (
            spec["kind"] != "view_diagnostic"
            or prefix < cut
            or any(
                spec["task"][k] != task[k] for k in ("seed", "prompt", "blocks", "fps")
            )
        ):
            raise ValueError("Incompatible diagnostic runs")
        confirm_blocks(control, run, prefix + 1, render_dirs=True)
        rows = []
        for b in range(cut + 1, task["blocks"] + 1):
            folder = run / f"b{b:04}"
            data = read(folder / "feedback.json")
            events = read(folder / "events.json")
            if events["seed"] != task["seed"] or events["prompt_key"] != "base":
                raise ValueError("Mixed conditioning")
            if run == control and (events["edits"] or events["history"] != "full"):
                raise ValueError("Expected an untreated continuation")
            view = data["final"]
            pos = view["end"]
            margin = round(1 - pos["cx"] - pos["width"] / 2, 5) if pos else None
            rows.append(
                {
                    "arm": run.name,
                    "seed": task["seed"],
                    "block": b,
                    "history": events["history"],
                    "edited": int(bool(events["edits"])),
                    "valid": view["valid"],
                    "aspect": pos.get("aspect") if pos else None,
                    "right_margin": margin,
                }
            )
        print(
            run.name,
            "prefix",
            prefix,
            "edits",
            sum(r["edited"] for r in rows),
            "first pair below",
            {
                t: first_pair(
                    rows,
                    lambda r, t=t: (
                        r["valid"] >= 9 and r["aspect"] is not None and r["aspect"] < t
                    ),
                )
                for t in (2.3, 2.2, 2.1, 2.0)
            },
            "right <5%",
            first_pair(
                rows,
                lambda r: r["right_margin"] is not None and r["right_margin"] < 0.05,
            ),
        )
        yield from rows


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("csv", type=Path)
    a.add_argument("control", type=Path)
    a.add_argument("arms", nargs="+", type=Path)
    args = a.parse_args()
    data = list(matched(args.control, args.arms))
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    main()
