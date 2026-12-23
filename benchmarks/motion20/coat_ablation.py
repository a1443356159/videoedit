"""Compare matched material traces after dropping just one online correction."""

import argparse
import csv
from pathlib import Path

from videoedit.generation_protocol import read
from videoedit.replay import confirm_blocks

MEASURES = ("L", "a", "b", "fine", "medium", "clipped_pct", "green_pct")


def rows(run, control):
    plan = read(control / "probe.json")
    (k,) = plan["changed"]
    src = run / "render"
    if Path(plan["source"]).resolve() != src.resolve():
        raise ValueError("Wrong ablation parent")
    if (
        confirm_blocks(src, control, k, render_dirs=True)
        != read(control / "common.json")["verified"]
    ):
        raise ValueError("Prefix drift")
    end = plan["plan"]["timeline"][0]["last"]
    for b in range(k, end + 1):
        live, dropped = [read(r / f"b{b:04}" / "events.json") for r in (src, control)]
        for key in ("history", "seed", "prompt_key", "kept", "frames"):
            if live[key] != dropped[key]:
                raise ValueError(f"Unmatched {key} at {b}")
        if b == k:
            if len(live["edits"]) != 1 or dropped["edits"]:
                raise ValueError("Expected one dropped edit")
        elif [(e["program"], e["step"]) for e in live["edits"]] != [
            (e["program"], e["step"]) for e in dropped["edits"]
        ]:
            raise ValueError("Later program changed")
        for region in ("core", "lower"):
            for arm, event in (("live", live), ("drop", dropped)):
                trace = event["material"]["final"]
                values = trace["current"].get(region)
                yield {
                    "edit_block": k,
                    "block": b,
                    "arm": arm,
                    "region": region,
                    "valid_masks": trace["count"],
                    **dict(
                        zip(
                            MEASURES,
                            values if values else [None] * len(MEASURES),
                            strict=True,
                        )
                    ),
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("controls", nargs="+", type=Path)
    a = parser.parse_args()
    data = [row for control in a.controls for row in rows(a.run, control)]
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
