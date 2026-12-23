"""Link the two diagnostic score tables to blind observations by MP4 digest."""

import argparse
import csv
import json
from pathlib import Path

from evaluate_official import DIMS


def join(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8-sig"))

    keys = read("blind_keys.json")
    judge = read("judge.json")
    second = read("second.json")
    if set(keys) != set(judge) or set(keys) != set(second):
        raise ValueError("Incomplete blinded review")
    scores = {}
    for suite in ("standard", "long"):
        with (root / f"{suite}.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        by_name = {r["name"]: r for r in rows}
        if len(rows) != len(keys) or set(by_name) != {
            m["name"] + "-0.mp4" for m in keys.values()
        }:
            raise ValueError("Incomplete diagnostic suite")
        scores[suite] = by_name
    output = []
    for token, item in sorted(keys.items(), key=lambda pair: pair[1]["name"]):
        arm = item["arm"]
        case = item["name"].split("-")[0]
        if item["verified_through"] != item["source_block"] - int(arm != "same"):
            raise ValueError("Unverified intervention prefix")
        row = {
            "case": case,
            "arm": arm,
            "token": token,
            "source_block": item["source_block"],
        }
        for axis in ("view", "physics", "artifact", "framing"):
            f = judge[token][axis]
            if f is not None and (type(f) is not int or not 1 <= f <= 141):
                raise ValueError("Invalid frame")
            row[axis] = f
            other = second[token][axis]
            if other is not None and (type(other) is not int or not 1 <= other <= 141):
                raise ValueError("Invalid frame from second reviewer")
            row[axis + "_second"] = other
        for suite, data in scores.items():
            measured = data[item["name"] + "-0.mp4"]
            control = data[case + "-off-0.mp4"]
            if item["movie_sha256"] != measured["sha256"]:
                raise ValueError("Different MP4 passed to judge and metric")
            for dim in DIMS:
                row[f"{suite}_{dim}_pp"] = round(
                    100 * (float(measured[dim]) - float(control[dim])), 4
                )
        output.append(row)
    return output


def full_deltas(root):
    """Use hashes to pair only the long movies actually shown to both reviewers."""

    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8-sig"))

    keys = read("review_keys.json")
    if any(set(read(f)) != set(keys) for f in ("m05_judge.json", "m05_detail.json")):
        raise ValueError("Incomplete long movie review")
    hashes = {v["arm"]: v["sha256"] for v in keys.values() if v["frames"] == 381}
    if len(keys) != 3 or set(hashes) != {"agent", "original", "tracked"}:
        raise ValueError("Expected three complete versions")
    for suite in ("standard", "long"):
        with (root.parent / f"vbench_{suite}.csv").open(encoding="utf-8-sig") as f:
            old = [row for row in csv.DictReader(f) if row["id"] == "m05"]
        with (root / "fullm05" / f"{suite}.csv").open(encoding="utf-8-sig") as f:
            (live,) = csv.DictReader(f)
        if len(old) != 2 or {v["arm"] for v in old} != {"agent", "original"}:
            raise ValueError("Missing M05 baseline")
        for row in old:
            if (
                live["sha256"] != hashes["tracked"]
                or row["sha256"] != hashes[row["arm"]]
            ):
                raise ValueError("Unmatched long movie")
            yield {
                "suite": suite,
                "baseline": row["arm"],
                **{
                    d + "_pp": round(100 * (float(live[d]) - float(row[d])), 4)
                    for d in DIMS
                },
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    r = p.parse_args().root
    for name, items in (
        ("paired.csv", join(r)),
        ("fullm05/paired.csv", list(full_deltas(r))),
    ):
        with (r / name).open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(items)
