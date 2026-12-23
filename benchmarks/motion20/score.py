"""Compute paired diagnostics. Do not assign a motion or color score to missing outputs."""

import argparse
import csv
import math
import statistics
from pathlib import Path

from videoedit.generation_protocol import digest, read
from videoedit.review_page import collect

HERE = Path(__file__).resolve().parent
ARMS = ("original", "agent")
SAMPLING = range(4, 33, 4)


def first_three(flags):
    return next((i + 1 for i in range(len(flags) - 2) if all(flags[i : i + 3])), None)


def framing(frames):
    good = [bool(f) and f["edge"] >= 0.02 for f in frames]
    bad = first_three([not v for v in good])
    return {
        "detected": sum(bool(f) for f in frames),
        "clear": sum(good),
        "early_clear": sum(good[:57]),
        "late_clear": sum(good[-60:]),
        "near": sum(bool(f) and f["edge"] < 0.02 for f in frames),
        "first_near": first_three([bool(f) and f["edge"] < 0.02 for f in frames]),
        "first_missing": first_three([not f for f in frames]),
        "first_unsafe": bad,
        "usable_s": ((bad - 1) if bad else len(frames)) / 16,
    }


def appearance(paired, region):
    def select(rows):
        return [(a[region], b[region]) for a, b in rows if a and b and region in a and region in b]

    early = select(paired[:57])
    late = select(paired[-60:])
    if min(len(early), len(late)) < 20:
        return {}
    out = {}
    for index, arm in enumerate(ARMS):
        a, b = [
            [statistics.median(row[index][k] for row in rows) for k in range(7)]
            for rows in (early, late)
        ]
        prefix = f"{arm}_{region}"
        out[f"{prefix}_drift"] = round(math.dist(a[:3], b[:3]), 4)
        out[f"{prefix}_fine_ratio"] = round(b[3] / a[3], 4) if a[3] else None
        out[f"{prefix}_medium_ratio"] = round(b[4] / a[4], 4) if a[4] else None
        out[f"{prefix}_clipped_change"] = round(b[5] - a[5], 4)
    return out


def signed(motion, direction):
    rel = motion.get("relative_xy")
    if direction not in ("right", "left") or rel is None:
        return None
    speed = rel[0] * (1 if direction == "right" else -1)
    return (speed > 0.5) - (speed < -0.5)


def compare_blocks(case, left, right, labels):
    key = case["id"]
    direction = case["direction"]
    tracks = []
    out = {}
    for arm, blocks in zip(ARMS, (left, right), strict=True):
        motion = [b["motion"] for b in blocks]
        tracks.append([signed(m, direction) for m in motion])
        for metric in ["within_mae", "seam_mae"]:
            out[arm + "_" + metric] = statistics.median(
                m[metric] for m in motion if m[metric] is not None
            )
        if labels:
            facing = [labels[key, arm, n] for n in SAMPLING]
            out[arm + "_facing"] = sum(v == direction for v in facing)
            out[arm + "_unknown"] = facing.count("unknown")
    if direction == "away":
        return out
    both = [
        n
        for n, (a, b) in enumerate(zip(*tracks, strict=True), 1)
        if a is not None and b is not None
    ]
    out["tracked"] = len(both)
    for arm, t in zip(ARMS, tracks, strict=True):
        out[arm + "_aligned"] = sum(t[n - 1] == 1 for n in both)
        out[arm + "_reversed"] = sum(t[n - 1] == -1 for n in both)
        out[arm + "_valid"] = sum(v is not None for v in t)
        if labels:
            check = [n for n in SAMPLING if n in both]
            out["checked"] = len(check)
            out[arm + "_joint"] = sum(
                t[n - 1] == 1 and labels[key, arm, n] == direction for n in check
            )
    return out


def activity(entry):
    for i, b in enumerate(entry["blocks"], 1):
        family = b["program"].split(":")[0] if ":" in b["program"] else "geometry"
        yield {
            "block": i,
            "step": b["step"],
            "alarm": b["alarm"],
            "status": b["status"],
            "edit": family if b["action"] == "edit" else "",
            "program": b["program"],
            "revision": int(bool(b["revision"])),
            "history": (b["history"] or {}).get("history", "full"),
            "applied": int(bool(b["history"] and b["history"]["applied"])),
        }


def row(root, case, labels, actions):
    key = case["id"]
    pair = root / "pairs" / key
    out = {k: case[k] for k in ("id", "scene", "seed", "direction")}

    def scores(arm):
        info = read(root / "scores" / f"{key}-{arm}.json")
        if (
            info["category"] != case["category"]
            or [len(b["frames"]) for b in info["blocks"]] != [9] + [12] * 31
        ):
            raise ValueError(f"Unexpected category or lengths in {key}-{arm}")
        return info["blocks"], [f for b in info["blocks"] for f in b["frames"]]

    left, a = scores("original")
    out.update({"original_" + k: v for k, v in framing(a).items()})
    if (pair / "declined.json").exists():
        stop = read(pair / "declined.json")
        if stop["prompt"] != case["prompt"] or stop["seed"] != case["seed"]:
            raise ValueError(f"Invalid refusal {key}")
        out.update(released=0, declined_at=stop["block"], delivered_clear=0)
        return out
    p = read(pair / "pair.json")
    if (
        not p["prefix_matches"]
        or p["prompt"] != case["prompt"]
        or p["seed"] != case["seed"]
        or p["lengths"] != [9] + [12] * 31
    ):
        raise ValueError(f"Inconsistent pair {key}")
    timeline = root / "export" / key / "timeline.json"
    if not timeline.exists():
        (timeline,) = (root / "runs" / key).glob("*/timeline.json")
    if digest(timeline) != p["director_report"]["timeline_sha256"]:
        raise ValueError(f"Mismatched decisions for {key}")
    entry = collect(key, read(timeline), p)
    actions.extend(dict(id=key, **r) for r in activity(entry))
    right, b = scores("agent")
    out.update({"agent_" + k: v for k, v in framing(b).items()})
    common = list(zip(a, b, strict=True))
    out.update(
        released=1,
        delivered_clear=out["agent_clear"],
        common=sum(bool(x and y) for x, y in common),
        original_common_near=sum(bool(x and y) and x["edge"] < 0.02 for x, y in common),
        agent_common_near=sum(bool(x and y) and y["edge"] < 0.02 for x, y in common),
        clear_delta=out["agent_clear"] - out["original_clear"],
        usable_delta=out["agent_usable_s"] - out["original_usable_s"],
        first_intervention=p["first_intervention"],
        prefix=p["expected_common_frames"],
        first_difference=p["first_nonidentical_jpeg"],
    )
    # Secondary check for the potential confound of simply shrinking the subject.
    for span, values in [("all", common), ("late", common[-60:])]:
        present = [(x["area"], y["area"]) for x, y in values if x and y]
        if len(present) >= 20:
            for arm, areas in zip(ARMS, zip(*present, strict=True), strict=True):
                out[f"{arm}_{span}_area"] = round(100 * statistics.median(areas), 3)
    out.update(compare_blocks(case, left, right, labels))
    for zone in ["core", "lower"]:
        out.update(appearance(common, zone))
    return out


def write_csv(target, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with target.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    cases = read(HERE / "cases.json")["cases"]
    labels = {}
    if args.labels:
        with args.labels.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                labels[r["id"], r["arm"], int(r["block"])] = r["orientation"]
    actions = []
    rows = [row(args.root, case, labels, actions) for case in cases]
    args.dest.mkdir(parents=True, exist_ok=True)
    write_csv(args.dest / "pairs.csv", rows)
    write_csv(args.dest / "actions.csv", actions)
    print(len(rows), "requests", sum(r["released"] for r in rows), "releases")


if __name__ == "__main__":
    main()
