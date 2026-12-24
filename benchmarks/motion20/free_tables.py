"""Assemble descriptive paired measurements after sealing. Missing evidence stays missing."""

import argparse
import csv
import itertools
from pathlib import Path
from statistics import median

from videoedit.free.session import read


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def med(arr):
    return round(median(arr), 4) if arr else None


def first_pair(flags):
    return next(
        (i for i, (a, b) in enumerate(itertools.pairwise(flags), 1) if a and b), None
    )


def prior(root, out):
    """Historical off-policy diagnostics only. Never used for decisions."""
    cases = read(Path(__file__).with_name("cases.json"))["cases"]
    rows = []
    for case in cases:
        key = case["id"]
        raw = read(root / "prior" / "stats" / f"raw-{key}.json")
        blocks = [raw[str(b)] for b in range(1, 33)]
        direction = {"left": -1, "right": 1}.get(case["direction"])
        reference = med(
            [x["features"]["width"] for x in blocks[:3] if "width" in x["features"]]
        )
        edge = []
        narrow = []
        reverse = []
        for x in blocks:
            f = x["features"]
            edge.append(
                sum(g is not None and g < 16 for g in x["gaps"]) > len(x["gaps"]) / 2
            )
            narrow.append(
                direction
                and reference
                and "width" in f
                and f["width"] < 0.75 * reference
            )
            reverse.append(
                direction
                and "upperX" in f
                and "bodyX" in f
                and direction * (f["upperX"] - f["bodyX"]) > 0.5
            )
        events = [first_pair(seq) for seq in (edge, narrow, reverse)]
        rows.append(
            {
                "key": key,
                "scene": case["scene"],
                "seed": case["seed"],
                "side": bool(direction),
                "edge": events[0],
                "width_drop": events[1],
                "upper_opposite": events[2],
                "confirmed_before_b17": any(i and i < 16 for i in events),
            }
        )
    save(out / "prior.csv", rows)


def row(stats, lo, hi):
    section = [stats[str(b)] for b in range(lo, hi + 1)]
    gaps = [gap for x in section for gap in x["gaps"]]
    visible = [g for g in gaps if g is not None]
    features = [x["features"] for x in section]

    def values(k):
        return [f[k] for f in features if k in f]

    rel = [f["upperX"] - f["bodyX"] for f in features if "bodyX" in f and "upperX" in f]
    return {
        "lo": lo,
        "hi": hi,
        "frames": len(gaps),
        "detected": len(visible),
        "margin_lt16": sum(g < 16 for g in visible),
        "median_margin_px": med(visible),
        "width": med(values("width")),
        "aspect": med(values("aspect")),
        "aspect_blocks": len(values("aspect")),
        "upper_rel_blocks": len(rel),
        "upper_rel_dx": med(rel),
        "leftward": sum(v < -0.5 for v in rel),
        "rightward": sum(v > 0.5 for v in rel),
    }


def summarize(root, out):
    out.mkdir(exist_ok=True, parents=True)
    if (root / "prior").is_dir():
        prior(root, out)
    measures = []
    for p in sorted((root / "stats").glob("*.json")):
        key, arm = p.stem.split("-", 1)
        data = read(p)
        if len(data) != 38:
            raise ValueError(f"Incomplete {p}")
        for lo, hi in [(1, 32), (17, 32), (33, 38)]:
            measures.append({"run": key, "arm": arm, **row(data, lo, hi)})
    save(out / "framing.csv", measures)
    effects = []
    calls = []
    precision = []
    for p in sorted((root / "review").glob("*/record.json")):
        data = read(p)
        key = p.parent.name
        selected = data["summary"]["name"]
        owners = data["branches"][selected]["owners"]
        used = sum(v["end"] - v["start"] + 1 for v in data["branches"].values())
        assert used <= data["summary"]["used"]
        pairs = {v["block"]: v for v in read(p.parent / "effects.json")}
        for tr, owner in zip(data["trace"][: len(owners)], owners, strict=True):
            b = tr["block"]
            if not tr["edits"]:
                continue
            r = pairs.pop(b)
            effects.append(
                {
                    "run": key,
                    "branch": owner,
                    "block": b,
                    "steps": "+".join(f"S{e['step']}-{e['kind']}" for e in tr["edits"]),
                    "mae": r["mae"],
                    "next_mae": r["next_mae"],
                }
            )
        assert not pairs
        edits = [e for e in effects if e["run"] == key]
        if (p.parent / "writeback.json").exists():
            samples = read(p.parent / "writeback.json")
            if len(samples) != sum(e["steps"].count("rgb") for e in edits):
                raise ValueError("Missing RGB hooks")
            for step in sorted({s["step"] for s in samples}):
                group = [s for s in samples if s["step"] == step]
                precision.append(
                    {
                        "run": key,
                        "step": step,
                        "calls": len(group),
                        "worse": sum(s["mae_after"] > s["mae_before"] for s in group),
                        "affected_fraction": med(
                            [s["fraction_targeted"] for s in group]
                        ),
                        "off_target_contribution": med(
                            [s["mae_outside_full_scale"] for s in group]
                        ),
                        "requested_mae": med([s["mae_before"] for s in group]),
                        "remaining_mae": med([s["mae_after"] for s in group]),
                        "projection": round(
                            sum(s["response"] for s in group)
                            / sum(s["energy"] for s in group),
                            5,
                        ),
                    }
                )
        calls.append(
            {
                "run": key,
                "seed": data["task"]["seed"],
                "branch": selected,
                "branches": len(data["branches"]),
                "charged": data["summary"]["used"],
                "edited": len(edits),
                "first": edits[0]["block"] if edits else None,
                "rgb_calls": sum(e["steps"].count("rgb") for e in edits),
                "latent_calls": sum(e["steps"].count("latent") for e in edits),
                "med_mae": med([e["mae"] for e in edits]),
                "med_next_mae": med([e["next_mae"] for e in edits]),
            }
        )
    save(out / "actions.csv", effects)
    save(out / "writeback.csv", precision)
    save(out / "runs.csv", calls)
    for directory, metric, filename in [
        ("vb", "motion_smoothness", "smoothness.csv"),
        ("vbi", "imaging_quality", "imaging.csv"),
    ]:
        scores_for(root / directory, metric, out / filename)


def scores_for(folder, metric, destination):
    scores = {}
    for suite in ["standard", "long"]:
        for p in sorted(folder.glob(f"*/{suite}.csv")):
            for v in csv.DictReader(p.read_text().splitlines()):
                name = v["name"]
                item = scores.setdefault(name, {"name": name, "sha256": v["sha256"]})
                assert item["sha256"] == v["sha256"] and suite not in item
                item[suite] = round(float(v[metric]), 7)
    for s in scores.values():
        if len(s) != 4:
            raise ValueError("Missing VBench score")
    save(destination, [scores[n] for n in sorted(scores)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    summarize(args.root, args.out)
