"""Validate and summarize official per-video results without normalizing to leaderboard scores."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

try:
    from .evaluate_official import DIMS
except ImportError:
    from evaluate_official import DIMS

SUITES = ("standard", "long")
CONSISTENCY = ("subject_consistency", "background_consistency")


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def extract(work, suite, dim, files, *, clips=12):
    path = work / "scores" / suite / (dim + "_eval_results.json")
    result = json.loads(path.read_text(encoding="utf8"))[dim]
    overall, rows = result[0], result[-1]
    scale = 100 if dim == "imaging_quality" else 1
    if len(files) != len(rows):
        raise ValueError(f"Wrong video count for {path}")
    by_file = {}
    for item in rows:
        name = Path(item["video_path"]).name
        score = float(item["video_results"]) / scale
        if name not in files or name in by_file or not math.isfinite(score):
            raise ValueError(f"Unexpected result for {name} in {path}")
        row = {dim: score}
        if suite == "long" and dim in CONSISTENCY:
            for k in ["inclip_score", "clip2clip_score", "mapped_clip2clip_score"]:
                row[f"{dim}_{k}"] = float(item[k])
            fused = 0.5 * (item["inclip_score"] + item["mapped_clip2clip_score"])
            if not item["clip2clip_score"] or not math.isclose(score, fused, abs_tol=1e-6):
                raise ValueError(f"Missing or invalid slow-fast fusion for {name}")
        by_file[name] = row
    if not math.isclose(mean(r[dim] for r in by_file.values()), overall, abs_tol=1e-5):
        raise ValueError(f"Unexpected scale or unequal weighting in {path}")
    if suite == "long" and dim not in CONSISTENCY and len(result[1]) != clips * len(files):
        raise ValueError(f"Expected {clips} clips per video in {path}")
    return by_file


def details(work, suite):
    files = json.loads((work / "videos.json").read_text())
    rows = {}
    for name, sha in sorted(files.items()):
        key, arm = Path(name).stem.split("-")
        rows[name] = {
            "id": key,
            "arm": {"0": "original", "1": "agent"}[arm],
            "suite": suite,
            "sha256": sha,
        }
    for dim in DIMS:
        for name, values in extract(work, suite, dim, files).items():
            rows[name].update(values)
    return list(rows.values())


def summarize(data):
    out = []
    for suite in SUITES:
        rows = [r for r in data if r["suite"] == suite]
        unique = {(r["id"], r["arm"]): r for r in rows}
        keys = sorted({r["id"] for r in rows})
        if len(unique) != len(rows) or len(unique) != 2 * len(keys):
            raise ValueError("Duplicate or unpaired outputs")
        for dim in rows[0]:
            if dim in ("id", "arm", "suite", "sha256"):
                continue
            a, b = [[unique[k, arm][dim] for k in keys] for arm in ["original", "agent"]]
            delta = [y - x for x, y in zip(a, b, strict=True)]
            out.append(
                {
                    "suite": suite,
                    "dimension": dim,
                    "pairs": len(keys),
                    "original": mean(a),
                    "agent": mean(b),
                    "delta_pp": 100 * mean(delta),
                    "median_delta_pp": 100 * median(delta),
                    "wins": sum(x > 1e-7 for x in delta),
                    "ties": sum(abs(x) <= 1e-7 for x in delta),
                    "losses": sum(x < -1e-7 for x in delta),
                }
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("work", type=Path, nargs="+")
    p.add_argument("--pairs", type=Path)
    a = p.parse_args()
    data = []
    for suite in SUITES:
        for work in a.work:
            data.extend(details(work, suite))
    if a.pairs:
        with a.pairs.open(encoding="utf8") as f:
            released = {r["id"] for r in csv.DictReader(f) if r["released"] == "1"}
        if any({r["id"] for r in data if r["suite"] == s} != released for s in SUITES):
            raise ValueError("Evaluate all and only released pairs")
    summary = summarize(data)
    a.dest.mkdir(parents=True, exist_ok=True)
    for suite in SUITES:
        write(a.dest / f"vbench_{suite}.csv", [r for r in data if r["suite"] == suite])
    write(a.dest / "vbench_summary.csv", summary)
    for r in summary:
        print(
            r["suite"],
            r["dimension"],
            *(round(100 * r[k], 3) for k in ["original", "agent"]),
            round(r["delta_pp"], 3),
            *[r[k] for k in ["wins", "ties", "losses"]],
        )


if __name__ == "__main__":
    main()
