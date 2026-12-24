"""Validate the matched two-by-two road tests and join blind reviews to scores."""

import csv
import json
from pathlib import Path

from evaluate_official import DIMS


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scores(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def compare(root):
    keys = load(root / "key.json")
    reviewers = [load(root / f"judge{i}.json") for i in (1, 2)]
    if any(set(r) != set(keys) for r in reviewers):
        raise ValueError("Incomplete reviews")
    arms = ("off", "road", "pan", "joint")
    tokens = {v["arm"]: k for k, v in keys.items()}
    if len(keys) != 8 or set(tokens) != {a + c for a in arms for c in ("09", "19")}:
        raise ValueError("Invalid blind key")
    data = {}
    for suite in ("standard", "long"):
        rows = [
            v
            for v in scores(root.parent / "tracked" / f"{suite}.csv")
            if v["name"] in ("m09-off-0.mp4", "m19-off-0.mp4")
        ]
        for i in (1, 2):
            rows.extend(scores(root / f"{suite}{i}.csv"))
        table = {v["sha256"]: v for v in rows}
        if len(rows) != 8 or set(table) != {v["sha256"] for v in keys.values()}:
            raise ValueError("Scored and reviewed MP4s differ")
        data[suite] = table
    for c in ("09", "19"):
        base = keys[tokens["off" + c]]["sha256"]
        ref = load(root / f"road{c}.json")
        for arm in arms:
            name = arm + c
            token = tokens[name]
            sha = keys[token]["sha256"]
            if arm != "off":
                trial = load(root / f"{name}.json")
                if (
                    trial["control"] != base
                    or trial["sha256"] != sha
                    or any(
                        trial[k] != ref[k]
                        for k in ("seed", "start", "end", "s2", "verified")
                    )
                    or trial["verified"] != list(range(1, trial["start"]))
                    or len(trial["s2"]) != 12
                    or trial["actual"]["step"] != 2
                    or trial["actual"]["latent_rms"] <= 0
                ):
                    raise ValueError("Unmatched source or preview")
                code = ref["reply"]["program"]
                if arm == "pan":
                    code = "scenery:car:0,0,1," + code.rsplit(",", 1)[-1]
                if arm in ("joint", "pan"):
                    code += ",-18"
                if (
                    trial["actual"]["program"] != code
                    or trial["reply"]["program"] != code
                ):
                    raise ValueError("Unmatched factorial intervention")
                if arm == "joint" and any(
                    trial["actual"]["scenery"][k] != v
                    for k, v in ref["actual"]["scenery"].items()
                ):
                    raise ValueError("Changed scenery gain or field")
            row = {"case": "m" + c, "arm": arm, "clip": token}
            for i, reviewer in enumerate(reviewers, 1):
                for axis in ("view", "physics", "scene"):
                    frame = reviewer[token][axis]
                    if frame is not None and (
                        type(frame) != int or not 46 <= frame <= 141
                    ):
                        raise ValueError("Unobserved event frame")
                    row[f"{axis}{i}"] = frame
                row[f"strict{i}"] = reviewer[token]["strict"]
            for suite, table in data.items():
                for dim in DIMS:
                    row[f"{suite}_{dim}_pp"] = round(
                        100 * (float(table[sha][dim]) - float(table[base][dim])), 4
                    )
            yield row


def revision(root):
    """Keep the informed revision and its fresh judge outside the blind 2x2 comparison."""
    first, second = (load(root / f"{arm}09.json") for arm in ("road", "revised"))
    if any(
        first[k] != second[k]
        for k in ("s2", "verified", "start", "end", "seed", "control")
    ):
        raise ValueError("Unmatched revised intervention")
    hashes = {
        "m09-off": first["control"],
        "road09": first["sha256"],
        "revised09": second["sha256"],
    }
    review = load(root / "verify.json")
    keys = load(root / "key3.json")
    if (
        set(keys) != set(review)
        or len(keys) != 3
        or {v["arm"]: v["sha256"] for v in keys.values()} != hashes
    ):
        raise ValueError("Unmatched revised review")
    rows = {}
    for name, info in keys.items():
        r = review[name]
        rows[info["arm"]] = {
            "arm": info["arm"],
            "clip": name,
            **{k: r[k] for k in ("view", "physics", "scene", "strict")},
        }
    for suite in ("standard", "long"):
        files = [
            root.parent / "tracked" / f"{suite}.csv",
            root / f"{suite}1.csv",
            root / f"{suite}3.csv",
        ]
        table = {v["sha256"]: v for f in files for v in scores(f)}
        baseline = table[first["control"]]
        for arm, sha in hashes.items():
            for dim in DIMS:
                rows[arm][f"{suite}_{dim}_pp"] = round(
                    100 * (float(table[sha][dim]) - float(baseline[dim])), 4
                )
    return [rows[arm] for arm in hashes]


def write(file, rows):
    with file.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    path = Path(__file__).parent / "results/scenery"
    write(path / "paired.csv", list(compare(path)))
    write(path / "revision.csv", revision(path))
