"""Join frozen blind preferences with the automatic diagnostics for the paired pilot."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = ("off", "p1", "independent", "feedback")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def judgment(row, order):
    letters = "".join(row["rank"].split(">"))
    if sorted(letters) != sorted(order) or set(row["pass"]) - set(letters):
        raise ValueError("Invalid anonymous vote")
    rank = {
        order[x]: i for i, group in enumerate(row["rank"].split(">")) for x in group
    }
    return rank, {order[x] for x in row["pass"]}


def select(rank, passed, eligible):
    # Reconstruct only a simulated selector. Prefer no action on ties.
    return min((x for x in eligible if x in passed), key=rank.get, default=None)


def triplet(rows, phase, a, b):
    scores = [r[phase + a] - r[phase + b] for r in rows]
    return [
        sum(x < 0 for x in scores),
        sum(x == 0 for x in scores),
        sum(x > 0 for x in scores),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    root = a.root
    a.out.mkdir(exist_ok=True, parents=True)
    data = {}
    for phase, folder in (("preview", "judge"), ("held", "audit")):
        files = sorted(
            root.glob(("verdict" if phase == "preview" else "hold") + "[0-9].json")
        )
        for file in files:
            for k, v in read(file).items():
                meta = read(root / "private" / folder / (k + ".json"))
                if (
                    hashlib.sha256(
                        (root / folder / (k + ".jpg")).read_bytes()
                    ).hexdigest()
                    != meta["sha256"]
                ):
                    raise ValueError("Blind image changed")
                r = data.setdefault(k, {"case": k})
                if phase + "_why" in r:
                    raise ValueError("Duplicate verdict")
                order = meta["order"]
                rank, passed = judgment(v, order)
                for arm in ARMS:
                    r[phase + "_" + arm] = rank[arm]
                    r[phase + "_pass_" + arm] = int(arm in passed)
                r[phase + "_why"] = (
                    " ".join(x + "=" + y for x, y in order.items()) + " | " + v["why"]
                )
                if phase == "preview":
                    for arm in ARMS[1:]:
                        r["selected_" + arm] = (
                            select(rank, passed, dict.fromkeys(("off", "p1", arm)))
                            or "reject"
                        )
    if set(data) != {f"m{i:02}" for i in range(1, 21)}:
        raise ValueError("Incomplete paired sample")
    rows = [data[k] for k in sorted(data)]
    for phase in ("preview_", "held_"):
        print(phase, {arm: triplet(rows, phase, "feedback", arm) for arm in ARMS[:-1]})
        print("pass", [sum(r[phase + "pass_" + arm] for r in rows) for arm in ARMS])
    for arm in ARMS[1:]:
        print(
            arm,
            Counter(r["selected_" + arm] for r in rows),
            sum(r.get("held_pass_" + r["selected_" + arm], 0) for r in rows),
        )
    scores = {}
    for arm in ARMS:
        for suite in ("standard", "long"):
            for r in table(root / ("vb" + arm) / (suite + ".csv")):
                k = r["name"].split("-")[0]
                s = scores.setdefault((k, arm), {"case": k, "arm": arm})
                if s.setdefault("sha256", r["sha256"]) != r["sha256"]:
                    raise ValueError("Mismatched movies")
                for metric in ("motion_smoothness", "imaging_quality"):
                    s[suite + "_" + metric] = float(r[metric])
        for k in sorted(data):
            s = scores[k, arm]
            for begin, end in [(17, 17), (18, 19), (20, 21)]:
                video = table(root / "measure" / f"{k}-{arm}.csv")
                band = [
                    r for r in video if begin <= int(r["block"]) <= end and r["left"]
                ]
                s[f"b{begin}_valid"] = len(band)
                s[f"b{begin}_edge"] = sum(
                    min(int(r[x]) for x in ("left", "right", "top", "bottom")) < 16
                    for r in band
                )
    for name in ("pc", "sa"):
        for r in table(root / ("vp-" + name + ".csv")):
            k, arm = r["arm"].split("-")
            scores[k, arm][name] = float(r["score"])
    for arm in ARMS:
        rr = [scores[k, arm] for k in data]
        print(
            arm,
            {
                metric: round(mean(x[metric] for x in rr), 5)
                for metric in rr[0]
                if isinstance(rr[0][metric], float)
            },
        )
    for name, records in (
        ("votes", rows),
        ("scores", [scores[k] for k in sorted(scores)]),
    ):
        with (a.out / (name + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
