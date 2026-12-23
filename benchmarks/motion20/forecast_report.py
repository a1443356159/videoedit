"""Recompute Motion20 foresight diagnostics from anonymized, frame-numbered judgments."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

PRIMARY = ("view", "motion", "framing")
ALL = (*PRIMARY, "artifact", "semantic")
ARMS = {"early": "plan", "later": "plan6", "rewind": "rollback", "second": "second"}


def last_frame(block):
    return 12 * block - 3


def flags(review, total):
    result = {a: set() for a in ALL}
    for a, start, end, evidence in review["events"]:
        if a not in ALL or not 1 <= start <= end <= total or not evidence.strip():
            raise ValueError("Invalid interval")
        result[a].update(range(start, end + 1))
    result["any"] = set().union(*(result[a] for a in PRIMARY))
    return result


def stats(label, lo, hi):
    keep = set(range(lo, hi + 1))
    bad = label["any"] & keep
    return {
        "initial": min(bad, default=hi + 1) - lo,
        "clear": len(keep - bad),
        **{a: len(label[a] & keep) for a in ALL},
    }


def prediction(decision, control, cut, axis):
    at = last_frame(cut)
    end = last_frame(cut + 4)
    future = control[axis] & set(range(at + 1, end + 1))
    p = decision["risk"][axis]
    return {
        "cut": cut,
        "axis": axis,
        "risk": p,
        "ongoing": int(at in control[axis]),
        "present": int(axis in decision["present"]),
        "event": int(bool(future)),
        "first": min(future, default=None),
        "target": int(axis == decision["target"]),
        "onset": decision["onset"],
        "act": decision["act"],
        "last": decision["last"],
        "fallback": decision["fallback"],
    }


def skill(samples):
    result = {}
    for cut in (4, 6):
        for a in PRIMARY:
            for subset in ("all", "clear_at_cut"):
                rows = [
                    r
                    for r in samples
                    if r["cut"] == cut
                    and r["axis"] == a
                    and (subset == "all" or not r["ongoing"])
                ]
                if not rows:
                    continue
                nums = dict.fromkeys(("tp", "fp", "tn", "fn"), 0)
                for r in rows:
                    hit = r["risk"] >= 50
                    nums[
                        ("t" if hit == bool(r["event"]) else "f")
                        + ("p" if hit else "n")
                    ] += 1
                nums["brier"] = round(
                    mean((r["risk"] / 100 - r["event"]) ** 2 for r in rows), 4
                )
                result[f"B{cut}_{a}_{subset}"] = nums
    return result


def compare(subject, name, reference, board, lo=46, hi=141):
    if board[name]["judge"] != board[reference]["judge"]:
        raise ValueError("Unpaired judge")
    a, b = [flags(board[key], hi) for key in (reference, name)]
    x, y = stats(a, lo, hi), stats(b, lo, hi)
    return dict(
        case=subject,
        reference=reference,
        name=name,
        judge=board[name]["judge"],
        start=lo,
        end=hi,
        **{f"base_{k}": v for k, v in x.items()},
        **y,
        **{f"delta_{k}": y[k] - x[k] for k in x},
        prefix_delta_clear=stats(b, 1, lo - 1)["clear"] - stats(a, 1, lo - 1)["clear"],
        new_axes=" ".join(k for k in ALL if b[k] and not a[k]),
    )


def trend(rows, key):
    values = [r[key] for r in rows]
    return {
        "mean": round(mean(values), 3),
        "median": median(values),
        "positive": sum(v > 0 for v in values),
        "tie": values.count(0),
        "negative": sum(v < 0 for v in values),
    }


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diagnostics(root, reviews, rows):
    ledger = read(root / "ledger.json")
    names = {}
    for pool in reviews.values():
        for n, review in pool.items():
            if ledger[n]["sha256"] != review["sha256"]:
                raise ValueError(f"Unmatched blind review {n}")
            names[n] = review["sha256"]
    if names.keys() != ledger.keys():
        raise ValueError("Missing blind review")
    dims = (
        "subject_consistency",
        "background_consistency",
        "motion_smoothness",
        "dynamic_degree",
        "aesthetic_quality",
        "imaging_quality",
    )
    result = []
    for suite in ("standard", "long"):
        with (root / (suite + ".csv")).open(encoding="utf8") as f:
            scores = list(csv.DictReader(f))
        if (
            len(scores) != len(names)
            or {r["name"]: r["sha256"] for r in scores} != names
        ):
            raise ValueError("Unmatched benchmark files")
        data = {r["name"]: r for r in scores}
        for row in rows:
            ref, video = row["reference"], row["name"]
            if (
                ledger[ref]["blocks"] != ledger[video]["blocks"]
                or ledger[ref]["seed"] != ledger[video]["seed"]
            ):
                raise ValueError("Unpaired score")
            result.append(
                dict(
                    suite=suite,
                    arm=row["arm"],
                    case=row["case"],
                    reference=ref,
                    name=video,
                    **{
                        k: round(100 * (float(data[video][k]) - float(data[ref][k])), 5)
                        for k in dims
                    },
                )
            )
    write(root / "benchmark_deltas.csv", result)
    return result


def sensitivity(reviews):
    """Keep repeated reads separate. Include both null and recovered events."""
    grouped = {}
    for group, board in reviews.items():
        if group == "persistence":
            continue
        for name, rating in board.items():
            label = flags(rating, 141)
            score = stats(label, 46, 141)
            grouped.setdefault(name, []).append((rating["judge"], score))
    result = []
    for name, values in sorted(grouped.items()):
        if len(values) < 2:
            continue
        row = {"name": name, "judges": " ".join(str(i) for i, _ in values)}
        for key in ("clear", "initial", *PRIMARY):
            v = [r[key] for _, r in values]
            row[key + "_min"] = min(v)
            row[key + "_max"] = max(v)
            row[key + "_spread"] = max(v) - min(v)
        result.append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    plans = read(root / "plans.json")
    reviews = read(root / "reviews.json")
    board = reviews["primary"]
    clocks = reviews["timing"]
    attempts = reviews["second"]
    dose = reviews["dose"]
    long = reviews["persistence"]
    risks = []
    rows = []
    for s, actions in sorted(plans.items()):
        base = "base" + s
        labels = flags(board[base], 141)
        for cut, plan in [(4, "plan"), (6, "plan6")]:
            for axis in PRIMARY:
                risks.append(
                    dict(case=s, **prediction(actions[plan], labels, cut, axis))
                )
        for arm, plan in ARMS.items():
            if arm == "second":
                if not actions["rollback"]["actions"]:
                    continue
                ref = "rewind" + s
                pool = attempts
            else:
                ref = base
                pool = board
            name = arm + s if actions[plan]["actions"] else ref
            rows.append(dict(arm=arm, **compare(s, name, ref, pool)))
            if arm == "second":
                rows.append(dict(arm="second_vs_base", **compare(s, name, base, pool)))
        if actions["plan"]["actions"]:
            rows.append(
                dict(arm="advance", **compare(s, "early" + s, "delay" + s, clocks))
            )
            for mode in ("early", "middle", "delay"):
                rows.append(
                    dict(arm="timing_" + mode, **compare(s, mode + s, base, dose))
                )
        if s == "09":
            for name in ("sooner", "later", "defer"):
                rows.append(
                    dict(arm=name + "_B6", **compare(s, name + s, base, clocks))
                )
        for name in sorted(long):
            if name.endswith(s) and not name.startswith("tailbase"):
                rows.append(
                    dict(
                        arm="persistence",
                        **compare(s, name, "tailbase" + s, long, 142, 381),
                    )
                )
                rows.append(
                    dict(arm="full", **compare(s, name, "tailbase" + s, long, 1, 381))
                )
    write(root / "predictions.csv", risks)
    write(root / "pairs.csv", rows)
    deltas = diagnostics(root, reviews, rows)
    write(root / "repeat_reviews.csv", sensitivity(reviews))
    summary = {"forecasts": skill(risks), "arms": {}}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        summary["arms"][arm] = {
            k: trend(group, k) for k in ("delta_initial", "delta_clear")
        }
        for suite in ("standard", "long"):
            vals = [r for r in deltas if r["arm"] == arm and r["suite"] == suite]
            summary["arms"][arm][suite] = {
                k: round(mean(v[k] for v in vals), 4)
                for k in vals[0]
                if k not in ("arm", "case", "suite", "reference", "name")
            }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
