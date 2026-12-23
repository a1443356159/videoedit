"""Join blinded event reviews to both suites. Never reward selective refusal."""

import argparse
import csv
import json
import math
import re
import statistics as stats
from pathlib import Path

AXES = {"view", "identity", "action", "physics", "scene", "material", "artifact"}
HERE = Path(__file__).resolve().parent
DIMS = (
    "subject_consistency",
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "motion_smoothness",
    "dynamic_degree",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def collect(key, reviews, supplements=None):
    """One primary reviewer per token. Supplemental sheets must be disjoint."""
    records = {}
    seen = set()
    for reviewer, judgments in reviews.items():
        for token, review in judgments.items():
            meta = key[token]
            pair = (meta["id"], meta["arm"])
            n = meta["frames"]
            if (
                token in seen
                or pair in records
                or not re.fullmatch("[0-9a-f]{64}", meta["sha256"])
            ):
                raise ValueError(f"Duplicate or invalid record {token}")
            if (
                type(n) is not int
                or not 1 <= n <= 381
                or (not meta["draft"] and n != 381)
            ):
                raise ValueError(f"Wrong video length {token}")
            sheets = review["sheets"]
            if (
                len(set(sheets)) != len(sheets)
                or not sheets
                or not set(sheets) <= set(range(1, n + 1, 48))
            ):
                raise ValueError(f"Invalid sheets {token}")
            coverage = sum(min(48, n - start + 1) for start in sheets)
            if not isinstance(review["uncertain"], list) or not isinstance(
                review["events"], list
            ):
                raise TypeError(f"Invalid event list {token}")
            for axis, first, last, text in review["events"]:
                if (
                    axis not in AXES
                    or type(first) is not int
                    or type(last) is not int
                    or not 1 <= first <= last <= n
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ValueError(f"Invalid observation {token}")
            seen.add(token)
            records[pair] = dict(
                **meta,
                reviewer=reviewer,
                token=token,
                consecutive_frames=coverage,
                **review,
            )
    if seen != set(key):
        raise ValueError("Missing judgments")
    for reviewer, judgments in (supplements or {}).items():
        subset = {token: key[token] for token in judgments}
        extra = collect(subset, {reviewer: judgments})
        for pair, part in extra.items():
            r = records[pair]
            if set(part["sheets"]) & set(r["sheets"]):
                raise ValueError("Overlapping supplemental sheets")
            for _, first, last, _ in part["events"]:
                if any(
                    1 + 48 * ((f - 1) // 48) not in part["sheets"]
                    for f in range(first, last + 1)
                ):
                    raise ValueError("Supplemental event outside the assigned sheets")
            fields = ("reviewer", "sheets", "note", "events", "uncertain")
            if "review_parts" not in r:
                r["review_parts"] = [{k: r[k] for k in fields}]
            r["review_parts"].append({k: part[k] for k in fields})
            r["sheets"] = sorted([*r["sheets"], *part["sheets"]])
            r["events"] = sorted([*r["events"], *part["events"]], key=lambda e: e[1])
            r["uncertain"] = [*r["uncertain"], *part["uncertain"]]
            r["consecutive_frames"] += part["consecutive_frames"]
    return records


def attach(records, directory):
    for suite in ("standard", "long"):
        with (directory / f"vbench_{suite}.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                clip = records[row["id"], row["arm"]]
                if (
                    clip["draft"]
                    or suite in clip
                    or row["suite"] != suite
                    or clip["sha256"] != row["sha256"]
                ):
                    raise ValueError("Suite input mismatch")
                scores = {dim: float(row[dim]) for dim in DIMS}
                if suite == "long":
                    for dim in DIMS[:2]:
                        for sub in (
                            "inclip_score",
                            "clip2clip_score",
                            "mapped_clip2clip_score",
                        ):
                            name = f"{dim}_{sub}"
                            scores[name] = float(row[name])
                if not all(math.isfinite(v) for v in scores.values()):
                    raise ValueError("Invalid score")
                clip[suite] = scores


def distribution(values):
    if not values:
        return None
    trimmed = sorted(values)[:-3]
    return {
        "n": len(values),
        "mean": stats.mean(values),
        "median": stats.median(values),
        "worst": min(values),
        "wins": sum(x > 1e-7 for x in values),
        "ties": sum(abs(x) <= 1e-7 for x in values),
        "losses": sum(x < -1e-7 for x in values),
        "without_top3": stats.mean(trimmed) if trimmed else None,
    }


def compare(records, ids, old="original", new="agent"):
    pairs, changes = [], {}
    for case in ids:
        a, b = (records[case, arm] for arm in (old, new))
        row = {"id": case}
        for r in (a, b):
            first = min((event[1] for event in r["events"]), default=None)
            row[r["arm"] + "_flag_f"] = first
            row[r["arm"] + "_axes"] = " ".join(sorted({e[0] for e in r["events"]}))
            row[r["arm"] + "_coverage"] = r["consecutive_frames"]
        row["paired"] = int(not a["draft"] and not b["draft"])
        if row["paired"] and all(
            r["consecutive_frames"] == r["frames"] for r in (a, b)
        ):
            # Right censor at the end of the 381-frame observation window.
            # This measures time before any flag, not survival after the last frame.
            for arm, clip in ((old, a), (new, b)):
                stop = row[arm + "_flag_f"] or (clip["frames"] + 1)
                row[arm + "_unflagged_prefix_s"] = (stop - 1) / 16
            delta = row[new + "_unflagged_prefix_s"] - row[old + "_unflagged_prefix_s"]
            row["prefix_delta_s"] = delta
            changes.setdefault("prefix_delta_s", []).append(delta)
        if row["paired"]:
            for suite in ("standard", "long"):
                if (
                    not a.get(suite)
                    or not b.get(suite)
                    or a[suite].keys() != b[suite].keys()
                ):
                    raise ValueError(f"Missing matched scores {case}")
                for dim in a[suite]:
                    field = f"{suite}_{dim}_pp"
                    row[field] = 100 * (b[suite][dim] - a[suite][dim])
                    changes.setdefault(field, []).append(row[field])
        pairs.append(row)
    return pairs, {k: distribution(v) for k, v in changes.items()}


def align(records, action_rows):
    """Link a flagged interval to decisions without attributing causation to a tool."""
    actions = {(r["id"], int(r["block"])): r for r in action_rows}
    rows = []
    for (case, arm), r in sorted(records.items()):
        if arm != "agent":
            continue
        for axis, first, last, evidence in r["events"]:
            b = 1 + (first + 2) // 12
            row = {
                "id": case,
                "draft": int(r["draft"]),
                "axis": axis,
                "first": first,
                "last": last,
                "block": b,
            }
            current = actions.get((case, b))
            if not current and not r["draft"]:
                raise ValueError(f"Missing decision for {case} B{b}")
            for key in (
                "alarm",
                "status",
                "edit",
                "step",
                "revision",
                "history",
                "applied",
            ):
                row[key] = current[key] if current else ""
            row["previous_edit"] = actions.get((case, b - 1), {}).get("edit", "")
            row["evidence"] = evidence
            rows.append(row)
    return rows


def incremental(prior, records, ids):
    combined = {}
    for i in ids:
        if prior[i, "original"]["sha256"] != records[i, "original"]["sha256"]:
            raise ValueError("Native reference changed")
        combined[i, "prior"] = dict(prior[i, "agent"], arm="prior")
        combined[i, "candidate"] = dict(records[i, "agent"], arm="candidate")
    return compare(combined, ids, "prior", "candidate")


def gate(baseline, candidate, ids):
    """Necessary conditions only. No scalar score or automatic promotion."""
    issues = {}
    for case in ids:
        old, new = baseline[case], candidate.get(case)
        reasons = []
        if not new:
            reasons.append("missing")
        else:
            if new["draft"]:
                reasons.append("refusal" if old["draft"] else "lost_delivery")
            if new["events"]:
                # Even a different failure on an already failed shot blocks release.
                reasons.append("core_or_severe_event")
            if new["uncertain"] or new["consecutive_frames"] != 381:
                reasons.append("needs_review")
            if not new.get("standard") or not new.get("long"):
                reasons.append("missing_scores")
        if reasons:
            issues[case] = reasons
    return {"eligible_for_review": not issues, "blockers": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("reviews", type=Path, nargs="+")
    parser.add_argument("--supplements", type=Path, nargs="+", default=[])
    parser.add_argument("--scores", type=Path, default=HERE / "results")
    parser.add_argument(
        "--actions", type=Path, help="Candidate block-level actions CSV"
    )
    parser.add_argument(
        "--baseline", type=Path, help="Prior blind_reviews.json for candidate gating"
    )
    args = parser.parse_args()
    if (
        args.baseline
        and args.baseline.resolve() == (args.out / "blind_reviews.json").resolve()
    ):
        parser.error(
            "Write each candidate to its own directory to preserve the prior reviews"
        )
    ids = [c["id"] for c in read(HERE / "cases.json")["cases"]]
    reviews = {f.stem: read(f) for f in args.reviews}
    records = collect(
        read(args.key), reviews, {f.stem: read(f) for f in args.supplements}
    )
    if set(records) != {(i, a) for i in ids for a in ("original", "agent")}:
        raise ValueError("Expected the fixed Motion20 pairs")
    attach(records, args.scores)
    rows, summary = compare(records, ids)
    cases = read(HERE / "cases.json")["cases"]
    for family, group in (("vehicle", {"car"}), ("animal", {"horse", "dog"})):
        members = {c["id"] for c in cases if c["category"] in group}
        summary[family + "_prefix_delta_s"] = distribution(
            [
                r["prefix_delta_s"]
                for r in rows
                if r["id"] in members and "prefix_delta_s" in r
            ]
        )
    args.out.mkdir(parents=True, exist_ok=True)

    def dump(name, data):
        (args.out / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )

    dump("blind_reviews.json", [records[k] for k in sorted(records)])
    dump("feedback_summary.json", summary)

    def table(name, items):
        with (args.out / name).open("w", encoding="utf8", newline="") as f:
            if not items:
                return
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in items for k in r))
            )
            w.writeheader()
            w.writerows(items)

    table("feedback.csv", rows)
    if args.actions:
        with args.actions.open(encoding="utf8", newline="") as f:
            table("event_actions.csv", align(records, csv.DictReader(f)))
    if args.baseline:
        prior = {(r["id"], r["arm"]): r for r in read(args.baseline)}
        changes, dist = incremental(prior, records, ids)
        table("incremental.csv", changes)
        dump("incremental_summary.json", dist)
        verdict = gate(
            {i: prior[i, "agent"] for i in ids},
            {i: records[i, "agent"] for i in ids},
            ids,
        )
        dump("gate.json", verdict)
        if not verdict["eligible_for_review"]:
            raise SystemExit("Candidate blocked, see gate.json")


if __name__ == "__main__":
    main()
