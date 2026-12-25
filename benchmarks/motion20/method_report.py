"""Recompute paired outcomes from frozen reviews. Keep unsubmitted and unreviewed runs visible."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from method_bench import DIMS, SUITES
from method_judge import protocol, unblind
from method_metrics import events, summary, write_csv
from method_run import cases, read

PAIRS = ("BA", "CA", "DC", "DA")


def clean_frames(b):
    # Time observed before the first sustained serious error, censored at clip end.
    return 381 if b is None else max(0, (b - 1) * 12 - 3)


def coverage(content, log):
    """Count successful computations at each position, including abandoned paths.

    Two descendants using the same saved block count once. Different computations
    can still produce identical images. This is a search diagnostic, not quality.
    """
    horizon = content["task"]["blocks"]
    full = [b["owners"] for b in content["branches"].values() if b["end"] == horizon]
    if not full or any(len(owners) != horizon for owners in full):
        raise ValueError("Incomplete ownership record")
    attempts = [t for t in log if t["kind"] == "compute"]
    by_block = defaultdict(dict)
    for i, t in enumerate(attempts, 1):
        if not t["ok"]:
            continue
        at = by_block[t["block"]]
        if t["branch"] in at:
            raise ValueError("Repeated successful computation of a saved block")
        at[t["branch"]] = i
    if not by_block[horizon]:
        raise ValueError("No completed clip")
    first_full = min(by_block[horizon].values())
    for block, owners in enumerate(zip(*full, strict=True), 1):
        at = by_block[block]
        if not set(owners).issubset(at):
            raise ValueError("Missing computation for a retained block")
        counts = {
            "computed_sources": len(at),
            "full_clip_sources": len(set(owners)),
            "computed_after_first_clip": sum(i > first_full for i in at.values()),
            "budget_left_at_first_clip": content["task"]["limit"] - first_full,
        }
        if "outputs" in content:
            saved = {k: content["outputs"][k][str(block)] for k in at}
            chosen = content["branches"][content["selection"]["name"]]["owners"]
            tr = content["trace"][block - 1]
            if saved[chosen[block - 1]] != [tr["rgb"], tr["latent"]]:
                raise ValueError("Selected block has different output hashes")
            earlier = [saved[k] for k in at if at[k] < at[chosen[block - 1]]]
            counts["matches_earlier_output"] = " ".join(
                f"{e['kind']}@{e['step']}"
                for e in tr["edits"]
                if any(e["target"] == v[int(e["kind"] == "latent")] for v in earlier)
            )
            for i, kind in enumerate(("rgb", "latent")):
                counts[f"distinct_{kind}"] = len({v[i] for v in saved.values()})
                counts[f"full_clip_distinct_{kind}"] = len(
                    {saved[k][i] for k in owners}
                )
        yield counts


def timeline(content):
    """Selected trajectory only. A reread is separate from the primary context."""
    owners = content["branches"][content["selection"]["name"]]["owners"]
    for b, (owner, tr) in enumerate(zip(owners, content["trace"], strict=True), 1):
        if tr["block"] != b:
            raise ValueError("Trace not in block order")
        req = tr.get("intervention", {})
        default = list(range(1, b)) if b <= 7 else [1, *range(b - 5, b)]
        ids = req.get("read", default)
        recent = 0
        while b - recent - 1 >= 1 and b - recent - 1 in ids:
            recent += 1
        alt = req.get("reread", {})
        yield {
            "block": b,
            "first_frame": clean_frames(b) + 1,
            "last_frame": clean_frames(b + 1),
            "branch_change": b > 1 and owner != owners[b - 2],
            "read": " ".join(map(str, ids)),
            "contiguous_recent": recent,
            "alternative_read": " ".join(map(str, alt.get("ids", []))),
            "alternative_steps": " ".join(map(str, alt.get("steps", []))),
            "patched_sites": req.get("patch_kv", {}).get("active", 0),
            "edits": " ".join(f"{e['kind']}@{e['step']}" for e in tr["edits"]),
        }


def pairs(rows):
    results = []
    for current, base in PAIRS:
        r, ref = rows[current], rows[base]
        rank_delta = ref["rank"] - r["rank"]
        results.append(
            {
                "comparison": current + "-" + base,
                "preference": "win"
                if rank_delta > 0
                else "loss"
                if rank_delta < 0
                else "tie",
                "new_severe": r["severe"] and not ref["severe"],
                "fixed_severe": ref["severe"] and not r["severe"],
                "new_sustained": r["first_block"] is not None
                and ref["first_block"] is None,
                "fixed_sustained": ref["first_block"] is not None
                and r["first_block"] is None,
                "opening_error": r["first_block"] == 1 or ref["first_block"] == 1,
                "both_censored": r["first_block"] is None
                and ref["first_block"] is None,
                "pass_delta": int(r["pass"]) - int(ref["pass"]),
                "delta_frames_observed": clean_frames(r["first_block"])
                - clean_frames(ref["first_block"]),
            }
        )
    return results


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for group in {row["scene"], row["split"]}:
            groups[group, row["comparison"], row.get("protocol", "legacy-v1")].append(
                row
            )
    for (group, comparison, rubric), items in sorted(groups.items()):
        # Diagnostic slice only. The opening can itself be affected by the agent.
        later = [x["delta_frames_observed"] for x in items if not x["opening_error"]]
        yield {
            "group": group,
            "comparison": comparison,
            "protocol": rubric,
            "n": len(items),
            **{
                k: sum(x["preference"] == k for x in items)
                for k in ("win", "tie", "loss")
            },
            **{
                k: sum(x[k] for x in items)
                for k in (
                    "new_severe",
                    "fixed_severe",
                    "new_sustained",
                    "fixed_sustained",
                    "opening_error",
                    "pass_delta",
                )
            },
            "median_delta_frames": median(x["delta_frames_observed"] for x in items),
            "mean_delta_frames": mean(x["delta_frames_observed"] for x in items),
            "gained_pass": sum(x["pass_delta"] > 0 for x in items),
            "lost_pass": sum(x["pass_delta"] < 0 for x in items),
            "both_censored": sum(x["both_censored"] for x in items),
            "post_opening_n": len(later),
            "post_opening_delayed": sum(d > 0 for d in later),
            "post_opening_earlier": sum(d < 0 for d in later),
            "post_opening_median_frames": median(later) if later else None,
            "post_opening_mean_frames": mean(later) if later else None,
        }


def scores(root, key, participants):
    path = root / "benchmarks" / ("score" + key) / "scores.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    expected = {
        (key + a, name)
        for a, row in participants.items()
        if row["submitted"]
        for name in SUITES
    }
    if len(rows) != len(expected) or {(r["id"], r["suite"]) for r in rows} != expected:
        raise ValueError("Missing, duplicate or unexpected metric")
    for r in rows:
        if participants[r["id"][-1]]["sha256"] != r["sha256"]:
            raise ValueError("Evaluation and receipt disagree")
    return rows


def images(session_root, key):
    if not session_root or not key:
        return None
    files = list(session_root.glob("*/*/*/rollout-*-" + key + ".jsonl"))
    if len(files) != 1:
        return None
    count = 0
    with files[0].open("rb") as f:
        if json.loads(next(f))["payload"]["id"] != key:
            raise ValueError("Unmatched session")
        for raw in f:
            if b'"response_item"' not in raw[:130] or b'"input_image"' not in raw:
                continue
            event = json.loads(raw)["payload"]
            if event["type"] in ("custom_tool_call_output", "function_call_output"):
                out = event.get("output")
                if isinstance(out, list):
                    count += sum(x.get("type") == "input_image" for x in out)
    return count


def report(root, dest, sessions=None):
    entries = cases()
    by_case = defaultdict(dict)
    trials, reviews, comparisons, metrics, assessors = [], [], [], [], []
    blocks = []
    for receipt in sorted(root.glob("*/receipt.json")):
        record = read(receipt)
        key, arm = record["case"], record["arm"]
        source = entries[key]
        if (source["prompt"], source["seed"]) != (
            record["task"]["prompt"],
            record["task"]["seed"],
        ) or receipt.parent.name != key + arm:
            raise ValueError("Unexpected assignment")
        case = {
            "case": key,
            "split": "motion20" if key.startswith("m") else "novel",
            "scene": source.get("scene", key[:-1]),
            "seed": source["seed"],
        }
        row = {
            **case,
            **summary(receipt.parent),
            "images": images(sessions, record["agent"].get("session")),
        }
        trials.append(row)
        if row["submitted"]:
            evidence = read(receipt.parent / "evidence.json")
            search = coverage(evidence, events(receipt.parent / "events.jsonl"))
            blocks.extend(
                {**case, "arm": arm, **t, **s}
                for t, s in zip(timeline(evidence), search, strict=True)
            )
        by_case[key][arm] = row
        if len(by_case[key]) < 4:
            continue
        metrics.extend(scores(root, key, by_case[key]))
        for n in (1, 2):
            folder = root / "review" / key / f"independent{n}"
            if not (folder / "sealed.json").exists():
                continue
            results = unblind(root, key, n)
            reviewed_case = {**case, "protocol": protocol(folder)}
            usage = read(folder / "usage.json")
            assessors.append(
                {
                    **reviewed_case,
                    "review": n,
                    "seconds": round(usage["end"] - usage["start"], 3),
                    "images": images(sessions, usage.get("session")),
                    **usage.get("tokens", {}),
                }
            )
            for a, rating in results.items():
                reviews.append({**reviewed_case, "review": n, "arm": a, **rating})
            if n == 1:
                comparisons.extend({**reviewed_case, **p} for p in pairs(results))
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("generation", trials),
        ("timeline", blocks),
        ("reviews", reviews),
        ("verification", assessors),
        ("paired", comparisons),
        ("outcomes", list(aggregate(comparisons))),
        ("scores", metrics),
    ]:
        if rows:
            write_csv(dest / (name + ".csv"), rows)
    for split in ("motion20", "novel"):
        for arm in "ABCD":
            data = [t for t in trials if t["split"] == split and t["arm"] == arm]
            if not data:
                continue
            active = defaultdict(list)
            for x in reviews:
                if x["review"] == 1 and x["split"] == split and x["arm"] == arm:
                    active[x["protocol"]].append(x)
            print(
                split,
                arm,
                "submitted",
                sum(x["submitted"] for x in data),
                "/",
                len(data),
                "median s",
                round(median(x["agent_seconds"] for x in data), 1),
            )
            for rubric, rows in active.items():
                print(
                    "  ",
                    rubric,
                    "pass",
                    sum(x["pass"] for x in rows),
                    "/",
                    len(rows),
                    "reviewed",
                    "severe",
                    sum(x["severe"] for x in rows),
                )
    changes = []
    for p in comparisons:
        current, base = p["comparison"].split("-")
        for suite in SUITES:
            by_id = {r["id"]: r for r in metrics if r["suite"] == suite}
            if p["case"] + base not in by_id:
                continue
            changes.append(
                {
                    **p,
                    "suite": suite,
                    **{
                        dim + "_pp": 100
                        * (
                            float(by_id[p["case"] + current][dim])
                            - float(by_id[p["case"] + base][dim])
                        )
                        for dim in DIMS
                    },
                }
            )
    if changes:
        write_csv(dest / "metric_deltas.csv", changes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument(
        "--sessions",
        type=Path,
        help="Optional local session archive for counting observed images",
    )
    args = cli.parse_args()
    report(args.root, args.dest, args.sessions)
