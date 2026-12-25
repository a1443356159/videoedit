"""Validate generator outputs, summarize selected actions and account for every attempt."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from method_run import checked


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def events(file):
    if not file.exists():
        return []
    return [json.loads(x) for x in file.read_text(encoding="utf8").splitlines() if x]


def download(folder, host, script):
    meta = load(folder / "receipt.json")
    data = folder / "evidence.json"
    if meta.get("selection") and not data.exists():
        import re

        path = meta["path"]
        if any(
            ".." in x or not re.fullmatch("[a-zA-Z0-9._/-]+", x) for x in (path, script)
        ):
            raise ValueError("Unsafe paths")
        raw = checked(
            "ssh",
            "-oBatchMode=yes",
            host,
            f"cd longvideo_repair && .venv/bin/python {script} {path}",
        )
        data.write_text(json.dumps(json.loads(raw)), encoding="utf8")


def decisions(content, evs):
    """Observable search behavior, without inferring why a branch was selected."""
    branches = content["branches"]
    selected = content["selection"]["name"]
    horizon = content["task"]["blocks"]
    attempts = [t for t in evs if t["kind"] == "compute"]
    full = [
        (i, t["branch"])
        for i, t in enumerate(attempts, 1)
        if t["block"] == horizon and t["ok"]
    ]
    names = [name for _, name in full]
    if selected not in names or set(names) != {
        key for key, b in branches.items() if b["end"] == horizon
    }:
        raise ValueError("Completion events do not match branches")
    overlapping = [
        branches[b["source"]]["end"] - b["start"] + 1
        for b in branches.values()
        if b["source"]
        and b["start"] <= b["end"]
        and b["start"] <= branches[b["source"]]["end"]
    ]
    return {
        "opening_attempts": sum(
            b["start"] == 1 and b["end"] > 0 for b in branches.values()
        ),
        "prefix_revisions": len(overlapping),
        "max_revised_blocks": max(overlapping, default=0),
        "complete_candidates": len(full),
        "computed_after_first_full": len(attempts) - full[0][0],
        "selected_completion_index": names.index(selected) + 1,
    }


def summary(folder):
    r = load(folder / "receipt.json")
    a = r["agent"]
    evs = events(folder / "events.jsonl")
    access = events(folder / "access.jsonl")
    metrics = {
        "case": r["case"],
        "arm": r["arm"],
        "seed": r["task"]["seed"],
        "submitted": bool(r.get("selection")),
        "agent_seconds": round(a["end"] - a["start"], 3),
        "request_to_file_seconds": round(r["available"] - r["requested"], 3)
        if r.get("available")
        else None,
        "queue_setup_seconds": round(r["ready"] - r["requested"], 3),
        "block_seconds": round(
            sum(i["seconds"] for i in evs if i["kind"] == "compute"), 3
        )
        if evs
        else None,
        "lookups": len([e for e in access if e["hit"] and e["field"] == "method"]),
        "examples": len([e for e in access if e["hit"] and e["field"] == "example"]),
        **a.get("tokens", {}),
    }
    if not metrics["submitted"]:
        return metrics
    content = load(folder / "evidence.json")
    if (
        content["sha256"] != r["sha256"]
        or hashlib.sha256((folder / "final.mp4").read_bytes()).hexdigest()
        != r["sha256"]
        or content["task"] != r["task"]
        or content["selection"] != r["selection"]
    ):
        raise ValueError(f"Mismatched evidence in {folder}")
    trace = content["trace"]
    owners = content["branches"][r["selection"]["name"]]["owners"]
    metrics.update(content["cost"])
    metrics.update(decisions(content, evs))
    metrics["branches"] = len(content["branches"])
    metrics["retained_branches"] = len(set(owners))
    metrics["unused_blocks"] = metrics["computed"] - len(owners)
    metrics["lookup_keys"] = " ".join(
        e["key"] for e in access if e["hit"] and e["field"] == "method"
    )
    metrics["example_keys"] = " ".join(
        e["key"] for e in access if e["hit"] and e["field"] == "example"
    )
    metrics["edited_blocks"] = sum(bool(t["edits"]) for t in trace)
    for key in ("rgb", "latent"):
        metrics["selected_" + key] = sum(
            e["kind"] == key for t in trace for e in t["edits"]
        )
    metrics["history_changes"] = sum(
        t.get("intervention", {}).get("read", ids) != ids
        for t in trace
        for ids in [
            sorted({1, *range(max(1, t["block"] - 5), t["block"])})
            if t["block"] > 1
            else []
        ]
    )
    for key in ("patch_kv", "reread"):
        metrics["selected_" + key] = sum(
            t.get("intervention", {}).get(key, {}).get("active", 0) > 0 for t in trace
        )
    for op in ("detail", "transfer", "trajectory", "deform"):
        metrics["calls_" + op] = sum(e["kind"] == op for e in evs)
        metrics["on_selected_branch_" + op] = sum(
            e["kind"] == op and "block" in e and owners[e["block"] - 1] == e["branch"]
            for e in evs
        )
    metrics["sha256"] = r["sha256"]
    return metrics


def write_csv(file, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with file.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--host")
    p.add_argument(
        "--script",
        default="agentlab/method1/eval/benchmarks/motion20/method_evidence.py",
    )
    args = p.parse_args()
    rows = []
    for receipt in sorted(args.root.glob("*/receipt.json")):
        if args.host:
            download(receipt.parent, args.host, args.script)
        rows.append(summary(receipt.parent))
    write_csv(args.root / "costs.csv", rows)


if __name__ == "__main__":
    main()
