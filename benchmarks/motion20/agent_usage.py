"""Accounting for independent generator sessions, with no prompt or raw event export."""

import argparse
import csv
import json
from pathlib import Path


def counts(u):
    i, o = u["input_tokens"], u["output_tokens"]
    c, r = u.get("cached_input_tokens", 0), u.get("reasoning_output_tokens", 0)
    if not (0 <= c <= i and 0 <= r <= o and u.get("total_tokens", i + o) == i + o):
        raise ValueError("Unexpected usage accounting")
    return {
        "input": i,
        "cached": c,
        "uncached": i - c,
        "output": o,
        "reasoning": r,
        "total": i + o,
    }


def historical(log, key, work):
    jobs = {d.name for d in work.glob("j*") if d.is_dir() and len(d.name) == 17}
    if not jobs:
        raise ValueError("No matching job receipts")
    start, finish, usage = [], [], None
    found = set()
    with log.open("rb") as f:
        meta = json.loads(next(f))["payload"]
        if meta.get("agent_path") != "/root/" + key:
            raise ValueError("Require a dedicated generator session")
        for row in f:
            if b'"response_item"' in row[:128]:
                for job in jobs - found:
                    if job.encode() in row:
                        found.add(job)
            if b'"event_msg"' not in row[:128]:
                continue
            ev = json.loads(row)["payload"]
            if ev["type"] == "task_started":
                start.append(ev["turn_id"])
            if ev["type"] == "task_complete":
                finish.append((ev["turn_id"], ev["duration_ms"]))
            if ev["type"] == "token_count" and ev.get("info"):
                usage = ev["info"]["total_token_usage"]
    if (
        not found
        or len(start) != 1
        or len(finish) != 1
        or finish[0][0] != start[0]
        or not usage
    ):
        raise ValueError(f"Unmatched receipts or incomplete turn for {key}")
    return dict(
        run=key,
        jobs_matched=len(found),
        jobs=len(jobs),
        seconds=finish[0][1] / 1000,
        **counts(usage),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sessions", type=Path)
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    rows = []
    for num in range(1, 7):
        key = f"p{num:02}"
        logs = []
        for log in a.sessions.glob("*.jsonl"):
            with log.open("rb") as f:
                header = json.loads(next(f))["payload"]
            if header.get("agent_path") == "/root/" + key:
                logs.append(log)
        if len(logs) != 1:
            raise ValueError(f"Expected a distinct session for {key}")
        rows.append(historical(logs[0], key, a.work / key))
    with a.out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
