"""Execute or resume a frozen set of trials. One fresh context per render and per review."""

import argparse
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from method_bench import schedule
from method_judge import judge, unblind
from method_metrics import download, summary, write_csv
from method_run import cases, put, read, run

PILOT = ["m01", "m02", "m03", "m09"]


def validate(a):
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", a.base)
        or not re.fullmatch("[A-Za-z0-9_-]+", a.version)
        or not re.fullmatch("[A-Za-z0-9_-]+", a.eval)
        or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", a.host)
        or len(set(a.keys)) != len(a.keys)
        or not 1 <= a.workers <= 3
    ):
        raise ValueError("Invalid group configuration")
    a.out = a.out.resolve()
    a.out.mkdir(exist_ok=True, parents=True)


def collect(a, case, arm):
    d = a.out / (case + arm)
    run(case, arm, a)
    r = read(d / "receipt.json")
    if r["version"] != a.version or r["case"] != case or r["arm"] != arm:
        raise ValueError("Receipt belongs to another condition")
    if r.get("selection"):
        download(
            d, a.host, a.base + "/" + a.eval + "/benchmarks/motion20/method_evidence.py"
        )
    if r.get("agent", {}).get("exit") and not r.get("selection"):
        raise RuntimeError(
            f"{case}{arm} agent service failed. Check infrastructure before continuing."
        )
    return summary(d)


def evaluate(a, case):
    judge(a.out, case, a.trusted)
    rows = unblind(a.out, case)
    baseline = rows["A"]
    # A sustained violation can be reported without a severe transient, e.g. the
    # wrong camera angle throughout. Preserve both marks and check either risk.
    if any(
        (r["severe"] and not baseline["severe"])
        or (r.get("first_block") is not None and baseline.get("first_block") is None)
        or (baseline.get("pass") and not r.get("pass"))
        for r in rows.values()
    ):
        judge(a.out, case, a.trusted, n=2)
    return rows


def pipeline(a):
    validate(a)
    trial = []
    for key in a.keys:
        arms = list("ABCD")
        random.Random("methods1-" + key).shuffle(arms)
        trial.extend(("generate", key, arm) for arm in arms)
    active = {}
    scoring = {}
    completed = {}
    verdicts = {}
    seen = set()
    failures = []
    with ThreadPoolExecutor(a.workers) as workers, ThreadPoolExecutor(1) as gpu:
        while trial or active or scoring:
            for pool in (active, scoring):
                for future in list(pool):
                    if not future.done():
                        continue
                    kind, key, arm = pool.pop(future)
                    if future.exception():
                        err = {
                            "phase": kind,
                            "case": key,
                            "arm": arm,
                            "error": str(future.exception())[-450:],
                        }
                        print(err, flush=True)
                        failures.append(err)
                        put(a.out / "issues.json", failures)
                        if kind == "generate":
                            trial.clear()
                        continue
                    if kind == "generate":
                        completed[key + arm] = future.result()
                        write_csv(
                            a.out / "costs.csv",
                            [completed[k] for k in sorted(completed)],
                        )
                        if all(key + c in completed for c in "ABCD"):
                            if all(completed[key + c]["submitted"] for c in "ABCD"):
                                trial.insert(0, ("judge", key, ""))
                            if key not in seen:
                                seen.add(key)
                                scoring[
                                    gpu.submit(
                                        schedule,
                                        a.out,
                                        [key],
                                        a.host,
                                        a.base,
                                        "score" + key,
                                        a.eval,
                                    )
                                ] = ("score", key, "")
                    elif kind == "judge":
                        verdicts[key] = future.result()
                        put(a.out / "judgments.json", verdicts)
                    print("completed", kind, key, arm, flush=True)
            if (a.out / "PAUSE").exists():
                trial.clear()
            while trial and len(active) < a.workers:
                kind, key, arm = trial.pop(0)
                call = (
                    workers.submit(collect, a, key, arm)
                    if kind == "generate"
                    else workers.submit(evaluate, a, key)
                )
                active[call] = (kind, key, arm)
            if active or scoring:
                time.sleep(5)
    if failures:
        raise RuntimeError(f"{len(failures)} phases require inspection")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--keys", nargs="+", choices=cases(), default=PILOT)
    p.add_argument("--host", required=True)
    p.add_argument("--base", default="agentlab/method1")
    p.add_argument("--version", default="v1")
    p.add_argument("--eval", default="eval")
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--trusted",
        action="store_true",
        help="Unrestricted Codex CLI only in a trusted local environment",
    )
    p.add_argument("--recover", action="store_true")
    pipeline(p.parse_args())


if __name__ == "__main__":
    main()
