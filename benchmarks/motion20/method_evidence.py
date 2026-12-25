"""Collect selected-branch histories and validate video hashes independently of the Agent."""

import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def collect(root):
    data = root / "data"
    task = load(root / "task.json")
    final = load(data / "final.json")
    if (
        task != load(data / "task.json")
        or task["audit"]
        or final["used"] != load(data / "usage.json")
        or final["used"] > task["limit"]
    ):
        raise ValueError("Invalid task or budget receipt")
    branches = {file.parent.name: load(file) for file in data.glob("*/branch.json")}
    owners = branches[final["name"]]["owners"]
    if len(owners) != task["blocks"]:
        raise ValueError("Incomplete branch")
    for name, branch in branches.items():
        prefix = branches[branch["source"]]["owners"] if branch["source"] else []
        lo = branch["start"] - 1
        if branch["owners"] != prefix[:lo] + [name] * (branch["end"] - lo):
            raise ValueError("Broken branch ancestry")
    traces, costs = (
        [],
        {
            "computed": final["used"],
            "extra_prefill": 0,
            "extra_predictions": 0,
            "rgb": 0,
            "latent": 0,
        },
    )
    outputs = {}
    for file in data.glob("*/b*/trace.json"):
        tr = load(file)
        branch = file.parent.parent.name
        if tr["seed"] != task["seed"] or file.parent.name != f"b{tr['block']:04}":
            raise ValueError("Mismatched output trace")
        outputs.setdefault(branch, {})[str(tr["block"])] = [tr["rgb"], tr["latent"]]
        meta = tr.get("intervention", {})
        for item in ("extra_predictions", "extra_prefill"):
            costs[item] += meta.get(item, 0)
        for edit in tr["edits"]:
            costs[edit["kind"]] += 1
    for b, name in enumerate(owners, 1):
        tr = load(data / name / f"b{b:04}" / "trace.json")
        ids = list(range(1, b)) if b <= 7 else [1, *range(b - 5, b)]
        selected = tr.get("intervention", {}).get("read", ids)
        if any(i < 1 or i >= b for i in selected):
            raise ValueError("Acausal history")
        if (
            tr["block"] != b
            or tr["seed"] != task["seed"]
            or (tr["history"] != [traces[i - 1]["latent"] for i in selected])
        ):
            raise ValueError("History mismatch")
        traces.append(tr)
    events = [json.loads(e) for e in (data / "events.jsonl").read_text().splitlines()]
    if len([e for e in events if e["kind"] == "compute"]) != final["used"]:
        raise ValueError("Charge mismatch")
    return {
        "task": task,
        "selection": final,
        "branches": branches,
        "cost": costs,
        "outputs": outputs,
        "trace": traces,
        "sha256": hashlib.sha256((data / "final.mp4").read_bytes()).hexdigest(),
    }


def export_candidates(root, dest, record):
    """Re-encode every complete path from the saved arrays without diffusion."""
    from videoedit.free.session import Session, name_of

    session = Session(root / "data", record["task"], None)
    paths = [
        name_of(k)
        for k, v in record["branches"].items()
        if v["end"] == record["task"]["blocks"]
    ]
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in paths:
        file = dest / (name + ".mp4")
        session.export(name, file)
        hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    if hashes[record["selection"]["name"]] != record["sha256"]:
        raise ValueError("Re-export did not reproduce the original submission")
    (dest / "hashes.json").write_text(json.dumps(hashes), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--export-candidates", type=Path)
    args = p.parse_args()
    record = collect(args.root)
    if args.export_candidates:
        export_candidates(args.root, args.export_candidates, record)
    else:
        print(json.dumps(record))
