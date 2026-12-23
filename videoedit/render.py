"""Render a baseline or an approved branch in a fresh directory."""

import argparse
import hashlib
import importlib
import json
import os
import shutil
from pathlib import Path


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load(path):
    return Path(path).read_text(encoding="utf-8-sig")


def dispatch(
    task,
    out,
    adapter="self_forcing",
    parent=None,
    plan=None,
    branch_id=None,
    controller=None,
):
    out = Path(out).resolve()
    if adapter == "self_forcing":
        module = importlib.import_module("videoedit.adapters.self_forcing")
    else:
        module = importlib.import_module(adapter)
    branch = {"id": "baseline", "start": 1}
    prior = None
    if controller is not None:
        if plan or branch_id or adapter != "self_forcing":
            raise ValueError("Active mode requires a native adapter without candidate branches")
        branch = {"id": "active", "start": min(controller.blocks) if parent else 1}
        if parent:
            parent = Path(parent).resolve()
            prior = json.loads(load(parent / "receipt.json"))
            if prior["task"] != task or prior["adapter"] != adapter:
                raise ValueError("Parent backend or task mismatch")
            from .timeline import from_receipt

            if any(
                p["seed"] != task["seed"] or p["prompt"] != task["prompt"]
                for p in from_receipt(prior)
            ):
                raise ValueError("Active mode requires unchanged base seed and prompt")
    elif parent:
        from .contracts import check_plan, expand

        parent = Path(parent).resolve()
        prior = json.loads(load(parent / "receipt.json"))
        if prior["task"] != task or prior["adapter"] != adapter:
            raise ValueError("Parent backend or task mismatch")
        from .timeline import from_receipt

        source_task = dict(task)
        if adapter != "self_forcing":
            source_task.setdefault("capabilities", {})
        if adapter == "self_forcing" and prior["branch"]["id"] != "baseline":
            source_task["current_schedule"] = from_receipt(prior)
        check_plan(plan, source_task)
        branch = next((b for b in plan["branches"] if b["id"] == branch_id), None)
        if branch is None:
            raise ValueError("No matching branch")
        branch = expand(branch)
    elif plan or branch_id:
        raise ValueError("A fork needs a completed parent")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "task.json", task)
    save(out / "branch.json", branch)
    if parent:
        for i in range(1, branch["start"]):
            name = f"b{i:04}"
            source = (parent / name).resolve(strict=True)
            if os.name == "nt":
                shutil.copytree(source, out / name)
            else:
                (out / name).symlink_to(source, target_is_directory=True)
    timeline = None
    if adapter == "self_forcing":
        from .timeline import from_receipt, resolve

        timeline = resolve(task, branch, from_receipt(prior) if prior else None)
        module.render(task, dict(branch, timeline=timeline), out, parent, controller=controller)
        if controller is not None:
            branch["edits"] = [
                {k: item[k] for k in ("block", "step", "program")}
                for item in controller.memory
                if item["action"] == "edit"
            ]
            save(out / "branch.json", branch)
    else:
        module.render(task, branch, out, parent)
    lengths = []
    for b in range(1, task["blocks"] + 1):
        frames = sorted((out / f"b{b:04}" / "frames").glob("*.jpg"))
        if not frames:
            raise ValueError(f"Missing block {b}")
        lengths.append(len(frames))
    if prior and lengths != prior["lengths"]:
        raise ValueError("Candidate has a different duration or block alignment")
    save(
        out / "receipt.json",
        {
            "task": task,
            "branch": branch,
            "adapter": adapter,
            "lengths": lengths,
            "parent": os.path.relpath(parent, out) if parent else None,
            "timeline": timeline,
            "plan_hash": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            if plan
            else None,
        },
    )


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("task")
    a.add_argument("out")
    a.add_argument("--adapter", default="self_forcing")
    a.add_argument("--parent")
    a.add_argument("--plan")
    a.add_argument("--branch")
    q = a.parse_args()
    dispatch(
        json.loads(load(q.task)),
        q.out,
        q.adapter,
        q.parent,
        json.loads(load(q.plan)) if q.plan else None,
        q.branch,
    )


if __name__ == "__main__":
    main()
