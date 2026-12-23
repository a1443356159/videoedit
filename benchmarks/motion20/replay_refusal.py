"""Recreate a terminal guarded draft, verify every terminal frame, then run unassisted."""

import argparse
from pathlib import Path

from trace_probe import Schedule

from videoedit.generation_protocol import digest, read
from videoedit.media import ordered, write_streams
from videoedit.render import save


def main():
    from videoedit.adapters.self_forcing import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--end", type=int, default=12)
    q = parser.parse_args()
    row = read(q.run / "timeline.json")[-1]
    src = q.run.resolve() / "render"
    task = read(src / "task.json")
    k = row["block"]
    if (
        row["phase"] != "review"
        or row["action"] not in ("rollback", "abort")
        or not 1 <= k < q.end <= task["blocks"]
    ):
        parser.error("Expected an interrupted guarded draft with room to continue")
    event = read(src / f"b{k:04}/events.json")
    cfg = task["experiment"]
    mode = event["history"]
    if mode not in ("scene", "full"):
        parser.error("Only full and scene history are supported at this cutoff")
    task.update(
        blocks=q.end,
        previews=[],
        experiment={
            "history_tools": ["scene"],
            "scene_gain": cfg["scene_gain"],
            "pixel_gain": cfg["pixel_gain"],
            "recent_blocks": cfg["recent_blocks"],
            "pixel_tools": cfg["pixel_tools"],
            "edit_steps": cfg["edit_steps"],
            "start_block": cfg["start_block"],
        },
    )
    plan = {
        "start": k,
        "timeline": [
            {"first": 1, "last": q.end, "seed": task["seed"], "prompt": task["prompt"]}
        ],
        "edits": [
            {"block": k, "step": e["step"], "program": e["program"]}
            for e in event["edits"]
        ],
    }
    out = q.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for b in range(1, k):
        key = f"b{b:04}"
        (out / key).symlink_to(src / key, target_is_directory=True)
    render(task, plan, out, prefix=src, controller=Schedule({1: mode}))
    lengths = [9] + [12] * (k - 1)
    visible = [digest(f) for f in ordered(src, lengths)]
    if [digest(f) for f in ordered(out, lengths)] != visible:
        raise RuntimeError("Rejected input did not replay exactly")
    for b in range(k + 1, q.end + 1):
        r = read(out / f"b{b:04}/events.json")
        if r["history"] != "full" or r["edits"] or r["seed"] != task["seed"]:
            raise RuntimeError("Unexpected suffix intervention")
    save(
        out / "probe.json",
        {
            "kind": "unassisted_after_refusal",
            "plan": plan,
            "verified_frames": len(visible),
            "action": row["action"],
            "history": mode,
        },
    )
    write_streams(
        [ordered(out, [9] + [12] * (q.end - 1))], out / "probe.mp4", task["fps"], None
    )


if __name__ == "__main__":
    main()
