"""Counterfactual timing control for one realized S2 action. Never a live/released run."""

import argparse
import subprocess
import sys
from pathlib import Path

from videoedit.generation_protocol import digest, read
from videoedit.render import save
from videoedit.replay import confirm_blocks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("block", type=int)
    cli.add_argument("arm", choices=["off", "same", "late", "pixels", "history"])
    cli.add_argument("--end", type=int, default=12)
    a = cli.parse_args()
    render = a.source / "render"
    task = read(render / "task.json")
    b = a.block
    if (
        not 2 <= b <= a.end - 3
        or task["experiment"]["scene_gain"] != 0.82
        or task["experiment"]["pixel_gain"] != 1
    ):
        cli.error("Expected a four-block window and the reference renderer profile")
    p = render / f"b{b:04}"
    prev = read(render / f"b{b - 1:04}" / "review.json")
    event = read(p / "events.json")
    if read(p / "review.json")["action"] not in ("continue", "finish") or event[
        "history"
    ] not in ("full", "scene"):
        cli.error("Require an accepted source block using full or scene history")
    (edit,) = event["edits"]
    if edit["step"] != 2 or event["seed"] != task["seed"]:
        cli.error("Expected one same-seed S2 edit")
    if a.arm in ("history", "pixels") and event["history"] != "scene":
        cli.error("Component ablation requires a joint intervention")
    action = {
        "block": b,
        "scene": event["history"] == "scene" and a.arm != "pixels",
        "program": edit["program"] if a.arm != "history" else "",
    }
    decision = {
        "original_forecast": prev["forecast"],
        "actions": [] if a.arm == "off" else [action],
    }
    path = a.out.with_suffix(".control.json")
    if path.exists() or a.out.exists():
        cli.error("Use a fresh directory")
    save(path, decision)
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("future_probe.py")),
        str(a.source),
        str(path),
        str(a.out),
        "--realized",
        "--sha256",
        digest(path),
        "--cut",
        str(b - 1),
        "--end",
        str(a.end),
        "--shift",
        str(int(a.arm == "late")),
    ]
    subprocess.run(cmd, check=True)
    confirmed = confirm_blocks(
        render, a.out, b + int(a.arm == "same"), render_dirs=True
    )
    save(
        a.out / "timing.json",
        {
            "arm": a.arm,
            "verified_through": confirmed[-1],
            "source_block": b,
            "program_seen_at": "S2",
            "source_event_sha256": digest(p / "events.json"),
            "movie_sha256": digest(a.out / "probe.mp4"),
        },
    )


if __name__ == "__main__":
    main()
