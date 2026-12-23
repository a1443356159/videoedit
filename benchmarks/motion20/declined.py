"""Keep the rejected draft and same-seed control separate from verified releases."""

import argparse
from pathlib import Path

from videoedit.generation_protocol import digest, read
from videoedit.media import export, ordered, write_streams
from videoedit.render import save


def declined(run, baseline, dest):
    log = read(run / "timeline.json")
    render = run / "render"
    task = read(render / "task.json")
    control = read(baseline / "receipt.json")
    end = log[-1]
    if (
        read(run / "failed.json")["error"] != "RuntimeError"
        or end["phase"] != "review"
        or end["action"] != "abort"
        or (run / "manifest.json").exists()
        or control["task"] != task
        or control["branch"] != {"id": "baseline", "start": 1}
        or control["parent"] is not None
    ):
        raise ValueError("Expected a director refusal and same-task native control")
    n = end["block"]
    lengths = control["lengths"][:n]
    if not 1 <= n <= len(control["lengths"]):
        raise ValueError("Invalid terminal block")
    dest.mkdir(parents=True, exist_ok=False)
    export([baseline], dest / "original.mp4")
    write_streams(
        [ordered(baseline, lengths), ordered(render, lengths)],
        dest / "declined.mp4",
        task["fps"],
        ["ORIGINAL   /   Same seed", f"UNRELEASED   /   Stopped at B{n}"],
    )
    save(
        dest / "declined.json",
        {
            "seed": task["seed"],
            "prompt": task["prompt"],
            "fps": task["fps"],
            "block": n,
            "frames": sum(lengths),
            "assessment": end["assessment"],
            "timeline_sha256": digest(run / "timeline.json"),
            "original_sha256": digest(dest / "original.mp4"),
            "declined_sha256": digest(dest / "declined.mp4"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "baseline", "dest"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    declined(args.run, args.baseline, args.dest)
