"""Paired native diffusion control and synchronized, full-length release."""

import argparse
from pathlib import Path

from .generation_protocol import digest, read, verify_generation
from .media import export, ordered, write_streams
from .render import dispatch, save


def validate_pair(raw, directed):
    for key in ("adapter", "task", "lengths", "timeline"):
        if raw[key] != directed[key]:
            raise ValueError(f"Pair differs in {key}")
    if raw["branch"] != {"id": "baseline", "start": 1} or raw["parent"] is not None:
        raise ValueError("Control must be a fresh unmodified render")
    if raw["adapter"] != "self_forcing" or directed["branch"]["id"] != "active":
        raise ValueError("Expected a native directed run")
    task = raw["task"]
    if any(
        (part["prompt"], part["seed"]) != (task["prompt"], task["seed"]) for part in raw["timeline"]
    ):
        raise ValueError("Unexpected prompt or seed change")


def revisions(rendered, report, path):
    """All rejected attempts paired with their single same-noise revision, half speed."""
    if not report["revised_blocks"]:
        return False

    def frames(root):
        for b in report["revised_blocks"]:
            yield from sorted((root / f"b{b:04}" / "frames").glob("*.jpg"))

    write_streams(
        [frames(rendered / "discarded"), frames(rendered)],
        path,
        report["fps"] / 2,
        ["REJECTED   /   0.5x", "REVISED   /   0.5x"],
    )
    return True


def compare(run, baseline, dest):
    report = verify_generation(run)
    rendered = run / "render"
    raw = read(baseline / "receipt.json")
    directed = read(rendered / "receipt.json")
    validate_pair(raw, directed)
    task = raw["task"]
    lengths = raw["lengths"]
    fps = task["fps"]
    first_diff = next(
        (
            n
            for n, (a, b) in enumerate(
                zip(ordered(baseline, lengths), ordered(rendered, lengths), strict=True), 1
            )
            if digest(a) != digest(b)
        ),
        None,
    )
    changed = report["edited_blocks"] + [
        x["block"] for x in report["history_calls"] if x["applied"]
    ]
    window = task.get("experiment", {}).get("recent_blocks", 5)
    if window < 5 and task["blocks"] >= window + 3:
        changed.append(window + 3)
    first = min(changed, default=None)
    common = sum(lengths[: first - 1]) if first is not None else sum(lengths)
    dest.mkdir(parents=True, exist_ok=False)
    export([baseline], dest / "original.mp4")
    export(
        [baseline, rendered],
        dest / "comparison.mp4",
        labels=["ORIGINAL   /   Same seed", "AGENT   /   Live control"],
    )
    if revisions(rendered, report, dest / "revisions.mp4"):
        print("Paired discarded drafts and revisions", dest / "revisions.mp4")
    save(
        dest / "pair.json",
        {
            "seed": task["seed"],
            "prompt": task["prompt"],
            "request": task["goal"],
            "settings": task.get("experiment"),
            "fps": fps,
            "lengths": lengths,
            "first_intervention": first,
            "first_nonidentical_jpeg": first_diff,
            "expected_common_frames": common,
            "prefix_matches": first_diff is None or first_diff > common,
            "original_sha256": digest(dest / "original.mp4"),
            "comparison_sha256": digest(dest / "comparison.mp4"),
            "director_report": report,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("dest", type=Path, nargs="?")
    args = p.parse_args()
    if args.dest is None:
        dispatch(read(args.run / "render/task.json"), args.baseline)
    else:
        compare(args.run, args.baseline, args.dest)


if __name__ == "__main__":
    main()
