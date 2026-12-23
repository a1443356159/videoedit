"""Measure persistence. Freeze the observed branch and run its suffix without edits."""

import argparse
from pathlib import Path

from trace_probe import Schedule

from videoedit.generation_protocol import digest, read
from videoedit.media import ordered, write_streams
from videoedit.render import save


def main():
    from videoedit.adapters.self_forcing import render

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prefix", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--end", type=int, default=32)
    args = p.parse_args()
    src = args.source.resolve() / "render"
    task = read(src / "task.json")
    prefix = args.prefix.resolve()
    parent = read(prefix / "probe.json")
    if parent["kind"] not in ("prevention", "rollback", "second", "controlled_probe"):
        p.error("Expected a completed motion probe")
    (item,) = parent["plan"]["timeline"]
    cut = item["last"]
    if not (
        item["first"] == 1
        and item["prompt"] == task["prompt"]
        and item["seed"] == task["seed"]
        and cut < args.end <= task["blocks"]
    ):
        p.error("Unmatched prompt, seed or duration")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for b in range(1, cut + 1):
        name = f"b{b:04}"
        (out / name).symlink_to(
            (prefix / name).resolve(strict=True), target_is_directory=True
        )
    task.update(blocks=args.end, previews=[], experiment={})
    branch = {"start": cut + 1, "edits": [], "timeline": [dict(item, last=args.end)]}
    save(
        out / "probe.json",
        {
            "kind": "persistence",
            "parent": str(prefix),
            "input_sha256": digest(prefix / "probe.mp4"),
            "plan": branch,
        },
    )
    render(task, branch, out, prefix=prefix, controller=Schedule({1: "full"}))
    for b in range(cut + 1, args.end + 1):
        row = read(out / f"b{b:04}/events.json")
        if row["seed"] != task["seed"] or row["history"] != "full" or row["edits"]:
            raise RuntimeError(f"Unexpected change at {b}")
    write_streams(
        [ordered(out, [9] + [12] * (args.end - 1))],
        out / "probe.mp4",
        task["fps"],
        None,
    )


if __name__ == "__main__":
    main()
