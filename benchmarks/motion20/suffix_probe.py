"""One fresh S2 action on a fixed prefix, followed by an unedited continuation."""

import argparse
from pathlib import Path

from trace_probe import Schedule

from videoedit.generation_protocol import RenderProfile, check, digest, read
from videoedit.media import ordered, write_streams
from videoedit.render import save
from videoedit.replay import confirm_blocks


def main():
    from videoedit.adapters.self_forcing import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("answer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, required=True)
    a = parser.parse_args()
    src = a.parent / "render"
    t = read(src / "task.json")
    k = a.start
    if not 4 <= k <= t["blocks"]:
        parser.error("Expected at least three available prefix blocks")
    for i in range(k, t["blocks"] + 1):
        events = read(src / f"b{i:04}" / "events.json")
        if events["history"] != "full" or (i > k and events["edits"]):
            raise ValueError("This test requires an otherwise unmodified suffix")
    answer = read(a.answer)
    check(
        answer,
        "predict",
        k,
        t["blocks"],
        t["director_category"],
        2,
        RenderProfile(**t["profile"]),
        experiment=t["experiment"],
        request=t["goal"],
    )
    if answer["action"] != "edit":
        raise ValueError("Expected an active correction")
    a.out.mkdir(parents=True, exist_ok=False)
    for i in range(1, k):
        name = f"b{i:04}"
        (a.out / name).symlink_to(
            (src / name).resolve(strict=True), target_is_directory=True
        )
    edit = {"block": k, "step": 2, "program": answer["program"]}
    plan = {
        "start": k,
        "timeline": [
            {"first": 1, "last": t["blocks"], "prompt": t["prompt"], "seed": t["seed"]}
        ],
        "edits": [edit],
    }
    # Full history. No previous material or optical-flow estimates enter this read.
    t["experiment"] = {"history_tools": [], "pixel_gain": t["experiment"]["pixel_gain"]}
    save(a.out / "plan.json", plan)
    render(t, plan, a.out, prefix=src, controller=Schedule({1: "full"}))
    verified = confirm_blocks(src, a.out, k, render_dirs=True)

    def preview(root):
        return [digest(f) for f in sorted((root / f"b{k:04}" / "step2").glob("*.jpg"))]

    values = preview(src)
    if len(values) != 12 or values != preview(a.out):
        raise ValueError("The agent saw a different S2")
    (actual,) = read(a.out / f"b{k:04}" / "events.json")["edits"]
    if (
        actual["program"] != answer["program"]
        or actual["step"] != 2
        or actual["latent_rms"] <= 0
    ):
        raise ValueError("Unexecuted intervention")
    movie = a.out / "probe.mp4"
    write_streams(
        [ordered(a.out, [9] + [12] * (t["blocks"] - 1))], movie, t["fps"], None
    )
    save(
        a.out / "record.json",
        {
            "verified": verified,
            "s2": values,
            "reply": answer,
            "actual": actual,
            "sha256": digest(movie),
        },
    )


if __name__ == "__main__":
    main()
