"""Branch from a full-history control at a verified S2. No resampling or release."""

import argparse
from pathlib import Path

from trace_probe import Schedule

from videoedit.experiment import Experiment
from videoedit.generation_protocol import RenderProfile, check, digest, read
from videoedit.media import ordered, write_streams
from videoedit.render import save
from videoedit.replay import confirm_blocks


def preview(folder, k):
    images = sorted((folder / f"b{k:04}/step2").glob("*.jpg"))
    if len(images) != 12:
        raise ValueError("Missing S2 preview")
    return [digest(f) for f in images]


def main():
    from videoedit.adapters.self_forcing import render

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "reply", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--start", required=True, type=int)
    a = parser.parse_args()
    src, out, k = a.control.resolve(), a.out.resolve(), a.start
    probe = read(src / "probe.json")
    task = read(Path(probe["parent"]) / "task.json")
    (timeline,) = probe["plan"]["timeline"]
    end = timeline["last"]
    if not 2 <= k < end <= task["blocks"] or timeline != {
        "first": 1,
        "last": end,
        "prompt": task["prompt"],
        "seed": task["seed"],
    }:
        parser.error("Invalid source or cutoff")
    for i in range(k, end + 1):
        e = read(src / f"b{i:04}/events.json")
        if e["history"] != "full" or e["edits"] or e["seed"] != task["seed"]:
            parser.error("Require a full-history unedited continuation")
    evidence = preview(src, k)
    answer = read(a.reply)
    cfg = Experiment.parse(
        Path(__file__).resolve().parents[2] / "examples/generation/scenery.json"
    )
    check(
        answer,
        "predict",
        k,
        end,
        task["director_category"],
        2,
        RenderProfile(**task["profile"]),
        experiment=cfg,
        request=task["goal"],
    )
    if answer["action"] != "edit":
        parser.error("Expected an active program")
    out.mkdir(parents=True, exist_ok=False)
    for i in range(1, k):
        block = f"b{i:04}"
        (out / block).symlink_to(
            (src / block).resolve(strict=True), target_is_directory=True
        )
    edit = {"block": k, "step": 2, "program": answer["program"]}
    plan = {"start": k, "timeline": [timeline], "edits": [edit]}
    task.update(
        blocks=end,
        previews=[2],
        experiment={"history_tools": ["scene"], "scene_gain": 0.82},
    )
    save(
        out / "probe.json",
        {
            "kind": "scenery",
            "parent": probe["parent"],
            "plan": plan,
            "control": digest(src / "probe.mp4"),
            "s2": evidence,
            "reply": answer,
        },
    )
    render(task, plan, out, prefix=src, controller=Schedule({1: "full"}))
    verified = confirm_blocks(src, out, k, render_dirs=True)
    if preview(out, k) != evidence:
        raise ValueError("Wrong S2 input")
    for i in range(k, end + 1):
        event = read(out / f"b{i:04}/events.json")
        before = read(src / f"b{i:04}/events.json")
        if any(
            event[key] != before[key]
            for key in ("kept", "seed", "history", "prompt_key", "steps")
        ):
            raise ValueError("Different sampling conditions")
        if i == k:
            (actual,) = event["edits"]
            if (
                actual["program"] != edit["program"]
                or actual["step"] != 2
                or actual["latent_rms"] <= 0
            ):
                raise ValueError("Unverified program")
        elif event["edits"]:
            raise ValueError("Unexpected later intervention")
    movie = out / "probe.mp4"
    write_streams([ordered(out, [9] + [12] * (end - 1))], movie, task["fps"], None)
    save(
        out / "result.json",
        {
            "seed": task["seed"],
            "start": k,
            "end": end,
            "verified": verified,
            "s2": evidence,
            "reply": answer,
            "actual": actual,
            "control": digest(src / "probe.mp4"),
            "sha256": digest(movie),
        },
    )


if __name__ == "__main__":
    main()
