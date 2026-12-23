"""Generate the native controls and evaluate either arm of Motion20 on the render host."""

import argparse
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from videoedit.experiment import Experiment
from videoedit.generation_protocol import RenderProfile, read
from videoedit.render import dispatch

HERE = Path(__file__).resolve().parent


def make_task(spec, case, config):
    profile = RenderProfile()
    exp = Experiment.parse(config)
    if not exp.literal_prompt or profile.fps != spec["fps"]:
        raise ValueError("Requires the literal prompt and native frame rate")
    return {
        "id": "directed",
        "experiment": exp.data(),
        "director": {"kind": "mailbox"},
        "goal": case["prompt"],
        "prompt": case["prompt"],
        "seed": case["seed"],
        "blocks": spec["blocks"],
        "profile": asdict(profile),
        "fps": profile.fps,
        "previews": [2, 3],
        "director_category": case["category"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("original", "agent"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--index", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run", type=Path, help="Specific completed director run")
    args = parser.parse_args()
    spec = read(HERE / "cases.json")
    if args.index is None or not 1 <= args.index <= len(spec["cases"]):
        parser.error("Specify a 1-based --index or SLURM_ARRAY_TASK_ID")
    case = spec["cases"][args.index - 1]
    task = make_task(spec, case, args.config or HERE.parents[1] / spec["config"])
    key = case["id"]
    if args.arm == "original":
        folder = args.root / "raw" / key
        folder.parent.mkdir(parents=True, exist_ok=True)
        if not folder.exists():
            dispatch(task, folder)
    else:
        if args.run:
            run = args.run
        else:
            (run,) = [p.parent for p in (args.root / "runs" / key).glob("*/manifest.json")]
        folder = run / "render"
    if read(folder / "receipt.json")["task"] != task:
        raise ValueError(f"{key} task differs from the pre-set configuration")
    scores = args.root / "scores"
    scores.mkdir(exist_ok=True)
    dest = scores / f"{key}-{args.arm}.json"
    tmp = dest.with_suffix(".tmp")
    subprocess.run(
        [sys.executable, "-m", "videoedit.shot_metrics", str(folder), str(tmp), "--contact"],
        check=True,
    )
    tmp.replace(dest)
    print(key, args.arm, read(dest)["all"])


if __name__ == "__main__":
    main()
