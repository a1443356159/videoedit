"""Ablate decisions in an agent trajectory. No live decisions or release."""

import argparse
from pathlib import Path

from videoedit.experiment import Experiment
from videoedit.generation_protocol import read
from videoedit.media import ordered, write_streams
from videoedit.render import save
from videoedit.replay import confirm_blocks


class Schedule:
    """Replay the accepted action schedule with one intervention changed."""

    def __init__(self, modes):
        self.modes = modes
        self.history = modes[1]

    def wants(self, b, step):
        return False

    def review(self, path, b):
        self.history = self.modes.get(b + 1, "full")
        return True


def main():
    from videoedit.adapters.self_forcing import render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--stop", type=int, required=True)
    ablation = p.add_mutually_exclusive_group()
    ablation.add_argument(
        "--continue-after",
        type=int,
        metavar="BLOCK",
        help="Keep the rendered prefix, disable all actions from the next block",
    )
    ablation.add_argument("--drop-edit", type=int, nargs="+")
    ablation.add_argument("--drop-history", choices=["scene", "clean", "refresh"])
    p.add_argument(
        "--apply-from",
        type=Path,
        help="With --continue-after, replay the next block's pixel action from a paired run",
    )
    ablation.add_argument(
        "--scene-at",
        type=int,
        nargs="+",
        help="Replace the scene guidance schedule, counting target blocks",
    )
    q = p.parse_args()
    src = q.parent.resolve() / "render"
    task = read(src / "task.json")
    if not 1 <= q.stop <= task["blocks"]:
        p.error("Invalid stop")
    if q.scene_at and (
        len(set(q.scene_at)) != len(q.scene_at)
        or any(b < 5 or b > q.stop for b in q.scene_at)
        or "scene" not in task["experiment"]["history_tools"]
    ):
        p.error(
            "Scene requires unique target blocks from 5 through stop and an enabled tool"
        )
    task.update(blocks=q.stop)
    cut = q.continue_after
    if cut is not None and not 0 <= cut < q.stop:
        p.error("The prefix must end before stop")
    if q.apply_from and cut is None:
        p.error("A borrowed action needs an explicit --continue-after prefix")
    modes, edits, changed = {}, [], []
    for b in range(1, q.stop + 1):
        if cut is not None and b > cut:
            modes[b] = "full"
            continue
        event = read(src / f"b{b:04}" / "events.json")
        if event["seed"] != task["seed"] or event["prompt_key"] != "base":
            raise ValueError("Expected the same prompt and seed throughout")
        if cut is not None:
            if not (src / f"b{b:04}" / "latent.pt").is_file():
                p.error("The prefix can only include committed blocks")
            continue
        modes[b] = event["history"]
        if q.scene_at:
            if modes[b] not in ("full", "scene"):
                p.error("Cannot override another history tool")
            modes[b] = "scene" if b in q.scene_at else "full"
            if modes[b] != event["history"]:
                changed.append(b)
        if q.drop_history == modes[b]:
            modes[b] = "full"
            changed.append(b)
        for e in event["edits"]:
            if b in (q.drop_edit or []):
                changed.append(b)
            else:
                edits.append({"block": b, "step": e["step"], "program": e["program"]})
    if (q.drop_history and not changed) or (
        q.drop_edit and sorted(set(q.drop_edit)) != changed
    ):
        p.error("Ablation did not match an action")
    if q.apply_from:
        source = q.apply_from.resolve() / "render"
        other = read(source / "task.json")
        if any(
            other[k] != task[k]
            for k in ("seed", "prompt", "director_category", "experiment", "profile")
        ):
            p.error("Expected a matched source and renderer configuration")
        # Allow the last prefix block itself to differ between the two runs.
        if cut > 1:
            confirm_blocks(src, source, cut, render_dirs=True)
        event = read(source / f"b{cut + 1:04}" / "events.json")
        if (
            event["history"] != "full"
            or event["seed"] != task["seed"]
            or event["prompt_key"] != "base"
            or not event["edits"]
        ):
            p.error("Expected a realized pixel action with standard history")
        edits = [
            {"block": cut + 1, "step": e["step"], "program": e["program"]}
            for e in event["edits"]
        ]
    plan = {
        "start": (cut or 0) + 1,
        "timeline": [
            {"first": 1, "last": q.stop, "prompt": task["prompt"], "seed": task["seed"]}
        ],
        "edits": edits,
    }
    out = q.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # A fixed schedule has no online forecasts or preview requests.
    if task.get("experiment"):
        task["experiment"]["lookahead"] = 0
    if cut is not None:
        for b in range(1, cut + 1):
            name = f"b{b:04}"
            (out / name).symlink_to(
                (src / name).resolve(strict=True), target_is_directory=True
            )
        # Auxiliary history tools have no role after this point.
        if not q.apply_from:
            task["experiment"] = {
                "recent_blocks": Experiment.parse(task.get("experiment")).recent_blocks
            }
        task["previews"] = []
    save(
        out / "probe.json",
        {
            "kind": "action_ablation"
            if cut is None or q.apply_from
            else "uncontrolled_suffix",
            **({"action_source": str(source)} if q.apply_from else {}),
            "source": str(src),
            "plan": plan,
            "changed": changed,
            "history": modes,
        },
    )
    render(
        task,
        plan,
        out,
        prefix=src if cut else None,
        controller=Schedule({1: "full", **modes}),
    )
    verified = confirm_blocks(
        src,
        out,
        cut + 1 if cut is not None else min(changed, default=q.stop + 1),
        render_dirs=True,
    )
    if q.apply_from:
        actual = read(out / f"b{cut + 1:04}" / "events.json")
        if (
            actual["history"] != "full"
            or [
                {"block": cut + 1, "step": e["step"], "program": e["program"]}
                for e in actual["edits"]
            ]
            != edits
        ):
            raise ValueError("Borrowed action was not executed")
        if src == source:
            verified = confirm_blocks(src, out, cut + 2, render_dirs=True)
    save(out / "common.json", {"verified": verified})
    write_streams(
        [ordered(out, [9] + [12] * (q.stop - 1))], out / "probe.mp4", task["fps"], None
    )


if __name__ == "__main__":
    main()
