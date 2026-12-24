"""Dispatch a sealed agent plan on a known prefix. Probe outputs never qualify as releases."""

import argparse
from pathlib import Path

from trace_probe import Schedule

from videoedit.forecast import check_plan, check_programs, valid_block
from videoedit.generation_protocol import digest, read
from videoedit.media import ordered, write_streams
from videoedit.render import save


def validate(plan, category, cut, horizon, repair):
    if repair:
        if set(plan) != {"observed", "axis", "restart", "evidence", "actions"}:
            raise ValueError("Expected a rollback decision")
        k = plan["restart"]
        if (
            not valid_block(plan["observed"], 1, cut)
            or not valid_block(k, 1, plan["observed"])
            or plan["axis"] not in ("view", "framing", "motion")
            or not isinstance(plan["evidence"], str)
            or not plan["evidence"].strip()
        ):
            raise ValueError("Invalid rollback range or missing evidence")
        check_programs(plan["actions"], category, k, cut)
        if not plan["actions"] or plan["actions"][0]["block"] != k:
            raise ValueError("Begin correction at the restart block")
        return k
    check_plan(plan, category, cut, horizon)
    return cut + 1


def main():
    from videoedit.adapters.self_forcing import render

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "plan", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--prefix",
        type=Path,
        help="Alternative full-history control through the cutoff",
    )
    p.add_argument("--scene-anchor", type=int, choices=(0, 3, 4), default=0)
    p.add_argument("--cut", type=int, default=4)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--end", type=int, default=12)
    p.add_argument("--repair", action="store_true")
    p.add_argument(
        "--realized",
        action="store_true",
        help="Retrospective S2 treatment control only",
    )
    p.add_argument(
        "--second", action="store_true", help="Repair the returned rollback trajectory"
    )
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--shift",
        type=int,
        default=0,
        help="Secondary timing control, shift the entire fixed schedule",
    )
    a = p.parse_args()
    source = a.source.resolve() / "render"
    task = read(source / "task.json")
    if (
        not 1 <= a.cut < a.end <= task["blocks"]
        or a.horizon < 1
        or (not a.repair and a.cut + a.horizon > a.end)
    ):
        p.error("Invalid observation window")
    if digest(a.plan) != a.sha256:
        p.error("Changed plan")
    plan = read(a.plan)
    if a.realized:
        if (
            a.repair
            or a.second
            or a.prefix
            or set(plan) != {"original_forecast", "actions"}
        ):
            p.error("Use an observed S2 program for this control")
        start = a.cut + 1
        check_programs(
            plan["actions"], task["director_category"], start, a.cut + a.horizon
        )
    else:
        start = validate(plan, task["director_category"], a.cut, a.horizon, a.repair)
    prefix = source
    if a.second and not (a.repair and a.prefix):
        p.error("Second pass requires a returned rollback prefix")
    if a.prefix:
        prefix = a.prefix.resolve()
        probe = read(prefix / "probe.json")
        if a.second:
            if (
                probe["kind"] != "rollback"
                or probe["cut"] != a.cut
                or probe["plan"]["timeline"]
                != [
                    {
                        "first": 1,
                        "last": a.end,
                        "seed": task["seed"],
                        "prompt": task["prompt"],
                    }
                ]
                or not (prefix / "probe.mp4").is_file()
            ):
                p.error("Not a matched completed rollback")
            previous = [e for e in probe["decision"]["actions"] if e["block"] >= start]
            if previous == plan["actions"]:
                p.error("Unchanged repair")
            probe = read(Path(probe["parent"]) / "probe.json")
        timeline = probe["plan"]["timeline"]
        if (
            probe["kind"] != "controlled_probe"
            or Path(probe["source"]).resolve() != source
            or len(timeline) != 1
            or timeline[0]["prompt"] != task["prompt"]
            or timeline[0]["seed"] != task["seed"]
            or timeline[0]["last"] < a.cut
            or probe["plan"]["edits"]
        ):
            p.error("Control is not a matched unedited continuation")
    actions = [dict(e, block=e["block"] + a.shift) for e in plan["actions"]]
    if a.shift:
        if a.repair or not actions:
            p.error("Can only shift active prospective plans")
        if a.shift < 0:
            # This is a retrospective timing test. It cannot count as an online decision.
            start = min(start, actions[0]["block"])
            if start < 1:
                p.error("Shift precedes the first block")
        check_programs(actions, task["director_category"], start, a.end)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for b in range(1, start):
        d = f"b{b:04}"
        (out / d).symlink_to(
            (prefix / d).resolve(strict=True), target_is_directory=True
        )
    # Only scene and full history can be scheduled in this diagnostic.
    task.update(
        blocks=a.end,
        previews=[2],
        experiment={
            "history_tools": ["scene"],
            "scene_gain": 0.82,
            "scene_anchor": a.scene_anchor,
        },
    )
    modes = {b: "full" for b in range(start, a.end + 1)}
    edits = []
    for e in actions:
        if e["scene"]:
            modes[e["block"]] = "scene"
        if e["program"].strip():
            edits.append({"block": e["block"], "step": 2, "program": e["program"]})
    branch = {
        "start": start,
        "edits": edits,
        "timeline": [
            {"first": 1, "last": a.end, "seed": task["seed"], "prompt": task["prompt"]}
        ],
    }
    save(
        out / "probe.json",
        {
            "kind": "realized_control"
            if a.realized
            else "second"
            if a.second
            else ("rollback" if a.repair else "prevention"),
            "plan_digest": a.sha256,
            "decision": plan,
            "shift": a.shift,
            "cut": a.cut,
            "horizon": a.horizon,
            "parent": str(prefix),
            "plan": branch,
            "modes": modes,
            "scene_anchor": a.scene_anchor,
        },
    )
    controller = Schedule({1: "full", **modes})
    controller.history = modes[start]
    render(task, branch, out, prefix=prefix, controller=controller)
    for b in range(start, a.end + 1):
        event = read(out / f"b{b:04}/events.json")
        expected = [e["program"] for e in edits if e["block"] == b]
        if (
            event["seed"] != task["seed"]
            or event["history"] != modes[b]
            or [e["program"] for e in event["edits"]] != expected
            or any(e["latent_rms"] <= 0 for e in event["edits"])
            or (
                modes[b] == "scene"
                and not any(event.get(f"delta{i}", 0) > 0 for i in (1, 2, 3))
            )
        ):
            raise RuntimeError(f"Missing or changed action at {b}")
    write_streams(
        [ordered(out, [9] + [12] * (a.end - 1))], out / "probe.mp4", task["fps"], None
    )


if __name__ == "__main__":
    main()
