"""Same-noise intervention study. Outputs are diagnostic probes, never agent releases."""

import argparse
from pathlib import Path

from videoedit.generation_protocol import read
from videoedit.media import ordered, write_streams
from videoedit.render import save


def main():
    from videoedit.adapters.self_forcing import render

    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument(
        "--prefix-probe", type=Path, help="Extend a same-task diagnostic trace"
    )
    p.add_argument(
        "--at", type=int, help="First edit, independent of the common prefix"
    )
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--program")
    p.add_argument("--step", type=int, default=2, choices=(2, 3))
    q = p.parse_args()
    src, out = q.parent.resolve() / "render", q.out.resolve()
    task = read(src / "task.json")
    if q.prefix_probe:
        trace = read(q.prefix_probe / "probe.json")
        if (
            trace["kind"] != "action_ablation"
            or Path(trace["source"]).resolve() != src
            or trace["plan"]["timeline"]
            != [
                {
                    "first": 1,
                    "last": q.start - 1,
                    "prompt": task["prompt"],
                    "seed": task["seed"],
                }
            ]
        ):
            p.error("Prefix probe does not match the requested task and boundary")
        src = q.prefix_probe.resolve()
    at = q.start if q.at is None else q.at
    if not (
        1 <= q.start <= at <= q.stop <= task["blocks"]
        and 0 <= q.count <= q.stop - at + 1
    ):
        p.error("Invalid intervention window")
    if bool(q.program) != bool(q.count):
        p.error("Specify both program and a positive count for the intervention")
    out.mkdir(parents=True, exist_ok=False)
    for b in range(1, q.start):
        d = f"b{b:04}"
        (out / d).symlink_to((src / d).resolve(strict=True), target_is_directory=True)
    task.update(blocks=q.stop, previews=[q.step])
    plan = {
        "start": q.start,
        "timeline": [
            {"first": 1, "last": q.stop, "prompt": task["prompt"], "seed": task["seed"]}
        ],
        "edits": [
            {"block": b, "step": q.step, "program": q.program}
            for b in range(at, at + q.count)
        ],
    }
    save(
        out / "probe.json",
        {"kind": "controlled_probe", "source": str(src), "plan": plan},
    )
    render(task, plan, out, prefix=src)
    lengths = [9] + [12] * (q.stop - 1)
    write_streams([ordered(out, lengths)], out / "probe.mp4", task["fps"], None)


if __name__ == "__main__":
    main()
