"""Force one alternative read before S1 on a real failed branch. Stop at S2.
This is a causal engineering test, not a director decision or a released video.
"""

import argparse
from pathlib import Path

from videoedit.generate import TextToVideo
from videoedit.generation_protocol import digest, read
from videoedit.guard import Guard
from videoedit.render import save
from videoedit.tracking import diagnosis


class ObservationComplete(Exception):
    pass


def probe(parent, root, mode):
    import numpy as np
    from PIL import Image

    task = read(parent / "render/task.json")
    repair = read(parent / "rollback.json")
    k = repair["restart"]
    if repair["timeline"] != digest(parent / "timeline.json"):
        raise ValueError("Rollback log changed")
    lessons = read(parent / "lessons.json")
    if lessons[-1] != diagnosis(parent, k):
        raise ValueError("Missing rollback evidence")
    first = next(
        r
        for r in read(parent / "timeline.json")
        if r["block"] == k and r["phase"] == "predict" and r["step"] == 2
    )
    original = read(parent / "requests" / first["key"] / "input.json")
    prior = original["current_history"]
    if mode == prior:
        raise ValueError("Choose a different history intervention")
    report = {
        "kind": "fixed_read_control",
        "seed": task["seed"],
        "block": k,
        "before": original["history_effect"],
        "mode": mode,
    }

    def agent(path):
        info = read(path / "input.json")
        if info["phase"] == "replan":
            if (
                info["current_history"] != prior
                or "diagnosis.jpg" not in info["images"]
            ):
                raise ValueError("Bad restart boundary")
            report["verified"] = read(path.parent.parent / "restored.json")["verified"]
            return {
                "action": "resume",
                "history": mode,
                "reason": "Controlled read ablation",
            }
        if (info["phase"], info["block"], info["step"], info["current_history"]) != (
            "predict",
            k,
            2,
            mode,
        ):
            raise ValueError("History choice missed the first new S2")
        report["after"] = info["history_effect"]
        if report["after"]["mode"] != mode:
            raise ValueError("Unexecuted choice")
        source = parent / "render"
        if (source / "discarded" / f"b{k:04}").exists():
            source = source / "discarded"

        def frames(folder):
            return np.stack(
                [
                    np.asarray(Image.open(f), dtype=np.float32)
                    for f in sorted((folder / f"b{k:04}/step2").glob("*.jpg"))
                ]
            )

        diff = frames(source) - frames(path.parent.parent / "render")
        if not diff.any():
            raise ValueError("Unchanged S2")
        report["s2_preview_rgb_mae"] = float(np.abs(diff).mean())
        report["s2_frames"] = len(diff)
        raise ObservationComplete()

    guard = Guard(
        agent,
        original["guard"]["hold"],
        original["guard"]["remaining"] - 1,
        previous=parent,
        repair=repair,
        forecast=task["director"]["forecast"],
        total=task["blocks"],
        track=True,
        replan=True,
        lessons=lessons,
    )
    try:
        TextToVideo(
            guard,
            root=root,
            seed=task["seed"],
            blocks=task["blocks"],
            config=task["experiment"],
        ).generate(task["goal"])
    except ObservationComplete:
        save(root / "outcome.json", report)
        return report
    raise RuntimeError("Experiment unexpectedly released a clip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["full", "scene", "clean", "refresh"])
    args = parser.parse_args()
    args.root.mkdir(exist_ok=False, parents=True)
    print(probe(args.parent, args.root, args.mode), flush=True)
