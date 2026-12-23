"""Native one-pulse timing experiment. Never used as a director or candidate selector."""

import argparse
import gc
from pathlib import Path

import cv2
import numpy as np

from videoedit.adapters import self_forcing as sf
from videoedit.generation_protocol import digest, read
from videoedit.render import save
from videoedit.shot_metrics import frame_stats, summarize
from videoedit.subject import masks
from videoedit.timeline import resolve

# The previously published S4 B6 program. Hold step, strength, prompt and noise fixed.
PROGRAM = "x+0.044*ramp(t)*ramp(x/0.19)*ramp((1-x)/0.087),y,1,0"
STARTS = (4, 6, 8, 10, 12)
HORIZON = 18


def run(template, seed, root, follow_warning=False):
    task = dict(read(template), seed=seed, blocks=HORIZON)
    if task["director_category"] != "dog":
        raise ValueError("Use the S4 dog render task")
    baseline = root / "raw"
    if follow_warning:
        if read(root / "task.json") != task:
            raise ValueError("Expected unchanged native task for follow-up")
        reference = {}
        for row in read(baseline / "metrics.json")["blocks"]:
            reference[row["block"]] = row
            edges = sorted(f["edge"] for f in row["frames"] if f)
            if len(edges) >= 6 and edges[2] <= 0.06:
                break
        else:
            return
        trigger = max(reference) + 1
        if trigger > HORIZON or trigger in STARTS:
            return
        starts = [trigger]
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "task.json", task)
        reference = {}
        starts = (0, *STARTS)
    for start in starts:
        path = root / (f"b{start}" if start else "raw")
        path.mkdir()
        branch = {"start": start or 1, "edits": []}
        if start:
            branch["edits"].append({"block": start, "step": 2, "program": PROGRAM})
        branch["timeline"] = resolve(task, branch)
        save(path / "branch.json", branch)
        sf.render(task, branch, path, prefix=baseline if start else None)
        gc.collect()
        rows = []
        for i in range(1, HORIZON + 1):
            if i < start:
                rows.append(reference[i])
                continue
            block = path / f"b{i:04}"
            paths = sorted((block / "frames").glob("*.jpg"))
            assert len(paths) == (9 if i == 1 else 12)
            frames = np.stack([cv2.imread(str(p))[:, :, ::-1] for p in paths])
            soft = masks(frames, "dog")
            # Save results only. No measurement controls later interventions.
            record = {
                "block": i,
                "motion": {},
                "frames": [frame_stats(x, m) for x, m in zip(frames, soft, strict=True)],
            }
            if not start:
                reference[i] = record
            if i == start:

                def before(p, block=block):
                    return [digest(x) for x in sorted((p / block.name / "step2").glob("*.jpg"))]

                if not before(path) or before(path) != before(baseline):
                    raise RuntimeError("Pre-edit prediction differs from the original")
                (edit,) = read(block / "events.json")["edits"]
                assert edit["step"] == 2 and edit["latent_rms"] > 0
            rows.append(record)
        stats = summarize(rows)
        save(path / "metrics.json", {"summary": stats, "blocks": rows})
        print(seed, start, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--follow-warning",
        action="store_true",
        help="After the sweep test the first 6% warning on the raw prefix",
    )
    run(**vars(parser.parse_args()))
