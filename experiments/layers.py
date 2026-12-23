"""Two operators, identical B9-B10 instructions, prefix and subsequent noise."""

import argparse
import gc
from pathlib import Path

from videoedit.adapters.self_forcing import render
from videoedit.generation_protocol import digest, read
from videoedit.media import write_streams
from videoedit.render import save
from videoedit.timeline import resolve


def run(prefix, out):
    task = dict(read(prefix / "task.json"), blocks=14)
    if task["director_category"] != "car" or task["seed"] != 82117:
        raise ValueError("Expected the S6 car run")
    commands = []
    for b in (9, 10):
        decision = read(prefix / f"b{b:04}/decision2.json")
        if not decision["program"].startswith("field:car:"):
            raise ValueError("Expected S6 field program")
        commands.append({"block": b, "step": 2, "program": decision["program"]})
    if read(prefix / "b0009/events.json")["history"] != "full":
        raise ValueError("B9 requires full history")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "task.json", task)

    def sequence(path):
        for b in range(8, 15):
            source = prefix if b == 8 else path
            yield from sorted((source / f"b{b:04}/frames").glob("*.jpg"))

    arms = ("none", "field", "layers")
    for kind in arms:
        path = out / kind
        path.mkdir()
        edits = (
            [] if kind == "none" else [{**e, "program": kind + e["program"][5:]} for e in commands]
        )
        branch = {"start": 9, "edits": edits}
        branch["timeline"] = resolve(task, branch)
        save(path / "branch.json", branch)
        render(task, branch, path, prefix=prefix)
        gc.collect()
        for checkpoint in ["step2", "frames"] if kind == "field" else ["step2"]:
            frames = sorted((path / "b0009" / checkpoint).glob("*.jpg"))
            assert len(frames) == 12
            for f in frames:
                assert digest(f) == digest(prefix / "b0009" / checkpoint / f.name)
    write_streams(
        [sequence(out / k) for k in arms],
        out / "layers.mp4",
        8,
        ["No edit / 0.5x", "Continuous field / 0.5x", "Two layers / 0.5x"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
