"""Create mutually separate editor, verifier and held-out evidence directories."""

import argparse
import json
from pathlib import Path

from PIL import Image

from videoedit.feedback import packet, paths


def observe(dest, source, first, step, draft=None):
    """First anchor, three recent observations and all frames of the current prediction."""
    if first < 2:
        raise ValueError("An established prefix is required")
    last = paths(source, first - 1)
    files = [paths(source, 1)[-1], last[0], last[len(last) // 2], last[-1]]
    files += sorted(((draft or source) / f"b{first:04}" / f"step{step}").glob("*.jpg"))
    if len(files) == 4:
        raise ValueError("Missing draft")
    panel = Image.new("RGB", (1200, 173 * ((len(files) + 3) // 4)))
    for i, path in enumerate(files):
        with Image.open(path) as raw:
            panel.paste(
                raw.convert("RGB").resize((300, 173), Image.Resampling.LANCZOS),
                ((i % 4) * 300, (i // 4) * 173),
            )
    panel.save(dest, quality=96)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("draft", "edit", "judge", "audit"))
    p.add_argument("--keys", nargs="+")
    p.add_argument("--visible", type=int, default=2)
    p.add_argument("--holdout", type=int, default=2)
    p.add_argument("--seed", type=int, default=77931)
    p.add_argument("--arms", nargs="+", default=["p1", "independent", "feedback"])
    a = p.parse_args()
    cases = json.loads((a.root / "cases.json").read_text())
    out = a.root / a.phase
    out.mkdir(exist_ok=True)
    prompts = {}
    for k in a.keys or cases:
        src, b, step, ctrl, draft = cases[k]
        source = Path(src)
        task = json.loads((source / "task.json").read_text())
        prompts[k] = task["prompt"]
        if a.phase == "draft":
            observe(out / (k + ".jpg"), source, b, step, Path(draft) if draft else None)
            continue
        arms = {"off": Path(ctrl)}
        end = b
        for label in ["p1"] if a.phase == "edit" else a.arms:
            d = a.root / label / k
            meta = json.loads((d / "done.json").read_text())
            plan = meta["plan"]
            cond = plan["timeline"][0]
            if (
                meta["source"] != src
                or plan["start"] != b
                or cond["seed"] != task["seed"]
                or cond["prompt"] != task["prompt"]
            ):
                raise ValueError("Branch mismatch")
            end = max([end] + [q["block"] for q in plan["edits"]])
            arms[label] = d
        packet(
            a.root,
            k,
            arms,
            a.seed,
            b,
            end,
            phase=a.phase,
            visible=a.visible,
            holdout=a.holdout,
        )
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))


if __name__ == "__main__":
    main()
