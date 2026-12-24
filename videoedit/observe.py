"""Export a causal decision packet from a live render or a previously saved prefix."""

import argparse
import json
import shutil
from pathlib import Path


def stats(img):
    import numpy as np

    v = np.asarray(img, dtype=np.float32)
    y = v @ np.float32([0.2126, 0.7152, 0.0722])
    return {
        "q05_50_95": np.percentile(y, [5, 50, 95]).round(1).tolist(),
        "chroma": round(float(np.ptp(v, axis=2).mean()), 2),
        "clipped": round(float(((v <= 3) | (v >= 252)).any(axis=2).mean()), 4),
        "rgb": v.mean((0, 1)).round(1).tolist(),
    }


def tile(path):
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        return ImageOps.contain(img.convert("RGB"), (352, 203))


def sheet(rows, path):
    from PIL import Image, ImageDraw

    if not rows:
        return
    page = Image.new("RGB", (4 * 352, ((len(rows) + 3) // 4) * 223), "#17202a")
    draw = ImageDraw.Draw(page)
    for k, (label, img) in enumerate(rows):
        x, y = k % 4 * 352, k // 4 * 223
        draw.text((x + 6, y + 3), label, fill="white")
        page.paste(img, (x + (352 - img.width) // 2, y + 20 + (203 - img.height) // 2))
    page.save(path, quality=95)


def view_panel(run, block, kind, trace, dest):
    """Compare fixed and recent evidence at the same display scale, retaining aspect."""
    from PIL import Image, ImageOps

    if not trace or block <= trace["anchor"]:
        return
    rows = []
    ids = sorted({trace["anchor"], max(trace["anchor"], block - 4), block - 1, block})
    for i in ids:
        folder = run / f"b{i:04}"
        stage = kind if i == block else "frames"
        data = trace
        if i != block:
            data = json.loads((folder / "events.json").read_text())["view_trace"]
        box = data["end"]
        if not box:
            continue
        with Image.open(max((folder / stage).glob("*.jpg"))) as img:
            w, h = img.size
            x, y = box["cx"] * w, box["cy"] * h
            a = box["width"] * w * .56
            b = a / box["aspect"]
            patch = img.crop((x - a, y - b, x + a, y + b)).convert("RGB")
            label = f"B{i} {stage}  aspect {box['aspect']:.2f}"
            rows.append((label, ImageOps.contain(patch, (352, 203))))
    sheet(rows, dest / "view.jpg")


def contact_detail(files, block, dest):
    """Keep ground contacts legible across the whole stride, including the last frame."""
    from PIL import Image, ImageDraw

    panels = []
    for file in files:
        with Image.open(file) as img:
            band = img.crop((0, img.height * 2 // 5, img.width, img.height)).convert("RGB")
        band.thumbnail((768, 300), Image.Resampling.LANCZOS)
        panels.append(band)
    w = max(panel.width for panel in panels)
    h = max(panel.height for panel in panels) + 20
    page = Image.new("RGB", (2 * w, ((len(panels) + 1) // 2) * h), "#17202a")
    draw = ImageDraw.Draw(page)
    for i, panel in enumerate(panels):
        x, y = i % 2 * w, i // 2 * h
        draw.text((x + 4, y + 3), f"B{block} F{i + 1}", fill="white")
        page.paste(panel, (x, y + 20))
    page.save(dest, quality=96)


def review_panels(p, block, total, count, decision, dest, *, contacts=False):
    dest.mkdir()

    def rows(i, kind="frames", label="F", pick=None):
        files = sorted((p.parent / f"b{i:04}" / kind).glob("*.jpg"))
        if not files or (i == block and len(files) != count):
            raise ValueError(f"Incomplete {kind} in block {i}")
        if pick is not None:
            files = [files[k] for k in pick]
        return [(f"B{i} {label}{f.stem}", tile(f)) for f in files]

    current = rows(block)
    sheet(current, dest / "result.jpg")
    if contacts:
        contact_detail(sorted((p / "frames").glob("*.jpg")), block, dest / "contact_detail.jpg")
    if block > 1:
        sheet(rows(1)[-2:] + rows(block - 1)[-4:] + current[:2], dest / "continuity.jpg")
    if block == total and total > 2:
        indices = sorted({1 + round(k * (total - 1) / 15) for k in range(16)})
        sheet([rows(i, pick=[-1])[0] for i in indices], dest / "overview.jpg")
    if decision["action"] == "edit":
        s = decision["step"]
        pick = [round(n * (count - 1) / 3) for n in range(4)]
        compare = rows(block, f"step{s}", "S", pick) + rows(block, f"draft{s}", "D", pick)
        sheet(compare + [current[k] for k in pick], dest / "effect.jpg")


def observe(run, block, step, dest, memory=None, *, ready=True, indices=None):

    d = Path(dest)
    run = Path(run)
    task = json.loads((run / "task.json").read_text(encoding="utf-8"))
    if not (1 <= block <= task["blocks"] and step in (2, 3)):
        raise ValueError("Invalid block or preview")
    d.mkdir(parents=True, exist_ok=False)
    prior = []
    for i in range(block - 1, 0, -1):
        for path in sorted((run / f"b{i:04}").glob("decision*.json"), reverse=True):
            prior.append(json.loads(path.read_text(encoding="utf-8")))
        if len(prior) >= 6:
            break
    current = [m for m in memory or [] if m["block"] == block and m["step"] < step]
    meta = {
        "goal": task["goal"],
        "prompt": task["prompt"],
        "fps": task["fps"],
        "block": block,
        "step": step,
        "remaining_steps": 4 - step,
        "can_inspect": step == 2,
        "memory": (prior[::-1] + current)[-6:],
    }
    data = {}

    def take(i, kind, ns):
        images = sorted((run / f"b{i:04}" / kind).glob("*.jpg"))
        if not images:
            raise ValueError(f"Missing {kind} in block {i}")
        tag = "F" if kind == "frames" else kind.replace("step", "S").replace("draft", "D")
        ans = []
        for k in ns if ns is not None else range(len(images)):
            k = max(-len(images), min(k, len(images) - 1))
            label = f"B{i} {tag} {int(images[k].stem):02}"
            small = tile(images[k])
            data[label] = stats(small)
            ans.append((label, small))
        return ans

    ids = sorted(
        {
            i
            for i in [
                1,
                3,
                block // 3,
                block // 2,
                block - 5,
                block - 3,
                block - 2,
                block - 1,
            ]
            if 1 <= i < block
        }
    )
    past = []
    anchors = []
    for i in ids:
        past.extend(take(i, "frames", [1, -1]))
        anchors.extend(take(i, f"step{step}", [1, -1]))
    sheet(anchors, d / "anchors.jpg")
    if indices is not None:
        meta["sampled_frames"] = indices
    pick = None if indices is None else [i - 1 for i in indices]
    sheet(past + take(block, f"step{step}", pick), d / "contact.jpg")
    if step == 3 and current:
        sheet(take(block, "step2", None), d / "earlier.jpg")
    # Include realized outcomes only from strictly earlier blocks.
    last = [m for m in prior if m["action"] == "edit"][:2]
    rows = []
    for m in reversed(last):
        for kind in (f"step{m['step']}", f"draft{m['step']}", "frames"):
            rows.extend(take(m["block"], kind, [0, 3, -4, -1]))
    sheet(rows, d / "feedback.jpg")
    (d / "stats.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (d / "input.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(Path(__file__).parent / "prompts/active.md", d / "system.md")
    if ready:
        (d / "READY").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("block", type=int)
    p.add_argument("step", type=int)
    p.add_argument("dest")
    observe(**vars(p.parse_args()))
