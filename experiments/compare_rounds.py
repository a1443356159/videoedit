"""Stack full timelines of matched older and newer releases, with block actions."""

import argparse
from pathlib import Path

import imageio_ffmpeg as ff
from PIL import Image, ImageDraw

from videoedit.generation_protocol import read, verify_generation


def compare(raw, runs, target):
    original = read(raw / "receipt.json")
    if original["branch"] != {"id": "baseline", "start": 1}:
        raise ValueError("Expected unmodified native control")
    task = original["task"]
    streams = [("Original", raw)]
    for name, run in runs:
        verify_generation(run)
        info = read(run / "render/receipt.json")
        if any(info[k] != original[k] for k in ("adapter", "lengths", "timeline")):
            raise ValueError("Unmatched timelines")
        if any(info["task"][k] != task[k] for k in ("fps", "seed", "prompt", "blocks")):
            raise ValueError("Unmatched settings")
        streams.append((name, run / "render"))
    if len(streams) not in (3, 4) or target.exists():
        raise ValueError("Supply two or three runs and a fresh output path")
    quad = len(streams) == 4
    w, h, cols = (832, 480, 2) if quad else (608, 350, 3)
    dims = (cols * w, (h + 38) * (2 if quad else 1))
    out = ff.write_frames(
        str(target),
        dims,
        fps=task["fps"],
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
    )
    out.send(None)
    n = 0
    try:
        for b, length in enumerate(original["lengths"], 1):
            base = Image.new("RGB", dims, "#101c29")
            draw = ImageDraw.Draw(base)
            inputs = []
            for i, (name, run) in enumerate(streams):
                p = run / f"b{b:04}"
                event = read(p / "events.json")
                tags = []
                if i and event["history"] != "full":
                    tags.append(event["history"])
                for e in event["edits"]:
                    kind = e["program"].split(":")[0] if ":" in e["program"] else "pan"
                    tags.append(f"S{e['step']} / {kind}")
                if (run / "discarded" / p.name).is_dir():
                    tags.append("revised")
                x, y = i % cols * w, i // cols * (h + 38)
                draw.text(
                    (x + 13, y + 8), name, font_size=18, fill="#c9d9ef" if not i else "#71e4c4"
                )
                draw.text((x + w - 14, y + 8), f"B{b:02}", font_size=17, anchor="ra")
                draw.text(
                    (x + w - 80, y + 8), "   ".join(tags), font_size=16, fill="#ffcb94", anchor="ra"
                )
                files = sorted((p / "frames").glob("*.jpg"))
                if len(files) != length:
                    raise ValueError("Invalid frame count")
                inputs.append((files, x, y))
            for j in range(length):
                canvas = base.copy()
                for files, x, y in inputs:
                    with Image.open(files[j]) as im:
                        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y + 38))
                out.send(canvas.tobytes())
                n += 1
    finally:
        out.close()
    print(n, dims)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--shot", action="append", nargs=2, required=True)
    args = p.parse_args()
    compare(args.raw, [(label, Path(folder)) for label, folder in args.shot], args.target)
