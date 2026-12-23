"""MP4 interop for silent constant-rate video, including black-box backends."""

import json
from pathlib import Path

from PIL import Image

from .render import load, save


def ingest(movie, dest, goal, span=12):
    import imageio_ffmpeg as ff

    if span < 1:
        raise ValueError("Invalid span")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    frames = ff.read_frames(str(movie), pix_fmt="rgb24")
    info = next(frames)
    lengths = []
    for n, rgb in enumerate(frames):
        b, i = divmod(n, span)
        if i == 0:
            folder = dest / f"b{b + 1:04}" / "frames"
            folder.mkdir(parents=True)
            lengths.append(0)
        Image.frombytes("RGB", info["size"], rgb).save(folder / f"{i + 1:05}.jpg", quality=96)
        lengths[-1] += 1
    if not lengths:
        raise ValueError("Empty input")
    task = {
        "prompt": goal,
        "goal": goal,
        "seed": 0,
        "fps": info["fps"],
        "blocks": len(lengths),
        "capabilities": {"steps": [1]},
    }
    save(dest / "task.json", task)
    save(
        dest / "receipt.json",
        {
            "task": task,
            "adapter": "videoedit.adapters.rgb",
            "branch": {"id": "baseline", "start": 1},
            "parent": None,
            "lengths": lengths,
        },
    )


def ordered(run, lengths):
    for b, count in enumerate(lengths, 1):
        files = sorted((Path(run) / f"b{b:04}" / "frames").glob("*.jpg"))
        if len(files) != count:
            raise ValueError(f"Wrong frame count for block {b}")
        yield from files


def export(runs, path, *, labels=None):
    receipts = [json.loads(load(Path(d) / "receipt.json")) for d in runs]
    first = receipts[0]
    if labels is not None and len(labels) != len(runs):
        raise ValueError("One caption per stream is required")
    if any(
        r["lengths"] != first["lengths"] or r["task"]["fps"] != first["task"]["fps"]
        for r in receipts
    ):
        raise ValueError("Unaligned runs")
    streams = [ordered(d, first["lengths"]) for d in runs]
    write_streams(streams, path, first["task"]["fps"], labels)


def write_streams(streams, path, fps, labels):
    import imageio_ffmpeg as ff

    if Path(path).exists():
        raise FileExistsError(path)
    out = None
    try:
        for n, row in enumerate(zip(*streams, strict=True)):
            images = []
            for p in row:
                with Image.open(p) as pic:
                    images.append(pic.convert("RGB"))
            size = sum(i.width for i in images), max(i.height for i in images)
            bar = 38 if labels else 0
            canvas = Image.new(
                "RGB",
                (size[0] + size[0] % 2, size[1] + size[1] % 2 + bar),
                "#131b29" if labels else "black",
            )
            x = 0
            for k, i in enumerate(images):
                canvas.paste(i, (x, bar))
                if labels:
                    from PIL import ImageDraw

                    draw = ImageDraw.Draw(canvas)
                    color = "#67e1cd" if k else "#dbe4f4"
                    draw.rectangle((x + 14, 12, x + 18, 26), fill=color)
                    draw.text((x + 28, 8), labels[k], fill=color, font_size=18)
                    draw.text(
                        (x + i.width - 14, 19),
                        f"{row[k].parent.parent.name.upper()}    {n / fps:.2f}s",
                        anchor="rm",
                        fill="#b7c6db",
                        font_size=16,
                    )
                x += i.width
            if out is None:
                dims = canvas.size
                out = ff.write_frames(
                    str(path),
                    dims,
                    fps=fps,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
                )
                out.send(None)
            if canvas.size != dims:
                raise ValueError("Frame dimensions changed")
            out.send(canvas.tobytes())
    finally:
        if out is not None:
            out.close()
    if not Path(path).stat().st_size:
        raise OSError("Empty output")
