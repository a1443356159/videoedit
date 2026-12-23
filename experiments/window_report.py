"""Export complete synchronized grids and measurements. No model dependencies."""

import argparse
import csv
from pathlib import Path

import imageio_ffmpeg as ff
from PIL import Image, ImageDraw

from videoedit.generation_protocol import read

W, H = 520, 300
ROW = H + 34


def collect_pulse(folder, seed, starts):
    rows = []
    for start in starts:
        arm = folder / (f"b{start}" if start else "raw")
        block_data = read(arm / "metrics.json")
        samples = [
            None if f is None else f["edge"] for b in block_data["blocks"] for f in b["frames"]
        ]
        if not start:
            raw = samples
        assert len(samples) == len(raw) == 213
        common = [
            (a, b) for a, b in zip(raw, samples, strict=True) if a is not None and b is not None
        ]
        stats = block_data["summary"]
        rows.append(
            {
                "seed": seed,
                "intervention": start,
                "initial_frame": 12 * (start - 1) - 2 if start else "",
                "first_three_near": stats["first_three_near"],
                "detected": stats["detected"],
                "near": stats["near_edge"],
                "touching": stats["touching"],
                "matched": len(common),
                "raw_near_matched": sum(a < 0.02 for a, _ in common),
                "arm_near_matched": sum(b < 0.02 for _, b in common),
                "first_three_missing": stats["first_three_missing"],
            }
        )
    return rows


def grid(folder, starts, end, pulse, target):
    video = ff.write_frames(
        str(target),
        (3 * W, len(starts) // 3 * ROW),
        fps=16,
        codec="libx264",
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
    )
    video.send(None)
    n = 0
    try:
        for b in range(1, end + 1):
            for f in range(1, 10 if b == 1 else 13):
                canvas = Image.new("RGB", (3 * W, len(starts) // 3 * ROW), "#101c29")
                draw = ImageDraw.Draw(canvas)
                for i, start in enumerate(starts):
                    x, y = W * (i % 3), ROW * (i // 3)
                    active = start and start <= b < start + (1 if pulse else 4)
                    source = f"b{start}" if start and b >= start else "raw"
                    path = folder / source / f"b{b:04}/frames/{f:02}.jpg"
                    with Image.open(path) as pic:
                        canvas.paste(pic.resize((W, H), Image.Resampling.LANCZOS), (x, y + 34))
                    title = "Original"
                    if start:
                        title = f"Edit   B{start}" if pulse else f"Scene   B{start} - {start + 3}"
                    color = "#ffd091" if active else ("#75daca" if start else "#d7e2f6")
                    if active:
                        title += "   /   ON"
                    draw.text((x + 12, y + 6), title, fill=color, font_size=17)
                    draw.text(
                        (x + W - 11, y + 6),
                        f"{folder.name}    B{b:02}    {n / 16:.2f}s",
                        anchor="ra",
                        fill="#d7e2f6",
                        font_size=16,
                    )
                n += 1
                video.send(canvas.tobytes())
    finally:
        video.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["pulse", "history"])
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("seeds", type=int, nargs="+")
    args = p.parse_args()
    pulse = args.kind == "pulse"
    starts = (0, 4, 6, 8, 10, 12) if pulse else (0, 9, 13)
    args.output.mkdir(parents=True, exist_ok=True)
    data = []
    for seed in args.seeds:
        folder = args.root / str(seed)
        if pulse:
            data.extend(collect_pulse(folder, seed, starts))
        grid(folder, starts, 18 if pulse else 22, pulse, args.output / f"{args.kind}-{seed}.mp4")
    if data:
        with (args.output / "pulse.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
