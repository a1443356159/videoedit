"""Compare the response at the first 6% warning with a fixed B6 pulse."""

import argparse
from pathlib import Path

import imageio_ffmpeg as ff
from margin import trace
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("movie", type=Path)
    args = p.parse_args()
    starts = {}
    for row in trace(args.root):
        if row["clearance"] != "" and row["clearance"] <= 0.06:
            starts.setdefault(row["seed"], row["after_block"] + 1)
    if len(starts) != 3 or args.movie.exists():
        raise ValueError("Expected three triggered runs and a new export path")
    w, h = 520, 334
    out = ff.write_frames(
        str(args.movie),
        (w * 3, h * 3),
        fps=16,
        codec="libx264",
        macro_block_size=1,
        quality=None,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart"],
    )
    out.send(None)
    try:
        for b in range(1, 19):
            for f in range(1, 10 if b == 1 else 13):
                image = Image.new("RGB", (w * 3, h * 3), "#101c29")
                draw = ImageDraw.Draw(image)
                for j, (s, t) in enumerate(starts.items()):
                    for i, (a, title) in enumerate(
                        ((0, "Original"), (t, f"Warning   B{t}"), (6, "Fixed   B6"))
                    ):
                        arm = f"b{a}" if a and b >= a else "raw"
                        x, y = i * w, j * h
                        with Image.open(
                            args.root / str(s) / arm / f"b{b:04}/frames/{f:02}.jpg"
                        ) as p:
                            image.paste(p.resize((520, 300), Image.Resampling.LANCZOS), (x, y + 34))
                        color = "#ffd091" if b == a else ("#75daca" if i else "#d7e2f6")
                        draw.text(
                            (x + 12, y + 6),
                            title + ("   /   ON" if b == a else ""),
                            font_size=17,
                            fill=color,
                        )
                        draw.text(
                            (x + w - 12, y + 6),
                            f"{s}    B{b:02}    F{12 * (b - 1) + f - (3 if b > 1 else 0)}",
                            font_size=16,
                            anchor="ra",
                        )
                out.send(image.tobytes())
    finally:
        out.close()


if __name__ == "__main__":
    main()
