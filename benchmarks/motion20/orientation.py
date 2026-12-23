"""Prepare blinded panels of sampled JPEGs and attach one orientation to each hash."""

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw

from videoedit.generation_protocol import digest, read

HERE = Path(__file__).resolve().parent
LABELS = {"L": "left", "R": "right", "B": "away", "F": "front", "U": "unknown"}
SAMPLES = tuple(range(4, 33, 4))


def sample(root):
    cases = read(HERE / "cases.json")["cases"]
    for case in cases:
        key = case["id"]
        if (root / "pairs" / key / "declined.json").is_file():
            continue
        pair = read(root / "pairs" / key / "pair.json")
        if (
            not pair["prefix_matches"]
            or pair["seed"] != case["seed"]
            or pair["prompt"] != case["prompt"]
        ):
            raise ValueError(f"Unverified pairing for {key}")
        for arm in ("original", "agent"):
            for b in SAMPLES:
                frame = root / "export" / key / f"{arm}-{b}.jpg"
                if not frame.is_file():
                    if arm == "agent":
                        (run,) = [p.parent for p in (root / "runs" / key).glob("*/manifest.json")]
                        folder = run / "render"
                    else:
                        folder = root / "raw" / key
                    frame = folder / f"b{b:04d}/frames/12.jpg"
                yield frame, {"id": key, "arm": arm, "block": b, "sha256": digest(frame)}


def panels(images, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for start in range(0, len(images), 16):
        canvas = Image.new("RGB", (4 * 320, 4 * 209), "#131c29")
        draw = ImageDraw.Draw(canvas)
        for i, image in enumerate(images[start : start + 16]):
            x, y = i % 4 * 320, i // 4 * 209
            with Image.open(image) as im:
                canvas.paste(
                    im.convert("RGB").resize((318, 184), Image.Resampling.LANCZOS), (x, y + 20)
                )
            draw.text((x + 6, y + 3), f"{start + i + 1:03d}", fill="white")
        canvas.save(dest / f"panel-{1 + start // 16:02d}.png")
    print(len(images), "distinct observations")


def annotate(rows, codes, dest):
    if len(codes) != len({row["index"] for row in rows}):
        raise ValueError("Provide one orientation per unique JPEG")
    for row in rows:
        row["orientation"] = LABELS[codes[row["index"] - 1]]
    with dest.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--codes", type=Path, help="One L/R/B/F/U per displayed observation in order"
    )
    args = parser.parse_args()
    sampled = list(sample(args.root))
    unique = {row["sha256"]: image for image, row in sampled}
    order = sorted(unique)
    random.Random(785134).shuffle(order)
    if args.codes:
        index = {key: i + 1 for i, key in enumerate(order)}
        rows = [dict(row, index=index[row["sha256"]]) for _, row in sampled]
        annotate(rows, "".join(args.codes.read_text().split()).upper(), args.dest)
    else:
        panels([unique[key] for key in order], args.dest)


if __name__ == "__main__":
    main()
