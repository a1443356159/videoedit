"""Review the final frame of each car block with method labels and times hidden."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from videoedit.generation_protocol import digest, read
from videoedit.render import save

ROWS, COLS = 6, 6
W, H = 226, 148


def crop(path):
    # Display aid for the red car experiments. No classifier or inferred label.
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=int)
        r, g, b = np.moveaxis(rgb, -1, 0)
        y, x = np.nonzero((r > 65) & (r > 1.5 * g + 10) & (r > 1.5 * b + 10))
        if len(y) < 300:
            return ImageOps.contain(image, (W, H - 20))
        x1, x2 = np.percentile(x, [1, 99])
        y1, y2 = np.percentile(y, [1, 99])
        w = max(120, 1.4 * (x2 - x1), 2.25 * (y2 - y1))
        cx, cy = (x2 + x1) / 2, (y1 + y2) / 2
        return image.crop((cx - w / 2, cy - 0.29 * w, cx + w / 2, cy + 0.29 * w)).resize(
            (W, H - 18)
        )


def sheets(sources, out, seed):
    unique = {}
    for name, folder in sources:
        for b in sorted(folder.glob("b[0-9][0-9][0-9][0-9]")):
            files = sorted((b / "frames").glob("*.jpg"))
            assert len(files) == (9 if b.name == "b0001" else 12)
            path = files[-1]
            key = digest(path)
            entry = unique.setdefault(key, {"im": path, "sha256": key, "uses": []})
            entry["uses"].append((name, int(b.name[1:])))
    cards = list(unique.values())
    if not cards:
        raise ValueError("No car observations")
    random.Random(seed).shuffle(cards)
    out.mkdir(parents=True, exist_ok=False)
    n = ROWS * COLS
    for i, card in enumerate(cards):
        if i % n == 0:
            canvas = Image.new("RGB", (COLS * W, ROWS * H), "#132030")
            draw = ImageDraw.Draw(canvas)
        x, y = i % COLS * W, (i % n) // COLS * H
        canvas.paste(crop(card.pop("im")), (x, y + 18))
        draw.text((x + 6, y), str(i + 1), font_size=15)
        if i % n == n - 1 or i == len(cards) - 1:
            canvas.save(out / f"sheet{i // n + 1}.jpg", quality=95)
    save(out / "lookup.json", cards)
    print("Distinct sampled frames", len(cards))


def score(folder):
    cards = read(folder / "lookup.json")
    labels = "".join((folder / "labels.txt").read_text().upper().split())
    if set(labels) - set("RFSU") or len(labels) != len(cards):
        raise ValueError(f"Expected {len(cards)} labels in R / F / S / U")
    rows = sorted(
        (name, b, label, i, card["sha256"])
        for i, (label, card) in enumerate(zip(labels, cards, strict=True), 1)
        for name, b in card["uses"]
    )
    with (folder / "labels.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["arm", "block", "view", "card", "jpeg_sha256"])
        writer.writerows(rows)
    for arm in sorted({r[0] for r in rows}):
        timeline = "".join(r[2] for r in rows if r[0] == arm)
        print(arm, timeline, *(timeline.count(k) for k in "RFSU"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=913)
    p.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "FOLDER"))
    args = p.parse_args()
    if args.arm:
        sheets([(name, Path(path)) for name, path in args.arm], args.folder, args.seed)
    else:
        score(args.folder)


if __name__ == "__main__":
    main()
