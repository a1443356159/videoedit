"""Assemble reproducible comparisons from sealed free runs and matched controls."""

import argparse
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from videoedit.feedback import anonymize, paths
from videoedit.free.session import put, read

ARMS = ("raw", "online", "independent", "free")
LABELS = ("Original", "Earlier director", "Independent rewrite", "Free agent")


def collect(root, key, names=ARMS):
    exp = root / "expts" / key
    d = exp / "data"
    task = read(d / "task.json")
    end = task["blocks"]
    total = end + task["audit"]
    ref = root / "controls" / key
    if read(ref / "task.json") != task or read(exp / "task.json") != task:
        raise ValueError("Mismatched prompt or render setup")
    summary = read(d / "final.json")
    if read(exp / "audit" / "done.json")["name"] != summary["name"]:
        raise ValueError("Different final branch")
    owners = read(d / summary["name"] / "branch.json")["owners"]
    if len(owners) != end:
        raise ValueError("Incomplete selection")
    dest = ref / "free"
    dest.mkdir(exist_ok=True)
    history = []
    traces = []
    for b in range(1, total + 1):
        target = (d / owners[b - 1] if b <= end else exp / "audit") / f"b{b:04}"
        t = read(target / "trace.json")
        if t["block"] != b or t["seed"] != task["seed"] or t["history"] != history:
            raise ValueError(f"Incorrect history at {b}")
        history = history + [t["latent"]]
        if len(history) > 6:
            history = history[:1] + history[-5:]
        if b > end and t["edits"]:
            raise ValueError("Edited audit tail")
        traces.append(t)
        to = dest / target.name
        if not to.exists():
            to.symlink_to(target.resolve(strict=True))
        if to.resolve() != target.resolve():
            raise ValueError("Inconsistent link")
    arms = {k: ref / k for k in names}
    for a, folder in arms.items():
        if a == "free":
            continue
        r = read(folder / "source.json")
        if (
            r.get("prompt") != task["prompt"]
            or r.get("seed") != task["seed"]
            or r["end"] != end
            or read(folder / "done.json")["end"] != total
        ):
            raise ValueError("Mismatched arm")
        for b in range(end + 1, total + 1):
            t = read(folder / f"b{b:04}" / "trace.json")
            if t["block"] != b or t["seed"] != task["seed"] or t["edits"]:
                raise ValueError("Mismatched continuation")
    out = root / "review" / key
    out.mkdir(exist_ok=True, parents=True)
    branches = {p.parent.name: read(p) for p in d.glob("*/branch.json")}
    report = {"task": task, "summary": summary, "branches": branches, "trace": traces}
    put(out / "record.json", report)
    return task, arms, out


def panels(arms, out, order, blocks, stage, n=3, w=248, h=143):
    hashes = {}
    folder = out / stage
    folder.mkdir(exist_ok=True)
    for lo in range(0, len(blocks), 4):
        part = blocks[lo : lo + 4]
        im = Image.new("RGB", (52 + w * len(order), 30 + len(part) * n * h), "#0b1923")
        draw = ImageDraw.Draw(im)
        for j, (letter, name) in enumerate(order.items()):
            x = 52 + j * w
            draw.text((x + w // 2, 14), letter, anchor="mm", font_size=18)
            for i, b in enumerate(part):
                frames = paths(arms[name], b)
                for a, f in enumerate(
                    np.linspace(0, len(frames) - 1, n).round().astype(int)
                ):
                    y = 30 + (n * i + a) * h
                    if j == 0:
                        draw.text(
                            (25, y + h // 2), f"{b}.{f + 1}", anchor="mm", font_size=13
                        )
                    with Image.open(frames[f]) as img:
                        im.paste(img.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        p = folder / f"{part[0]:02}-{part[-1]:02}.jpg"
        im.save(p, quality=94, subsampling=0)
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def movie(arms, path, task, blocks, labels=LABELS, width=624):
    import imageio_ffmpeg as ff

    if len(arms) != len(labels) or len(arms) not in (2, 4):
        raise ValueError("Expected two or four labelled streams")
    rows = len(arms) // 2
    h = round(width * 480 / 832)
    ysize = h + 34
    enc = ff.write_frames(
        str(path),
        (width * 2, ysize * rows),
        fps=task["fps"],
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=[
            "-crf",
            "17",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
        ],
    )
    enc.send(None)
    try:
        for b in blocks:
            aligned = [paths(d, b) for d in arms.values()]
            for i, frames in enumerate(zip(*aligned, strict=True)):
                canvas = np.full((ysize * rows, width * 2, 3), (34, 25, 16), np.uint8)
                for a, (file, txt) in enumerate(zip(frames, labels, strict=True)):
                    x = (a % 2) * width
                    y = (a // 2) * ysize
                    frame = cv.imread(str(file))
                    if frame is None:
                        raise ValueError(file)
                    canvas[y + 34 : y + ysize, x : x + width] = cv.resize(
                        frame, (width, h), interpolation=cv.INTER_AREA
                    )
                    color = (87, 223, 192) if a == len(arms) - 1 else (242, 236, 223)
                    cv.putText(
                        canvas,
                        txt,
                        (x + 12, y + 23),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        color,
                        1,
                        cv.LINE_AA,
                    )
                    tag = "UNSEEN   " if b > task["blocks"] else ""
                    cv.putText(
                        canvas,
                        f"{tag}B{b:02}   {i + 1:02}",
                        (x + width - 197, y + 23),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.54,
                        color,
                        1,
                        cv.LINE_AA,
                    )
                enc.send(canvas[:, :, ::-1].tobytes())
    finally:
        enc.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--seed", type=int, default=287401)
    p.add_argument("--no-movie", action="store_true")
    p.add_argument("--pair", action="store_true", help="Only raw and free")
    args = p.parse_args()
    cv.setNumThreads(1)
    for k in args.keys:
        names = ("raw", "free") if args.pair else ARMS
        task, arms, out = collect(args.root, k, names)
        order = anonymize(arms, k, args.seed)
        end = task["blocks"]
        total = end + task["audit"]
        (out / "prompt.txt").write_text(task["prompt"], encoding="utf8")
        info = {"order": order}
        for name, t in [
            ("sample", range(1, end + 1)),
            ("held", range(end + 1, total + 1)),
        ]:
            info[name] = panels(arms, out, order, t, name)
        put(out / "private.json", info)
        print("panels ready", k, flush=True)
        if not args.no_movie:
            movie(
                arms,
                out / "compare.mp4",
                task,
                range(1, total + 1),
                tuple(dict(zip(ARMS, LABELS))[a] for a in arms),
            )
            print("movie ready", k, flush=True)


if __name__ == "__main__":
    main()
