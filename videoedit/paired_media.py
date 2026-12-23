"""Render full speed matched comparisons and randomized review sheets."""

import argparse
import json
import random
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np

LABELS = {
    "short": "Fixed short",
    "long": "Full history",
    "value": "Selective V",
    "refresh": "Region refresh",
    "clean": "Palette memory",
    "early": "Early memories only",
}


def frame(im, label, b, j, w):
    if im.shape[1] != w:
        im = cv.resize(im, (w, round(480 * w / 832)), interpolation=cv.INTER_AREA)
    h = 32 if w > 500 else 23
    x = cv.copyMakeBorder(im, h, 0, 0, 0, cv.BORDER_CONSTANT, value=(19, 29, 39))
    cv.putText(x, label, (10, h - 8), 0, h / 52, (245, 247, 250), 1, cv.LINE_AA)
    cv.putText(
        x, f"B{b:02}  F{j:02}", (w - 4 * h, h - 8), 0, h / 55, (117, 230, 196), 1, cv.LINE_AA
    )
    return x


def data(src, key, b):
    return np.load(src / key / f"b{b:04}.npy", mmap_mode="r")


def grid(pics):
    if len(pics) == 4:
        return np.vstack([np.hstack(pics[:2]), np.hstack(pics[2:])])
    return np.hstack(pics)


def movie(src, methods, out, first=1, last=40):
    enc = None
    for b in range(first, last + 1):
        for j, images in enumerate(zip(*(data(src, k, b) for k in methods), strict=True), 1):
            pic = (
                images[0]
                if len(images) == 1
                else grid(
                    [frame(x, LABELS[k], b, j, 832) for x, k in zip(images, methods, strict=True)]
                )
            )
            if enc is None:
                enc = ff.write_frames(
                    str(out),
                    pic.shape[1::-1],
                    fps=16,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    output_params=[
                        "-crf",
                        "17",
                        "-preset",
                        "veryfast",
                        "-threads",
                        "4",
                        "-movflags",
                        "+faststart",
                    ],
                )
                enc.send(None)
            enc.send(np.ascontiguousarray(pic))
    enc.close()
    count, sec = ff.count_frames_and_secs(str(out))
    assert count == 12 * (last - first + 1) - 3 * (first == 1)
    print(out, count, sec, out.stat().st_size, flush=True)


def panel(src, methods, path, samples, w=384):
    mat = []
    for b, j in samples:
        pics = [frame(data(src, k, b)[j - 1], chr(65 + i), b, j, w) for i, k in enumerate(methods)]
        mat.append(np.hstack(pics))
    if not cv.imwrite(str(path), np.vstack(mat)[:, :, ::-1], [1, 96]):
        raise OSError(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--methods", nargs="+", default=["short", "long", "value", "refresh"])
    p.add_argument("--sheets", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=40)
    args = p.parse_args()
    cv.setNumThreads(1)
    path = args.out
    path.mkdir(exist_ok=True, parents=True)
    tag = f"{args.src.parent.name}-{args.src.name}"
    if args.sheets:
        order = list(args.methods)
        random.SystemRandom().shuffle(order)
        (path / (tag + ".private.json")).write_text(json.dumps(order))
        panel(
            args.src,
            order,
            path / (tag + ".jpg"),
            [(4, 5), (13, 5), (22, 5), (31, 5), (37, 5), (40, 9)],
        )
        panel(
            args.src,
            order,
            path / (tag + "-stride.jpg"),
            [(34, 7), (34, 10), (34, 12), (35, 1), (35, 4), (35, 7)],
            336,
        )
    if args.video:
        movie(args.src, args.methods, path / (tag + ".mp4"), args.first, args.last)


if __name__ == "__main__":
    main()
