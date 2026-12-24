"""Prepare anonymous time-aligned review media and retain the label mapping outside the packet."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path

import cv2 as cv
import imageio_ffmpeg as ff
import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save_sheet(path, pixels):
    # OpenCV's narrow Windows pathname API can silently fail in Unicode directories.
    ok, data = cv.imencode(".jpg", pixels, [cv.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(data.tobytes())


def complete(folder):
    expected = [folder / f"blocks-{b:02}-{b + 3:02}.jpg" for b in range(1, 33, 4)]
    return all(
        p.is_file() and p.stat().st_size
        for p in [*expected, folder / "comparison.mp4", folder / "prompt.txt"]
    )


def panel(ims, frame, width=544, labels="WXYZ"):
    h = round(width * 480 / 832)
    h += h % 2
    canvas = np.full((2 * (h + 28), 2 * width, 3), 30, np.uint8)
    for j, im in enumerate(ims):
        x, y = (j % 2) * width, (j // 2) * (h + 28)
        canvas[y + 28 : y + 28 + h, x : x + width] = cv.resize(
            im, (width, h), interpolation=cv.INTER_AREA
        )
        cv.putText(
            canvas,
            f"{labels[j]}    F{frame + 1:03}   {frame / 16:.2f}s",
            (x + 9, y + 19),
            cv.FONT_HERSHEY_SIMPLEX,
            0.51,
            (230, 230, 230),
            1,
            cv.LINE_AA,
        )
    return canvas


def prepare(root, key, *, publish=False):
    entries = {a: read(root / (key + a) / "receipt.json") for a in "ABCD"}
    task = entries["A"]["task"]
    if any(not r.get("selection") or r["task"] != task for r in entries.values()):
        raise ValueError("Not a complete matched quartet")
    target = root / "review" / key
    target.mkdir(parents=True, exist_ok=True)
    private = target / "private.json"
    hashes = {k: r["sha256"] for k, r in entries.items()}
    if publish and not (target / "independent1" / "sealed.json").is_file():
        raise ValueError("Freeze the independent verdict before labelling")
    if private.is_file():
        info = read(private)
        if info["hashes"] != hashes:
            raise ValueError("Frozen comparison changed")
        order = info["order"]
    else:
        order = list(entries)
        secrets.SystemRandom().shuffle(order)
        private.write_text(
            json.dumps({"order": order, "hashes": hashes}), encoding="utf8"
        )
    packet = target / ("labelled" if publish else "blind")
    if publish:
        order = list("ABCD")
    labels = (
        ["A  Tools", "B  Guidance", "C  Methods", "D  Methods + code"]
        if publish
        else "WXYZ"
    )
    videos = [(root / (key + a) / "final.mp4", hashes[a]) for a in order]
    return write_packet(packet, task["prompt"], videos, labels, 832 if publish else 544)


def write_packet(packet, prompt, videos, labels="WXYZ", width=544):
    """The same sampling and layout also work for controlled offline comparisons."""
    if len(videos) != 4 or len(labels) != 4:
        raise ValueError("Expected four videos and four labels")
    packet.mkdir(exist_ok=True)
    (packet / "prompt.txt").write_text(prompt, encoding="utf8")
    handles = []
    for path, fingerprint in videos:
        if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
            raise ValueError("Corrupt MP4")
        cap = cv.VideoCapture(str(path))
        if cap.get(cv.CAP_PROP_FPS) != 16 or cap.get(cv.CAP_PROP_FRAME_COUNT) != 381:
            raise ValueError("Invalid frame count or cadence")
        handles.append(cap)
    enc = None
    sheets = []
    try:
        for i in range(381):
            ims = [cap.read()[1] for cap in handles]
            if any(im is None or im.shape != (480, 832, 3) for im in ims):
                raise ValueError(f"Bad frame {i}")
            im = panel(ims, i, width=width, labels=labels)
            if i == 0:
                enc = ff.write_frames(
                    str(packet / "comparison.mp4"),
                    (im.shape[1], im.shape[0]),
                    fps=16,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    output_params=[
                        "-crf",
                        "15",
                        "-threads",
                        "3",
                        "-movflags",
                        "+faststart",
                    ],
                )
                enc.send(None)
            enc.send(np.ascontiguousarray(im[:, :, ::-1]))
            b, within = (0, i) if i < 9 else (1 + (i - 9) // 12, (i - 9) % 12)
            if within in ((0, 4, 8) if not b else (0, 5, 11)):
                sheets.append(
                    np.hstack(
                        [
                            cv.resize(x, (320, 185), interpolation=cv.INTER_AREA)
                            for x in ims
                        ]
                    )
                )
            if len(sheets) == 12:
                header = np.full((32, 1280, 3), 30, np.uint8)
                for j, label in enumerate(labels):
                    cv.putText(
                        header,
                        f"{label}   B{b - 2}-{b + 1}",
                        (j * 320 + 18, 23),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (230, 230, 230),
                        1,
                        cv.LINE_AA,
                    )
                save_sheet(
                    packet / f"blocks-{b - 2:02}-{b + 1:02}.jpg",
                    np.vstack([header, *sheets]),
                )
                sheets.clear()
    finally:
        if enc:
            enc.close()
        for cap in handles:
            cap.release()
    if not complete(packet):
        raise OSError("Incomplete review packet")
    return packet


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("key")
    p.add_argument("--labelled", action="store_true")
    a = p.parse_args()
    print(prepare(a.root, a.key, publish=a.labelled))
