"""Make shuffled, prompt-only visual review packets. Keep the key outside the review folder."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def panels(path, folder, draft=False):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if draft:
                frame = frame[38:, frame.shape[1] // 2 :]
            frames.append(cv2.resize(frame, (234, 135), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
    if not frames or fps != 16:
        raise ValueError(f"Invalid video {path}")

    def sheet(name, numbers, cols):
        rows = (len(numbers) + cols - 1) // cols
        panel = np.zeros((rows * 153, cols * 234, 3), dtype=np.uint8)
        for j, i in enumerate(numbers):
            row, col = divmod(j, cols)
            y, x = row * 153, col * 234
            panel[y : y + 135, x : x + 234] = frames[i - 1]
            cv2.putText(
                panel,
                str(i),
                (x + 3, y + 149),
                0,
                0.47,
                (225, 225, 225),
                1,
                cv2.LINE_AA,
            )
        if not cv2.imwrite(str(folder / name), panel, [1, 94]):
            raise OSError(name)

    n = len(frames)
    overview = [1, *range(9, n + 1, 12)]
    for block in (5, 15, 29):
        first = 12 * block - 14
        overview.extend(range(first + 3, min(first + 8, n + 1)))
    sheet("overview.jpg", sorted(set(overview + [n])), 6)
    for start in range(1, n + 1, 48):
        sheet(f"f{start:03}.jpg", range(start, min(start + 48, n + 1)), 6)
    return n


def build(cases, source, out, arms, seed):
    jobs = [(case, arm) for case in cases for arm in arms]
    random.Random(seed).shuffle(jobs)
    out.mkdir(parents=True, exist_ok=False)
    mapping = {}
    for i, (case, arm) in enumerate(jobs, 1):
        token = f"v{i:02}"
        name = case["id"]
        video = source / f"{name}-{arm}.mp4"
        draft = False
        if arm == "agent" and not video.exists():
            video = source / f"{name}-declined.mp4"
            draft = True
        folder = out / token
        folder.mkdir()
        n = panels(video, folder, draft)
        if not draft and n != 381:
            raise ValueError(f"Incomplete video {video}")
        (folder / "prompt.txt").write_text(case["prompt"], encoding="utf-8")
        mapping[token] = {
            "id": name,
            "arm": arm,
            "frames": n,
            "draft": draft,
            "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        }
    out.with_suffix(".private.json").write_text(
        json.dumps(mapping, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--arms", nargs="+", default=["original", "agent"])
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    cases = json.loads(
        Path(__file__).with_name("cases.json").read_text(encoding="utf-8")
    )["cases"]
    build(
        [c for c in cases if not args.ids or c["id"] in args.ids],
        args.source,
        args.out,
        args.arms,
        args.seed,
    )
