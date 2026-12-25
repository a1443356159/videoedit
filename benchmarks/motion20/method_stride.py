"""Matched side-view gallop diagnostic. Never supplied to a generation agent.

Rebuild the first two blocks from the current prompt and noise, use that clip's
own foreground, then compare retiming alone with explicit support and pitch.
No images, masks or trajectories are retrieved from other trials.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def schedule(fps, frames):
    """A variable cycle, independent of latent, block and clip boundaries."""
    t = np.arange(frames) / fps
    cycle = t / 1.125 + 0.048 * np.sin(1.33 * t)
    return cycle % 1


def ground_model(p, sample):
    # Fractions of observed height. Rear support leads front support.
    phase = [0, 0.10, 0.25, 0.36, 0.50, 0.66, 0.76, 0.87, 1]
    # Rear and front clearance above projected ground, trunk lift, pitch.
    states = [
        [0.062, 0.16, 0.036, 0.018],
        [0, 0.15, 0.009, 0.012],
        [0, 0.084, 0, 0.003],
        [0.052, 0, 0.014, -0.018],
        [0.104, 0, 0.019, -0.028],
        [0.124, 0, 0.008, -0.018],
        [0.106, 0.039, 0.038, -0.002],
        [0.114, 0.113, 0.067, 0.018],
        [0.062, 0.16, 0.036, 0.018],
    ]
    return sample(p, phase, states)


def pose_controls(mask, bounds, target):
    """Project an approximate two-support model into the visible subject box."""
    x0, y0, x1, base = bounds
    w, h = x1 - x0, base - y0
    rear, front, lift, tilt = target
    y, x = np.nonzero(mask > 0.5)
    if len(y) < 128:
        raise ValueError("Missing visible subject")
    controls = []
    offsets = []
    for u, v in (
        (0.08, 0.54),
        (0.33, 0.38),
        (0.58, 0.40),
        (0.78, 0.40),
        (0.91, 0.20),
        (0.56, 0.15),
    ):
        controls.append([x0 + w * u, y0 + h * v])
        offsets.append([0, -h * (lift + tilt * (u - 0.55) * 3)])
    for lo, hi, clearance in ((0.06, 0.54, rear), (0.54, 1.02, front)):
        bottom = (x > x0 + w * lo) & (x < x0 + w * hi) & (y > y0 + 0.68 * h)
        if bottom.sum() < 20:
            raise ValueError("Occluded support")
        floor = np.percentile(y[bottom], 99.8)
        dy = np.clip(base - h * clearance - floor, -0.18 * h, 0.1 * h)
        for u in (lo + 0.10, hi - 0.08):
            controls.append([x0 + w * u, floor])
            offsets.append([0, dy])
    src = np.asarray(controls)
    return src, src + offsets


def program(video, category, infer, out):
    video.render("observe", 2)
    ref = np.concatenate([video.rgb("observe", b) for b in (1, 2)])
    count, h, w = ref.shape[:3]
    fg = infer(ref, category)
    boxes = []
    for m in fg:
        y, x = np.nonzero(m > 0.5)
        if x.size < 0.035 * h * w:
            raise ValueError("Reference silhouette too uncertain")
        boxes.append([x.min(), y.min(), x.max(), y.max()])
    bounds = np.percentile(boxes, 50, axis=0)
    bounds[-1] = np.percentile(boxes, 85, axis=0)[-1]
    p = schedule(video.fps, 12 * video.blocks - 3)
    targets = ground_model(p, video.trajectory)
    indices = np.minimum((p * count).astype(int), count - 1)
    np.savez(
        out / "model.npz",
        boxes=boxes,
        bounds=bounds,
        phase=p,
        targets=targets,
        indices=indices,
    )
    blank = np.zeros_like(ref[0])
    white = np.full_like(blank, 255)
    rows = np.arange(h)[:, None]
    limbs = np.clip(((rows - bounds[1]) / (bounds[3] - bounds[1]) - 0.48) * 4, 0, 1)

    def history(b, ids):
        if b > 7:
            return {"read": [1, 2, 3, b - 3, b - 2, b - 1]}

    for condition in ("timing", "model"):

        def hook(b, s, rgb, z, condition=condition):
            first = max(0, (b - 1) * 12 - 3)
            current = infer(rgb, category)
            changed = rgb.copy()
            for j, im in enumerate(rgb):
                f = first + j
                i = indices[f]
                m = cv.GaussianBlur(fg[i], (5, 5), 1.0)
                if condition == "model":
                    src, dst = pose_controls(m, bounds, targets[f])
                    pre = video.deform(ref[i], m, blank, src, dst)
                    alpha = video.deform(white, m, blank, src, dst)[..., 0] / 255.0
                else:
                    pre = ref[i] * m[..., None]
                    alpha = m
                # The plate need only cover newly uncovered pixels. Keep foreground
                # and support edges separate from the diffusion-generated exterior.
                original = cv.GaussianBlur(
                    cv.dilate(current[j], np.ones((7, 7), np.uint8)), (11, 11), 2.0
                )
                margin = max(1, w // 12)
                left = np.median(im[:, :margin], axis=1)
                right = np.median(im[:, -margin:], axis=1)
                a = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
                fill = left[:, None, :] * (1 - a) + right[:, None, :] * a
                plate = im + (fill - im) * original[..., None]
                goal = pre + plate * (1 - alpha[..., None])
                strength = (0.62 + 0.31 * limbs) if s == 1 else (0.36 + 0.47 * limbs)
                changed[j] = np.clip(
                    im + (goal - im) * strength[..., None] + 0.5, 0, 255
                ).astype(np.uint8)
            return changed

        video.render(condition, video.blocks, steps=(1, 2), history=history, hook=hook)
        video.export(condition, out / (condition + ".mp4"))


if __name__ == "__main__":
    from videoedit.free.session import Session
    from videoedit.free.wan import Wan
    from videoedit.subject import masks

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    task = json.loads(args.task.read_bytes())
    args.out.mkdir()
    engine = Session(args.out / "data", task, Wan(task["prompt"]))
    program(engine, "horse", masks, args.out)
