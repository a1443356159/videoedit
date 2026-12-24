"""Matched intervention test on original trajectories, separate from agent-directed outputs."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from method_calibration import calibrate, diagnostics, reference, rolloff, tail_pressure

from videoedit.adapters.self_forcing import u8
from videoedit.free.session import Session, put, read
from videoedit.free.wan import Wan
from videoedit.subject import masks


def bbox(m):
    y, x = np.where(m > 0.6)
    if len(x) < 250:
        return None
    return np.array(
        [x.min(), y.min(), x.max() - x.min() + 1, y.max() - y.min() + 1], np.float32
    )


def correspond(target, ref):
    h, w = target.shape
    r, t = bbox(ref), bbox(target)
    if r is None or t is None:
        return np.zeros((h, w, 2), np.float32), np.zeros((h, w), np.float32)
    y, x = np.indices((h, w), dtype=np.float32)
    u, v = (x - t[0]) / t[2], (y - t[1]) / t[3]
    src = np.stack((r[0] + r[2] * u, r[1] + r[3] * v), -1)
    overlap = np.minimum(target, cv.remap(ref, src, None, cv.INTER_LINEAR))
    inside = cv.distanceTransform((overlap > 0.65).astype("uint8"), cv.DIST_L2, 3)
    weight = np.clip((inside - 4) / 12, 0, 1)
    return src, weight


def read_frames(path):
    return np.stack(
        [cv.imread(str(f))[:, :, ::-1] for f in sorted((path / "frames").glob("*.jpg"))]
    )


def measure(rgb, prob):
    box = bbox(prob)
    if box is None:
        return [np.nan] * 5
    x, y, w, h = box.astype(int)
    roi = rgb[y : y + h, x : x + w]
    size = (320, max(1, round(h * 320 / w)))
    g = cv.cvtColor(cv.resize(roi, size), cv.COLOR_RGB2GRAY).astype("float32")
    reg = cv.resize(prob[y : y + h, x : x + w], size)
    reg = cv.erode((reg > 0.8).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if reg.sum() < 120:
        return [np.nan] * 5
    fine = abs(cv.GaussianBlur(g, (0, 0), 0.7) - cv.GaussianBlur(g, (0, 0), 1.5))[reg]
    mid = abs(cv.GaussianBlur(g, (0, 0), 1.5) - cv.GaussianBlur(g, (0, 0), 3.0))[reg]
    return [
        np.median(fine),
        np.median(mid),
        np.percentile(fine, 95),
        w,
        float((prob > 0.5).mean()),
    ]


def test(raw, folder, cat, start, length, calibrating=False, tails=False):
    cfg = read(raw / "task.json")
    task = {
        "prompt": cfg.get("goal", cfg.get("prompt")),
        "seed": cfg["seed"],
        "blocks": start + length - 1,
        "fps": 16,
        "limit": length * 5,
    }
    w = Wan(task["prompt"])
    s = Session(folder / "data", task, w)
    p = s.root / "base"
    p.mkdir()
    for b in range(1, start):
        (p / f"b{b:04}").symlink_to(
            (raw / f"b{b:04}").resolve(), target_is_directory=True
        )
    put(
        p / "branch.json",
        {"task": s._tag, "end": start - 1, "owners": ["base"] * (start - 1)},
    )
    if start < 3 or length < 1:
        raise ValueError("Use a nonempty horizon after the second block")
    w.restore([raw / "b0001", raw / "b0002"], task["seed"])
    anchors = u8(w.tail[-1])
    source = masks(anchors, cat)
    old = s.latent("base", 2)
    output = {}

    reference_stats = reference(anchors, source)
    control = None

    def score(rgb, probs):
        state = np.array([measure(x, m) for x, m in zip(rgb, probs, strict=True)])
        valid = np.isfinite(state).all(axis=1)
        return {
            "detected": int(valid.sum()),
            "frames": len(rgb),
            "diagnostics": diagnostics(rgb, probs, control),
            "medians": np.median(state[valid], axis=0).tolist()
            if valid.any()
            else None,
        }

    output["early"] = score(anchors, source)
    jpeg = read_frames(raw / "b0002")
    output["jpeg_check"] = score(jpeg, masks(jpeg, cat))
    variants = ["raw", "detail", "transfer", "reread", "kv"]
    steps = {"twostep": (2, 3), "S2": (2,), "S3": (3,), "S4": (4,), "S23": (2, 3)}
    if calibrating:
        variants = ["raw", "tone", "bands", "twostep", "dual"]
    if tails:
        limits = tail_pressure(anchors, source)
        variants = ["raw", "S2", "S3", "S4", "S23"]
    for mode in variants:

        def current(b, mode=mode):
            return p / f"b{b:04}" if b < start else s.root / mode / f"b{b:04}"

        def hook(b, step, rgb, z, mode=mode):
            targets = masks(rgb, cat)
            if tails:
                return rolloff(rgb, targets, limits, 0.6 if mode == "S23" else 1.0)
            if calibrating:
                return calibrate(
                    rgb,
                    targets,
                    reference_stats,
                    mode != "tone",
                    0.65 if mode == "twostep" else 1.0,
                )
            if mode == "detail":
                weights = np.stack([correspond(m, m)[1] for m in targets])
                return s.detail(rgb, weights, 1.1)
            maps, weights = zip(
                *(correspond(t, a) for t, a in zip(targets, source, strict=True)),
                strict=True,
            )
            aligned = np.stack(
                [
                    cv.remap(x, u, None, cv.INTER_LINEAR)
                    for x, u in zip(anchors, maps, strict=True)
                ]
            )
            return s.transfer(rgb, aligned, np.stack(weights), 0.65)

        def history(b, ids, mode=mode):
            if mode not in ("reread", "kv", "dual"):
                return None
            frames = u8(w.tail[-1])
            target = masks(frames[2::4], cat)
            maps, ws = zip(
                *(correspond(t, a) for t, a in zip(target, source[2::4], strict=True)),
                strict=True,
            )
            if mode in ("reread", "dual"):
                alpha = np.stack(
                    [cv.resize(x, (104, 60), interpolation=cv.INTER_AREA) for x in ws]
                )
                return {
                    "reread": {
                        "ids": [1, 2, b - 1],
                        "steps": [2, 3],
                        "weight": 0.38 * alpha,
                    }
                }
            # Bring local bands into the target slot, preserving its slowly varying content.
            z = w.load(current(b - 1))[0].float().cpu().numpy()
            aligned = z.copy()
            for i, m in enumerate(maps):
                coords = (
                    cv.resize(m, (104, 60), interpolation=cv.INTER_LINEAR) + 0.5
                ) / 8 - 0.5
                src = old[i].transpose(1, 2, 0)
                base = z[i].transpose(1, 2, 0)
                band = cv.remap(
                    src - cv.GaussianBlur(src, (0, 0), 1.1),
                    coords,
                    None,
                    cv.INTER_LINEAR,
                )
                delta = band - (base - cv.GaussianBlur(base, (0, 0), 1.1))
                aligned[i] += 0.5 * np.clip(delta.transpose(2, 0, 1), -0.75, 0.75)
            weight = np.stack(
                [cv.resize(x, (52, 30), interpolation=cv.INTER_AREA) for x in ws]
            )
            return {"patch_kv": {"block": b - 1, "aligned": aligned, "weight": weight}}

        s.render(
            mode,
            s.blocks,
            "base",
            hook=hook if mode not in ("raw", "reread", "kv") else None,
            steps=steps.get(mode, (3,)),
            history=history,
        )
        if mode == "raw":
            for b in range(start, s.blocks + 1):
                assert torch.equal(w.load(current(b)), w.load(raw / f"b{b:04}"))
        clip = np.concatenate([s.rgb(mode, b) for b in range(start, s.blocks + 1)])
        probs = masks(clip, cat)
        output[mode] = score(clip, probs)
        if mode == "raw":
            control = (clip, probs)
        put(folder / "measurements.json", output)
        print(mode, output[mode], flush=True)
    # One column per treatment, every row at the same time.
    header = np.zeros((32, 5 * 312, 3), np.uint8)
    for j, label in enumerate(variants):
        cv.putText(
            header,
            label,
            (j * 312 + 6, 23),
            cv.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
    sheets = [header]
    for b in range(start, s.blocks + 1):
        for k in (2, 9):
            sheets.append(
                np.hstack(
                    [
                        cv.resize(s.rgb(a, b)[k][:, :, ::-1], (312, 180))
                        for a in variants
                    ]
                )
            )
    cv.imwrite(
        str(folder / "matched.jpg"), np.vstack(sheets), [cv.IMWRITE_JPEG_QUALITY, 96]
    )
    import imageio_ffmpeg as ff

    enc = ff.write_frames(
        str(folder / "matched.mp4"),
        (1560, 212),
        fps=16,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "16"],
    )
    enc.send(None)
    try:
        for b in range(start, s.blocks + 1):
            for ims in zip(*(s.rgb(a, b) for a in variants), strict=True):
                enc.send(
                    np.vstack(
                        [header, np.hstack([cv.resize(x, (312, 180)) for x in ims])]
                    )
                )
    finally:
        enc.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("category")
    ap.add_argument("--at", type=int, default=22)
    ap.add_argument("--length", type=int, default=4)
    treatment = ap.add_mutually_exclusive_group()
    treatment.add_argument("--calibrate", action="store_true")
    treatment.add_argument("--tails", action="store_true")
    a = ap.parse_args()
    test(a.raw, a.folder, a.category, a.at, a.length, a.calibrate, a.tails)
