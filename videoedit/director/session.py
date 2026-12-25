"""Append-only branches on disk, with the same public API for each backend."""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def put(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def anchored_history(block, size=6):
    """First block and most recent predecessors, in chronological order."""
    if block <= 1:
        return ()
    return (1, *range(max(2, block - size + 1), block))


def name_of(s):
    if not isinstance(s, str) or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,55}", s):
        raise ValueError("Use letters, digits, hyphen and underscore")
    return s


def change(rgb, latent, proposed):
    if proposed is None:
        return None, None
    x = np.asarray(proposed)
    if x.shape == rgb.shape and x.dtype == np.uint8:
        ref, kind = rgb, "rgb"
    elif x.shape == latent.shape and np.issubdtype(x.dtype, np.floating):
        ref, kind = latent, "latent"
        x = x.astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite latent")
    else:
        raise ValueError(
            f"Return None, RGB uint8 {rgb.shape}, or floating latent {latent.shape}"
        )
    if np.array_equal(x, ref):
        return None, None
    return kind, np.ascontiguousarray(x)


class Session:
    """Persist branches and budgets while the caller owns the world model and policy."""

    def __init__(self, root, task, backend):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.prompt = task["prompt"]
        self.blocks = task["blocks"]
        self.fps = task["fps"]
        self.limit = task.get("limit", self.blocks * 3)
        self.seed = task["seed"]
        self._tag = digest(
            np.frombuffer(json.dumps(task, sort_keys=True).encode(), dtype=np.uint8)
        )
        saved = self.root / "task.json"
        if saved.exists() and read(saved) != task:
            raise ValueError("Different task in this workspace")
        put(saved, task)
        self._usage = self.root / "usage.json"
        self._used = read(self._usage) if self._usage.exists() else 0

    @property
    def remaining(self):
        return self.limit - self._used

    def info(self, name):
        info = read(self.root / name_of(name) / "branch.json")
        if info["task"] != self._tag:
            raise ValueError("Foreign branch")
        return info

    def _path(self, name, b):
        data = self.info(name)
        if type(b) is not int or not 1 <= b <= data["end"]:
            raise ValueError("Block not on branch")
        return self.root / name_of(data["owners"][b - 1]) / f"b{b:04}"

    def rgb(self, name, b):
        return np.load(self._path(name, b) / "rgb.npy", allow_pickle=False)

    def latent(self, name, b):
        return self.backend.load(self._path(name, b)).float().cpu().numpy()[0].copy()

    def _event(self, kind, **fields):
        with (self.root / "events.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(at=time.time(), kind=kind, **fields)), file=f)

    def detail(self, rgb, mask, strength=1.0):
        from .methods import edit

        out = edit(rgb, mask, strength)
        self._event("detail", **getattr(self, "_active", {}))
        return out

    def transfer(self, rgb, aligned, mask, strength=1.0):
        from .methods import edit

        out = edit(rgb, mask, strength, aligned)
        self._event("transfer", **getattr(self, "_active", {}))
        return out

    def trajectory(self, times, keys, states, velocity=None):
        from .motion import trajectory

        out = trajectory(times, keys, states, velocity)
        self._event("trajectory", **getattr(self, "_active", {}))
        return out

    def deform(self, frame, mask, plate, src, dst):
        from .motion import deform

        out = deform(frame, mask, plate, src, dst)
        self._event("deform", **getattr(self, "_active", {}))
        return out

    def render(
        self,
        name,
        end,
        source=None,
        start=None,
        hook=None,
        steps=None,
        *,
        history=None,
    ):
        if (self.root / "final.json").exists():
            raise RuntimeError("Selection closed")
        name = name_of(name)
        prior = [] if source is None else self.info(source)["owners"]
        start = len(prior) + 1 if start is None else start
        if (
            type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end <= self.blocks
            or start > len(prior) + 1
        ):
            raise ValueError("Invalid branch interval")
        steps = tuple(self.backend.steps if steps is None else steps)
        if any(type(s) is not int or s not in self.backend.steps for s in steps):
            raise ValueError("Unknown denoising step")
        if end - start + 1 > self.remaining:
            raise ValueError(f"Need {end - start + 1} blocks but {self.remaining} left")
        if history is not None and (
            not callable(history) or not hasattr(self.backend, "plan")
        ):
            raise ValueError("This backend needs a supported history callback")
        p = self.root / name
        p.mkdir(exist_ok=False)
        owners = prior[: start - 1]
        data = {
            "task": self._tag,
            "source": source,
            "start": start,
            "end": start - 1,
            "owners": owners,
            "steps": steps,
        }
        put(p / "branch.json", data)
        parents = [self._path(source, b) for b in range(1, start)]
        timer = time.perf_counter()
        self.backend.restore(parents, self.seed)
        self._event("restore", branch=name, seconds=time.perf_counter() - timer)
        history_ids = getattr(self.backend, "history_ids", anchored_history)
        for b in range(start, end + 1):
            if history is not None:
                ids = tuple(history_ids(b))
                self.backend.plan(b, ids, history(b, ids), parents)
            self._used += 1
            put(self._usage, self._used)
            path = p / f"b{b:04}"
            path.mkdir()
            self._active = {"branch": name, "block": b}
            timer = time.perf_counter()
            ok = False
            try:
                self.backend.block(path, b, hook, steps)
                ok = True
            finally:
                self._event(
                    "compute",
                    **self._active,
                    ok=ok,
                    seconds=time.perf_counter() - timer,
                )
                self._active = {}
            parents.append(path)
            owners.append(name)
            data["end"] = b
            put(p / "branch.json", data)
            print(name, b, flush=True)
        return name

    def sheet(self, name, blocks, file, n=3, width=320):
        from PIL import Image, ImageDraw

        blocks = list(blocks)
        result = None
        for i, b in enumerate(blocks):
            frames = self.rgb(name, b)
            h = round(width * frames.shape[1] / frames.shape[2])
            if result is None:
                result = Image.new("RGB", (n * width + 38, len(blocks) * h), "#182127")
            ImageDraw.Draw(result).text(
                (2, i * h + h // 2), str(b), fill="white", font_size=15
            )
            for j, a in enumerate(
                np.linspace(0, len(frames) - 1, n).round().astype(int)
            ):
                im = Image.fromarray(frames[a]).resize(
                    (width, h), Image.Resampling.LANCZOS
                )
                result.paste(im, (38 + j * width, i * h))
        result.save(file, quality=95)

    def export(self, name, file):
        import imageio_ffmpeg as ff

        total = self.info(name)["end"]
        h, w = self.rgb(name, 1).shape[1:3]
        enc = ff.write_frames(
            str(file),
            (w, h),
            fps=self.fps,
            codec="libx264",
            quality=None,
            macro_block_size=1,
            output_params=[
                "-crf",
                "16",
                "-threads",
                "3",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
            ],
        )
        enc.send(None)
        try:
            for b in range(1, total + 1):
                for frame in self.rgb(name, b):
                    enc.send(frame.tobytes())
        finally:
            enc.close()

    def finish(self, name):
        if self.info(name)["end"] != self.blocks:
            raise ValueError("Incomplete clip")
        if (self.root / "final.json").exists():
            raise FileExistsError("Already finished")
        self.export(name, self.root / "final.mp4")
        put(self.root / "final.json", {"name": name, "used": self._used})
        self._event("submitted", branch=name, used=self._used)
