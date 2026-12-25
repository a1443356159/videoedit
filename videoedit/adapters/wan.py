"""Self Forcing / Wan block renderer for a trusted director session."""

import cv2
import numpy as np
import torch

from ..director.session import anchored_history, change, digest, put
from .self_forcing import prefill, store, u8
from .sf_model import (
    DT,
    TOKENS,
    F,
    Rollout,
    encode,
    encode_prompts,
    load_net,
    load_vae,
)
from .wan_history import HISTORY_SIZE, STEPS, install, prepare, selection


def identify(z):
    return digest(z.float().cpu().numpy())


class Wan:
    steps = STEPS

    @staticmethod
    def history_ids(block):
        return anchored_history(block, HISTORY_SIZE)

    @torch.inference_mode()
    def __init__(self, prompt):
        cv2.setNumThreads(1)
        self.emb = encode_prompts({"p": prompt})["p"]
        self.r = Rollout(load_net(), self.emb, 0)
        self.vae = load_vae()
        self.aux = None

    def load(self, folder):
        return torch.load(folder / "latent.pt", map_location="cuda", weights_only=True)

    def _decode(self, z):
        return (
            self.vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5
            + 0.5
        )

    def _read(self, z):
        cache = self.vae.model._feat_map
        self.vae.model._feat_map = [
            v.clone() if torch.is_tensor(v) else v for v in cache
        ]
        try:
            return self._decode(z)
        finally:
            self.vae.model._feat_map = cache

    def _append(self, z, frames):
        self.history.append(z)
        if len(self.history) > HISTORY_SIZE:
            self.history = self.history[:1] + self.history[1 - HISTORY_SIZE :]
        self.tail = (self.tail + [frames])[-2:]

    @torch.inference_mode()
    def restore(self, folders, seed):
        self.pending = None
        self.r.seed = seed
        self.vae.model.clear_cache()
        self.history = []
        self.tail = []
        for f in folders:
            z = self.load(f)
            self._append(z, self._decode(z))

    def plan(self, b, ids, request, parents):
        self.pending = None
        if request:
            selected = selection(request, b, ids)
            self.pending = prepare(
                request, selected, tuple(parents), self.load, self.r.kv, (F, TOKENS), DT
            )
        elif request is not None and request != {}:
            raise ValueError("History callback must return a dict or None")

    def _context(self):
        plan, self.pending = self.pending, None
        if plan is None:
            return self.history, prefill(self.r, self.history, self.emb), None, {}
        reads, patch, alt, trace = plan
        pos = install(self.r, self.emb, reads, patch, prefill, F * TOKENS)
        if not alt:
            return reads, pos, None, trace
        refs, alpha, steps = alt
        if self.aux is None:
            self.aux = Rollout(self.r.net, self.emb, self.r.seed)
        aux_pos = prefill(self.aux, refs, self.emb)
        trace["extra_predictions"] = 0

        def refine(s, x, t, clean):
            if s not in steps:
                return clean
            other = self.aux.predict(x, t, aux_pos)
            trace["extra_predictions"] += 1
            return torch.lerp(clean.float(), other.float(), alpha).to(clean.dtype)

        return reads, pos, refine, trace

    def _write_rgb(self, z, x, raw, goal):
        before = torch.cat(self.tail + [x])[-33:].float()
        if (len(before) - 1) % 4:
            raise ValueError("Misaligned causal prefix")
        after = before.clone()
        delta = torch.as_tensor(goal.astype(np.float32) - raw, device=x.device) / 255
        after[-len(raw) :] = (before[-len(raw) :] + delta).clamp(0, 1)
        # Wan.encode clears the decoder's temporal cache on entry and exit.
        cache = self.vae.model._feat_map
        try:
            a = encode(self.vae, after.to(DT))[:, -F:]
            b = encode(self.vae, before.to(DT))[:, -F:]
        finally:
            self.vae.model._feat_map = cache
        return (z.float() + (a - b).float()).to(DT)

    @torch.inference_mode()
    def block(self, path, b, hook, steps):
        r = self.r
        reads, pos, refine, intervention = self._context()
        seen = [identify(z) for z in reads]
        edits = []

        def tap(s, z):
            if hook is None or s not in steps:
                return z
            x = self._read(z)
            raw = u8(x)
            lat = z[0].float().cpu().numpy()
            with torch.inference_mode(False):
                proposed = hook(b, s, raw.copy(), lat.copy())
            kind, target = change(raw, lat, proposed)
            if kind is None:
                return z
            if kind == "rgb":
                new = self._write_rgb(z, x, raw, target)
            else:
                new = torch.as_tensor(target.copy(), device=z.device, dtype=DT)[None]
            if not torch.isfinite(new).all():
                raise ValueError("Non-finite writeback")
            now = u8(self._read(new))
            folder = path / f"s{s}"
            folder.mkdir()
            np.save(folder / "target.npy", target)
            np.save(folder / "before.npy", raw)
            np.save(folder / "after.npy", now)
            edits.append(
                {
                    "step": s,
                    "kind": kind,
                    "input": identify(z),
                    "output": identify(new),
                    "target": digest(target),
                    "rgb_mae": float(np.abs(raw.astype(float) - now).mean()),
                    "latent_rms": (z.float() - new.float())
                    .square()
                    .mean()
                    .sqrt()
                    .item(),
                }
            )
            return new

        z = r.sample(pos, tap, noise_index=b - 1, refine=refine)
        if not torch.isfinite(z).all():
            raise ValueError("Non-finite final latent")
        x = self._decode(z)
        rgb = u8(x)
        if len(rgb) != (9 if b == 1 else 12):
            raise ValueError("Incorrect decoded length")
        torch.save(z.cpu().clone(), path / "latent.pt")
        np.save(path / "rgb.npy", rgb)
        store(path / "frames", rgb)
        put(
            path / "trace.json",
            {
                "block": b,
                "seed": r.seed,
                "history": seen,
                "intervention": intervention,
                "edits": edits,
                "latent": identify(z),
                "rgb": digest(rgb),
            },
        )
        self._append(z, x)
