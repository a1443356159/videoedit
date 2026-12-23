"""Only the model's next prefill sees the replacement. Never replace emitted frames."""

import cv2 as cv
import numpy as np
import torch

from videoedit.palette import correct, shifts, stats
from videoedit.projection import align
from videoedit.zones import Zones

from .sf_model import DT, F, encode


class PaletteHistory:
    def __init__(self, policy, vae):
        self.policy = policy
        for channel in ("light", "color"):
            if not (0 <= policy[channel + "_gain"] <= 1 and 0 <= policy[channel + "_cap"] <= 32):
                raise ValueError("Invalid channel settings")
        if not 2 <= policy["blur"] <= 16:
            raise ValueError("Invalid blur")
        self.vae = vae
        self.ref = []
        self.zones = Zones()
        self.changes = {}
        self.tail = None

    def observe(self, b, rgb, alpha, event):
        self.changes.pop(b - 5, None)
        previous = self.tail
        self.tail = rgb[-9:].copy()
        risk = self.zones.observe(b, rgb, alpha)
        event["risk_mass"] = float(risk.sum() / max(1, (alpha[-1] > 160).sum()))
        now = stats(rgb, alpha)
        if b <= 3:
            if now is not None:
                self.ref.append(now)
            return
        if b < 5 or risk.max() <= 0.05 or len(self.ref) < 2 or now is None:
            return
        lut = shifts(now, np.median(self.ref, axis=0), self.policy)
        fields = np.stack([align(risk, alpha[-1], m, (m.shape[1], m.shape[0])) for m in alpha])
        target = np.stack(
            [
                correct(x, m, f, lut, self.policy["blur"])
                for x, m, f in zip(rgb, alpha, fields, strict=True)
            ]
        )
        if np.array_equal(rgb, target):
            return
        assert np.array_equal(rgb[alpha <= 130], target[alpha <= 130])

        def compressed(frames):
            window = (
                torch.as_tensor(np.concatenate([previous, frames]), device="cuda").float() / 255
            )
            return encode(self.vae, window.to(DT))[:, -F:].float()

        saved = [x.clone() if torch.is_tensor(x) else x for x in self.vae.model._feat_map]
        try:
            delta = compressed(target) - compressed(rgb)
        finally:
            self.vae.model.clear_cache()
            self.vae.model._feat_map = saved
        support = np.stack([cv.resize(f, (104, 60), interpolation=cv.INTER_AREA) for f in fields])
        support = support.reshape(3, 4, 60, 104).max(1)
        gate = torch.as_tensor(np.clip(support * 4, 0, 1), device="cuda")[None, :, None]
        delta *= gate
        rms = delta.square().mean(2, keepdim=True).sqrt()
        delta *= 0.35 / rms.clamp_min(0.35)
        if delta.any():
            self.changes[b] = delta
            event.update(
                write_rms=delta.square().mean().sqrt().item(),
                rgb_change=float(
                    np.abs(rgb.astype(float) - target).sum() / (3 * max(1, (alpha > 130).sum()))
                ),
            )

    def apply(self, r, kept, selected, event):
        used = [b for b in kept if b in self.changes]
        event.update(rewritten=used, action=len(used))
        return [
            (z.float() + self.changes[b]).to(z.dtype) if b in self.changes else z
            for b, z in zip(kept, selected, strict=True)
        ], None
