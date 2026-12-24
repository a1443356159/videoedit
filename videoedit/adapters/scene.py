"""Whole-shot early history guidance. Share the current noise and keep one trajectory."""

import torch


class Scene:
    def __init__(self, rollout, gain, anchor=0):
        self.fixed = anchor
        self.alt = rollout
        self.gain = gain
        self.anchors = []

    def anchor(self, b, z):
        if b <= 2 or b == self.fixed:
            self.anchors.append(z)

    def apply(self, kept, selected, event):
        from .self_forcing import prefill

        self.event = event
        event.update(aux=[1, 2, self.fixed or kept[-1]], scene_gain=self.gain)
        inputs = self.anchors if self.fixed else [*self.anchors, selected[-1]]
        self.pos = prefill(self.alt, inputs, self.alt.condition)

    def refine(self, j, x, t, clean):
        if j > 3:
            return clean
        other = self.alt.predict(x, t, self.pos)
        # Start gently at the seam. Keep the final denoising pass entirely on long history.
        w = torch.linspace(0.35, 1, clean.shape[1], device=x.device)[None, :, None, None, None]
        weight = self.gain * (1, 0.8, 0.45)[j - 1] * w
        out = torch.lerp(clean.float(), other.float(), weight).to(clean.dtype)
        self.event[f"delta{j}"] = float((out.float() - clean.float()).square().mean().sqrt())
        return out
