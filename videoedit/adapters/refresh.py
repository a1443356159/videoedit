"""Two conditional reads of one noisy state. Keep the full route for motion."""

import numpy as np
import torch

from videoedit.projection import align, fuse
from videoedit.subject import masks
from videoedit.zones import Zones

from .self_forcing import u8
from .sf_model import TOKENS, F, Rollout


class Refresh:
    def __init__(self, policy, r, vae, category):
        if not (0 < policy["strength"] <= 1 and 0 <= policy["static"] <= 1):
            raise ValueError("Bad route gain")
        self.policy = policy
        self.vae, self.category = vae, category
        self.zones = Zones()
        self.alt = Rollout(r.net, r.condition, r.seed)
        self.risk = None
        self.frozen = policy.get("auxiliary", "recent") == "early"
        if policy.get("auxiliary", "recent") not in ("early", "recent"):
            raise ValueError("Unsupported context")

    def anchor(self, b, z):
        if b <= 2 or self.frozen:
            self.alt.commit(b - 1, z)

    def observe(self, b, rgb, alpha, event):
        self.risk = self.zones.observe(b, rgb, alpha)
        self.old = alpha[-1]
        if not np.isfinite(self.risk).all() or not (0 <= self.risk.min() <= self.risk.max() <= 1):
            raise ValueError("Invalid risk")
        event["risk_mass"] = float(self.risk.sum() / max(1, (self.old > 160).sum()))

    def apply(self, r, kept, selected, event):
        self.event = event
        self.weight = None
        self.prev = selected[-1]
        return selected, None

    def draft_mask(self, clean):
        vae = self.vae
        saved = [x.clone() if torch.is_tensor(x) else x for x in vae.model._feat_map]
        try:
            draft = u8(
                vae.decode_to_pixel(clean, use_cache=True)[0, 2::4].permute(0, 2, 3, 1) * 0.5 + 0.5
            )
        finally:
            vae.model.clear_cache()
            vae.model._feat_map = saved
        seg = masks(draft, self.category)
        return np.stack([align(self.risk, self.old, x * 255) for x in seg])

    def refine(self, j, x, t, clean):
        if j == 2 and self.risk.max() > 0.05:
            alpha = self.draft_mask(clean)
            if alpha.max() > 0.05:
                self.weight = (
                    self.policy["strength"] * torch.from_numpy(alpha).to(x.device)[None, :, None]
                )
                for layer in self.alt.kv:
                    for key in ("global_end_index", "local_end_index"):
                        layer[key].fill_((3 if self.frozen else 2) * F * TOKENS)
                if not self.frozen:
                    self.alt.commit(2, self.prev)
                self.event.update(
                    action=int((alpha > 0.05).sum()),
                    aux=[1, 2, 3 if self.frozen else self.event["b"] - 1],
                )
        if j in (2, 3) and self.weight is not None:
            other = self.alt.predict(x, t, 3)
            out = fuse(clean, other, self.weight, self.policy["static"])
            self.event[f"delta{j}"] = float((out.float() - clean.float()).square().mean().sqrt())
            return out
        return clean
