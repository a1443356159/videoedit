"""Causal routing. The detector reads only previously committed RGB."""

import math

import cv2 as cv
import numpy as np

from .appearance_metrics import detail


def feature(im, mask, span=256):
    x, y, w, h = cv.boundingRect((mask > 170).astype(np.uint8))
    if w < 64 or h < 32 or h > 4 * w:
        return None
    size = (span, round(h * span / w))
    core = cv.resize(mask[y : y + h, x : x + w], size, interpolation=cv.INTER_AREA) > 190
    core = (
        cv.erode(
            core.astype(np.uint8),
            np.ones((13, 13), np.uint8),
            borderType=cv.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    if core.sum() < 256:
        return None
    rgb = cv.resize(
        im[y : y + h, x : x + w], size, interpolation=cv.INTER_AREA if span < w else cv.INTER_LINEAR
    )
    lum = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("float32")
    f, m, _ = detail(lum)
    fine = np.abs(f[core])
    spread = fine.mean() ** 2 / (np.mean(fine**2) + 1e-6)
    ab = np.median(cv.cvtColor(rgb, cv.COLOR_RGB2Lab)[core, 1:], axis=0)
    return np.array([np.median(fine), np.median(np.abs(m[core])), spread, *ab], float)


def distance(now, ref):
    ratio = np.maximum(now[:3], 0.01) / np.maximum(ref[:3], 0.01)
    return np.r_[np.abs(np.log(ratio)), np.linalg.norm(now[3:] - ref[3:]) / 32]


def common_support(alpha, rows=30, cols=52):
    # A V change shared across all three latent times must be interior at all times.
    if len(alpha) != 12:
        raise ValueError("Expected three groups of four masks")
    m = np.stack([cv.resize(a, (cols, rows), interpolation=cv.INTER_AREA) for a in alpha])
    return m.reshape(3, 4, rows, cols).mean(axis=1).min(axis=0) > 200


def indices(support, offset=0):
    """Pairs of at least two foreground tokens within the same 2x2 cell."""
    h, w = support.shape
    order = np.arange(h * w).reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    ok = support.ravel()[order]
    index = np.where(ok, order + offset, -1)
    return index[ok.sum(1) >= 2]


def contract(v, index, strength, plane=1560):
    """Only alter V. Preserve spatial DC per cell and temporal increments pre-rounding."""
    import torch

    if index.numel() == 0:
        return
    valid = index >= 0
    # Gather only affected positions, [3, cells, 4, heads * head_dim].
    ids = index.clamp(min=0)[None] + torch.arange(3, device=v.device)[:, None, None] * plane
    values = v[0].flatten(1)
    group = values[ids].float()
    static = group.mean(0)
    dc = (static * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
    adjustment = (dc[:, None] - static) * strength[:, None, None]
    out = group + adjustment[None]
    values[ids[:, valid]] = out[:, valid].to(v.dtype)


def validate(policy):
    if policy["mode"] != "value" or policy["after_step"] not in (1, 2, 3):
        raise ValueError("Unsupported route")
    if policy["protect_recent"] not in (0, 1) or policy["persistence"] not in (1, 2, 3):
        raise ValueError("Unsupported history")
    weights = policy["weights"]
    if (
        len(weights) != 4
        or not all(0 <= x <= 1 for x in weights)
        or not math.isclose(sum(weights), 1)
    ):
        raise ValueError("Invalid feature weights")
    if not (0 <= policy["strength"] <= 1 and 0 <= policy["start"] < policy["full"] <= 10):
        raise ValueError("Invalid gain or thresholds")


class Router:
    def __init__(self, policy):
        validate(policy)
        self.policy = policy
        self.ref = []
        self.streak = 0
        self.memory = {}

    def observe(self, b, rgb, alpha, event):
        features = [f for x, m in zip(rgb, alpha, strict=True) if (f := feature(x, m)) is not None]
        now = np.median(features, axis=0) if 2 * len(features) >= len(rgb) else None
        info = event["observation"] = {"valid": len(features)}
        if now is not None:
            info["features"] = now.tolist()
        if b <= 3:
            if now is not None:
                self.ref.append(now)
            return
        if now is None or len(self.ref) < 2:
            self.streak = 0
            return
        p = self.policy
        d = distance(now, np.median(self.ref, axis=0))
        score = float(d @ p["weights"])
        self.streak = self.streak + 1 if score > p["start"] else 0
        gain = 0.0
        if self.streak >= p["persistence"]:
            gain = p["strength"] * min(1.0, (score - p["start"]) / (p["full"] - p["start"]))
        info.update(score=score, gain=gain, components=d.tolist())
        self.memory[b] = (gain, common_support(alpha))
        self.memory.pop(b - 5, None)

    def apply(self, r, kept, selected, event):
        import torch

        p = self.policy
        groups, amounts = [], []
        affected = {}
        for i, b in enumerate(kept):
            if b >= event["b"] - p["protect_recent"] or b not in self.memory:
                continue
            gain, support = self.memory[b]
            if gain <= 0:
                continue
            ids = indices(support, i * 3 * 1560)
            if len(ids):
                groups.append(ids)
                amounts.extend([gain] * len(ids))
                affected[b] = int((ids >= 0).sum()) * 3
        event["affected"] = affected
        if not groups:
            return selected, None
        event["action"] = sum(affected.values())
        device = r.kv[0]["v"].device
        index = torch.as_tensor(np.concatenate(groups), device=device)
        strength = torch.tensor(amounts, device=device, dtype=torch.float32)

        def tap(step, z):
            if step == p["after_step"]:
                for layer in r.kv:
                    contract(layer["v"], index, strength)
            return z

        return selected, tap
