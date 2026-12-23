"""Causal block admission for a six-block Self Forcing prefill."""

import math
import statistics


def check(rule):
    keys = {"category", "method", "reason", "recent", "anchors", "threshold", "weights"}
    if type(rule) != dict or set(rule) != keys:
        raise ValueError("Expected a complete history rule")
    if (
        rule["method"] not in ("score", "fixed", "local", "framing")
        or type(rule["reason"]) != str
        or not rule["reason"].strip()
        or type(rule["category"]) != str
        or not rule["category"].replace(" ", "").isalpha()
    ):
        raise ValueError("Invalid history method or subject")
    for k in ("recent", "anchors"):
        if type(rule[k]) != int or not 1 <= rule[k] <= 3:
            raise ValueError("Retain 1-3 anchors and 1-3 recent blocks")
    weights = rule["weights"]
    if (
        type(weights) != list
        or len(weights) != 5
        or not all(type(w) in (float, int) and 0 <= w <= 1 for w in weights + [rule["threshold"]])
        or not math.isclose(sum(weights), 1.0, abs_tol=1.0e-6)
    ):
        raise ValueError("Expected threshold in [0,1] and five normalized weights")
    return rule


def measure(images, category, *, token_masks=None, block=None):
    import numpy as np

    from .appearance_metrics import detail, regions
    from .coat import lab8
    from .subject import masks

    stats = []
    probs = masks(images, category)
    if token_masks is not None:
        token_masks[block] = torso_tokens(probs)
    for im, m in zip(images, probs, strict=True):
        roi = regions(m)
        if not roi or min(roi[k].sum() for k in ("core", "lower")) < 120:
            continue
        core = roi["core"]
        fine, mid, _ = detail(im.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722]))
        f = np.abs(fine[core])
        lab = lab8(im)
        _, a, b = lab[roi["lower"]].T
        stats.append(
            [
                np.median(f),
                np.median(np.abs(mid[core])),
                f.mean() ** 2 / (np.mean(f * f) + 1e-6),
                np.median(lab[..., 0][core]),
                100 * np.mean((a < -5) & (b > 12)),
                float(np.mean(m > 0.5)),
            ]
        )
    if len(stats) * 2 < len(images):
        return None
    return np.median(stats, axis=0).tolist()


def route(policy, measurements, block):
    """Only B1..3 and five preceding blocks can be selected. Keep chronological order."""
    if block < 4:
        raise ValueError("Need three completed reference blocks")
    fixed = set(range(1, 1 + policy["anchors"])) | set(range(block - policy["recent"], block))
    pool = set(range(max(1, block - 5), block))
    if policy["method"] == "fixed":
        return sorted(fixed), {}
    early = [measurements.get(i) for i in (1, 2, 3) if measurements.get(i) is not None]
    if not early:
        raise ValueError("Missing early quality reference")
    ref = [statistics.median(a) for a in zip(*early, strict=True)]
    if policy["method"] == "framing":
        last = measurements.get(block - 1)
        ratio = last[5] / max(ref[5], 1.0e-6) if last else 2.0
        # Restore contiguous camera and motion cues when the subject grows too large.
        required = 3 if ratio >= 1.38 else 2 if ratio >= 1.25 else 1
        fixed.update(range(block - required, block))

    def score(row):
        if row is None:
            return 0.0
        fit = [min(x, y) / max(1.0e-6, x, y) for x, y in zip(row[:4], ref[:4], strict=True)]
        fit.append(max(0.0, 1.0 - row[4] / 15))
        return sum(a * b for a, b in zip(policy["weights"], fit, strict=True))

    scores = {i: score(measurements.get(i)) for i in sorted(pool)}
    ranked = sorted(pool - fixed, key=lambda i: (scores[i], i), reverse=True)
    keep = fixed | set([i for i in ranked if scores[i] >= policy["threshold"]][: 6 - len(fixed)])
    return sorted(keep), scores


def torso_tokens(probs):
    """Map a block of decoded RGB masks to a 3 by 30 by 52 token grid."""
    import cv2 as cv
    import numpy as np

    if probs.shape not in ((9, 480, 832), (12, 480, 832)):
        raise ValueError("Expected Wan blocks of 9 or 12 frames at 832x480")
    cut = 1 if len(probs) == 9 else 4
    bins = []
    for chunk in (probs[:cut], probs[cut : cut + 4], probs[cut + 4 :]):
        rois = []
        for m in chunk:
            y, x = np.nonzero(m > 0.5)
            if len(y) < 300:
                continue
            box = np.zeros_like(m)
            x0, x1 = x.min(), x.max()
            y0, y1 = y.min(), y.max()
            box[
                y0 : int(y0 + 0.69 * (y1 - y0)),
                int(x0 + 0.20 * (x1 - x0)) : int(x0 + 0.79 * (x1 - x0)),
            ] = 1
            rois.append(cv.resize(box * m, (52, 30), interpolation=cv.INTER_AREA))
        bins.append(np.mean(rois, axis=0) > 0.24 if rois else np.zeros((30, 52), bool))
    return np.stack(bins).ravel()


def trim_tokens(cache, drop):
    """Compact local KV storage after prefill. Keep the original RoPE and global offsets."""
    import numpy as np
    import torch

    if drop.dtype != np.bool_ or drop.ndim != 1 or drop.all():
        raise ValueError("Expected a nonempty retained prefix")
    if not drop.any():
        return 0
    kept = torch.as_tensor(np.flatnonzero(~drop), device=cache[0]["k"].device)
    for layer in cache:
        if int(layer["local_end_index"].item()) != len(drop):
            raise ValueError("Mask does not match the current KV length")
        for key in ("k", "v"):
            buf = layer[key]
            buf[:, : len(kept)].copy_(buf.index_select(1, kept))
        layer["local_end_index"].fill_(len(kept))
    return int(drop.sum())
