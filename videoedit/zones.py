"""Causal local appearance drift in object-relative coordinates."""

import cv2 as cv
import numpy as np

_ROWS, _COLS = 4, 5


def _box(mask):
    return cv.boundingRect((mask > 170).astype(np.uint8))


def _features(rgb, mask):
    x, y, w, h = _box(mask)
    if min(w, h) < 16 or w * h < 512:
        return None
    # Keep the aspect ratio so that changes of object scale do not look like blur.
    scale = 256 / max(w, h)
    size = round(w * scale), round(h * scale)
    if min(size) < 24:
        return None
    roi = np.s_[y : y + h, x : x + w]
    support = cv.resize(mask[roi], size, interpolation=cv.INTER_AREA) > 190
    core = cv.erode(
        support.astype(np.uint8),
        np.ones((9, 9), np.uint8),
        borderType=cv.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if core.sum() < 256:
        return None
    interp = cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR
    im = cv.resize(rgb[roi], size, interpolation=interp)
    ab = cv.cvtColor(im, cv.COLOR_RGB2Lab)[:, :, 1:]
    gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY).astype(np.float32)
    fine = np.abs(cv.GaussianBlur(gray, (0, 0), 0.7) - cv.GaussianBlur(gray, (0, 0), 1.5))
    out = np.full((_ROWS, _COLS, 7), np.nan, np.float32)
    for i in range(_ROWS):
        for j in range(_COLS):
            cell = np.s_[
                i * size[1] // _ROWS : (i + 1) * size[1] // _ROWS,
                j * size[0] // _COLS : (j + 1) * size[0] // _COLS,
            ]
            valid = core[cell]
            if valid.sum() < 32:
                continue
            # The tails catch new colour casts in shadows and highlights.
            out[i, j, :6] = np.percentile(ab[cell][valid], [15, 50, 85], axis=0).ravel()
            out[i, j, 6] = np.log(0.2 + np.median(fine[cell][valid]))
    return out


def _median(values, minimum):
    # Each cell can be missing independently, e.g. during a stride.
    valid = np.isfinite(values[..., 0]).sum(axis=0) >= minimum
    result = np.full(values.shape[1:], np.nan, np.float32)
    if valid.any():
        result[valid] = np.nanmedian(values[:, valid], axis=0)
    return result


class Zones:
    """Use one instance per sequence. Only B1–3 contribute to the baseline."""

    def __init__(self):
        self._reference = []
        self._previous = np.zeros((_ROWS, _COLS), np.float32)

    def observe(self, b, rgb, alpha):
        """Return risk on the last committed foreground, in full frame coordinates."""
        out = np.zeros(alpha.shape[1:], np.float32)
        features = [_features(im, m) for im, m in zip(rgb, alpha, strict=True)]
        frames = [f for f in features if f is not None]
        previous = self._previous
        self._previous = np.zeros_like(previous)
        if len(frames) * 2 < len(rgb):
            return out
        frames = np.stack(frames)
        now = _median(frames, max(2, len(frames) // 3))
        if b <= 3:
            self._reference.append(now)
            return out
        if len(self._reference) < 2 or features[-1] is None:
            return out

        reference = np.stack(self._reference)
        base = _median(reference, 2)
        variation = _median(np.abs(reference - base), 2)
        delta = np.maximum(0, np.abs(now - base) - 1.5 * variation)
        # Compare paired Lab coordinates at each quantile. A cast can be
        # confined to one tail, even if the median stays unchanged.
        chroma = np.linalg.norm(delta[..., :6].reshape(_ROWS, _COLS, 3, 2), axis=-1)
        colour = (0.5 * (chroma.max(-1) + chroma.mean(-1)) - 3.0) / 8.0
        texture = (delta[..., 6] - 0.42) / 0.65
        score = np.nan_to_num(np.maximum(colour, texture)).clip(0, 1)
        self._previous = score
        # Dampen one-block excursions without propagating old risks into clear cells.
        gain = 0.7 * score + 0.3 * np.minimum(score, previous)
        x, y, w, h = _box(alpha[-1])
        out[y : y + h, x : x + w] = cv.resize(gain, (w, h), interpolation=cv.INTER_LINEAR)
        out[alpha[-1] <= 170] = 0
        return out
