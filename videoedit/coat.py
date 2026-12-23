"""Frozen early material reference for a single side-on moving subject.

No donor silhouette, pose or low-frequency RGB is copied. All coordinates are
reconstructed locally so a replay can start with only the committed prefix.
"""

import cv2 as cv
import numpy as np

from .appearance_metrics import blur, detail, regions

NAMES = {"coat", "fiber", "tuft", "ridge", "flat", "glow", "amber", "gold", "loss"}


def ramp(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


def frame_coords(m):
    # Robust trunk extent via inner mask mass. Downweight feet and thin tails.
    binary = (m > 0.5).astype("uint8")
    dist = cv.distanceTransform(binary, cv.DIST_L2, 5)
    mass = np.minimum(dist, 25).sum(0)
    if mass.sum() < 500:
        return None
    w = m.shape[1]
    q = np.interp([0.18, 0.5, 0.80], np.cumsum(mass) / mass.sum(), np.arange(w))
    scale = float(q[2] - q[0])
    if scale < 30:
        return None
    x = np.arange(w, dtype="float32")
    top = np.argmax(binary, axis=0).astype("float32")
    ok = mass > 0.22 * mass.max()
    top = np.interp(x, x[ok], top[ok]).astype("float32")
    top = cv.GaussianBlur(top[None, :], (0, 1), max(4.0, scale * 0.078))
    return float(q[1]), scale, top, dist


def distributed(img, sel):
    fine = detail(img.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722]))[0]
    power = blur(fine * fine, 3.0)
    return float(np.mean(power[sel] > 1.5**2))


def lab8(img):
    return cv.cvtColor(img.astype("float32") / 255, cv.COLOR_RGB2LAB)


class Coat:
    def __init__(self, images, masks):
        pool = []
        for img, m in zip(images, masks, strict=True):
            core = regions(m).get("core")
            coords = frame_coords(m)
            if core is None or core.sum() < 250 or coords is None:
                continue
            area = distributed(img, core)
            # Prefer ordered, distributed detail and a representative visible torso.
            pool.append((area, coords, img, m))
        if not pool:
            raise ValueError("No reliable material anchor")
        self.area = float(np.median([x[0] for x in pool]))
        median = float(np.median([x[1][1] for x in pool]))
        index = max(
            range(len(pool)), key=lambda i: pool[i][0] - 0.7 * abs(pool[i][1][1] / median - 1)
        )
        _, self.ref, im, _ = pool[index]
        self.anchor = index
        lab = lab8(im)
        l = lab[..., 0]
        g4 = blur(l, 4.0)
        fiber = 10 * np.tanh((blur(l, 0.65) - g4) / 10)
        tuft = 9 * np.tanh((g4 - blur(l, 10)) / 9)
        self.features = np.dstack((fiber, tuft, blur(lab, 9.0), self.ref[3])).astype("float32")
        self.reset()

    def reset(self):
        # DIS may retain a pyramid configuration between calls on small crops.
        self.flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        self.last = None

    def begin(self, past, masks):
        self.reset()
        score = []
        for img, m in zip(past, masks, strict=True):
            core = regions(m).get("core")
            if core is not None and core.sum() >= 120:
                score.append(distributed(img, core))
        if not score:
            raise ValueError("Missing committed coat measurements")
        self.loss = float(ramp((self.area - np.median(score)) / max(0.10, 0.45 * self.area)))
        # Warm start each block using committed frames, not prior proposals.
        for im, m in zip(past[-3:], masks[-3:], strict=True):
            self.maps(im, m)

    def maps(self, im, m):
        h, w = m.shape
        cur = frame_coords(m)
        if cur is None:
            self.reset()
            return None
        cx, span, top, dist = cur
        rx, refspan, rtop, _ = self.ref
        y, x = np.indices((h, w), dtype="float32")
        u = (x - cx) / span
        v = (y - top) / span
        mx = rx + u * refspan
        my = (
            cv.remap(rtop, mx, np.zeros_like(mx), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            + v * refspan
        )
        gray = cv.resize(
            cv.cvtColor(im, cv.COLOR_RGB2GRAY), (w // 2, h // 2), interpolation=cv.INTER_AREA
        )
        if self.last is not None:
            prev, px, py, pm = self.last
            # Advect reference addresses, discarding occlusions and limiting drift.
            back = self.flow.calc(gray, prev, None)
            forward = self.flow.calc(prev, gray, None)
            iy, ix = np.indices(gray.shape, dtype="float32")
            err = np.linalg.norm(
                back + cv.remap(forward, ix + back[..., 0], iy + back[..., 1], cv.INTER_LINEAR),
                axis=2,
            )
            flow = 2 * cv.resize(back, (w, h))
            tx, ty = x + flow[..., 0], y + flow[..., 1]
            warped = cv.remap(np.dstack((px, py, pm)), tx, ty, cv.INTER_LINEAR)
            dx, dy = warped[..., 0] - mx, warped[..., 1] - my
            alpha = (
                0.89
                * ramp((2.0 - cv.resize(err, (w, h))) / 1.6)
                * ramp((warped[..., 2] - 0.4) / 0.5)
            )
            alpha *= ramp((0.14 - np.hypot(dx, dy) / refspan) / 0.09)
            mx = mx + blur(alpha * dx, 2.3)
            my = my + blur(alpha * dy, 2.3)
        self.last = (gray, mx, my, m)
        support = (
            ramp((u + 0.91) / 0.33)
            * ramp((0.62 - u) / 0.26)
            * ramp((0.85 - v) / 0.33)
            * ramp((dist - 4) / 10)
        )
        return mx, my, support

    def fields(self, im, m, ctx):
        maps = self.maps(im, m)
        if maps is None:
            return {k: 0.0 for k in NAMES}
        mx, my, support = maps
        src = cv.remap(self.features, mx, my, cv.INTER_LINEAR)
        l = ctx["l"]
        diff = src[..., 2:5] - blur(np.dstack((l, ctx["a"], ctx["b"])), 9.0)
        band = l - blur(l, 4.0)
        flat = ramp((6 - np.sqrt(blur(band * band, 4.0))) / 5)
        return {
            "coat": support * ramp((src[..., 5] - 6) / 12),
            "fiber": src[..., 0],
            "tuft": src[..., 1],
            "ridge": 12 * np.tanh(band / 12),
            "flat": flat,
            "glow": np.clip(diff[..., 0], -18, 18),
            "amber": np.clip(diff[..., 1], -12, 12),
            "gold": np.clip(diff[..., 2], -20, 20),
            "loss": self.loss,
        }
