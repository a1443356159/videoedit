"""Scale-normalized evidence for viewpoint changes. No semantic or 3D pose labels."""

import cv2 as cv
import numpy as np


def crop(rgb, mask):
    """A partial silhouette cannot provide a reliable coordinate frame."""
    h, w = mask.shape
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        (mask > 0.55).astype(np.uint8)
    )
    if n <= 1:
        return None
    idx = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    if stats[idx, cv.CC_STAT_AREA] < 0.8 * stats[1:, cv.CC_STAT_AREA].sum():
        return None
    y, x = np.nonzero(labels == idx)
    if len(x) < 200:
        return None
    l, r, t, b = x.min(), x.max() + 1, y.min(), y.max() + 1
    if min(l, t, w - r, h - b) < 2 or min(r - l, b - t) < 20:
        return None
    size = (240, 112)
    image = cv.resize(rgb[t:b, l:r], size, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    inside = (cv.resize(mask[t:b, l:r].astype(np.float32), size) > 0.55).astype(
        np.uint8
    )
    support = cv.erode(inside, np.ones((5, 5), np.uint8))
    # Texture centroid in the lower third gives a complementary, track-free cue.
    edges = cv.Sobel(gray, cv.CV_32F, 1, 0)
    weights = (np.minimum(abs(edges), 160) * support)[72:].sum(axis=0)
    row = {
        "cx": (l + r) / (2 * w),
        "cy": (t + b) / (2 * h),
        "width": (r - l) / w,
        "aspect": (r - l) / (b - t),
        "fill": len(x) / ((r - l) * (b - t)),
    }
    # Lower-envelope slope across the two lateral thirds. Can reflect banking,
    # posture, occlusion OR yaw. No assumptions about the number of supports.
    cols = (x - l) / (r - l)
    left, right = cols < 0.35, cols > 0.65
    if min(left.sum(), right.sum()) > 50:
        row["tilt"] = (np.percentile(y[right], 99) - np.percentile(y[left], 99)) / (
            np.median(x[right]) - np.median(x[left])
        )
    if weights.sum() > 2000:
        row["balance"] = np.average(np.linspace(0, 1, len(weights)), weights=weights)
    return gray, support, row


def displacement(ref, target):
    """Re-register against a fixed view, never integrate incremental flow."""
    a, mask, _ = ref
    b, inside, _ = target
    pts = cv.goodFeaturesToTrack(a, 120, 0.01, 5, mask=mask)
    if pts is None or len(pts) < 8:
        return {}
    opts = {"winSize": (23, 23), "maxLevel": 2}
    nxt, ok, _ = cv.calcOpticalFlowPyrLK(a, b, pts, None, **opts)
    back, valid, _ = cv.calcOpticalFlowPyrLK(b, a, nxt, None, **opts)
    h, w = b.shape
    x, y = np.rint(nxt[:, 0]).astype(int).T
    keep = ((ok & valid).ravel() > 0) & (
        np.linalg.norm(back - pts, axis=-1).ravel() < 1.4
    )
    keep &= (x >= 0) & (y >= 0) & (x < w) & (y < h)
    keep &= inside[y.clip(0, h - 1), x.clip(0, w - 1)] > 0
    if keep.sum() < 8 or np.ptp(pts[keep, 0, 0]) < w * 0.35:
        return {}
    dx = (nxt - pts)[keep, 0, 0] / w
    center = np.median(dx)
    return {"shift": center, "spread": np.median(abs(dx - center)), "points": len(dx)}


def median(rows):
    if not rows:
        return {}
    values = {}
    for name in sorted(set().union(*rows)):
        present = [r[name] for r in rows if name in r]
        if len(present) * 2 > len(rows):
            values[name] = round(float(np.median(present)), 4)
    return values


def ridges(rgb, box):
    """Projected bright ridges near a subject. No semantic lane or depth inference."""
    if not box:
        return []
    h, w = rgb.shape[:2]
    scale = 416 / w
    grey = cv.resize(
        cv.cvtColor(rgb, cv.COLOR_RGB2GRAY),
        (416, round(h * scale)),
        interpolation=cv.INTER_AREA,
    ).astype(float)
    width = box["width"] * 416
    cx, cy = box["cx"] * 416, box["cy"] * len(grey)
    hh = width / box["aspect"]
    bottom = cy + hh * 0.5
    thick = max(3, round(hh * 0.055))
    response = grey - np.maximum(
        np.roll(grey, thick, axis=0), np.roll(grey, -thick, axis=0)
    )
    y, x = np.indices(response.shape)
    region = (np.abs(x - cx) > width * 0.54) | (y > bottom + 4)
    region &= (
        (np.abs(y - bottom) < hh * 0.55) & (x > 4) & (x < 411) & (y < len(grey) - thick)
    )
    yy, xx = np.where((response > 24) & region)
    if len(xx) < 25:
        return []
    candidates = []
    for slope in np.arange(-0.25, 0.26, 0.02):
        bins = np.rint((yy - bottom - slope * (xx - cx)) / 4).astype(int)
        for k in np.unique(bins):
            if abs(k * 4) > hh * 0.47:
                continue
            subset = bins == k
            if subset.sum() < 24:
                continue
            n = len(np.unique(xx[subset]))
            if n >= 80:
                candidates.append((n, round(k * 4 / hh, 2), round(float(slope), 2)))
    result = []
    for n, gap, slope in sorted(candidates, reverse=True):
        if all(abs(gap - old[1]) > 0.13 for old in result):
            result.append([n, float(gap), slope])
    return result[:3]


def forecast_shift(view):
    """Extrapolate only supported matches, never flip on one weak observation."""

    def reliable(row):
        return (
            row.get("points", 0) >= 12
            and row.get("spread", 1) < 0.03
            and "shift" in row
        )

    last = [r for _, r in view["recent"][-2:]]
    now = view["end"]
    if len(last) < 2 or not all(map(reliable, last)):
        return now["shift"] if reliable(now) else None
    a, b = (r["shift"] for r in last)
    speed = max(-0.02, min(0.02, b - a))
    if not reliable(now):
        return b + speed if a * b > 0 else None
    x = now["shift"]
    return x + 2 * speed if (x - b) * speed > 0 else x


def margins(image, sample):
    """Signed separations from the projected base at two interior abscissae."""
    if sample is None or "tilt" not in sample[2]:
        return []
    row = sample[2]
    result = []
    for support, gap, slope in ridges(image, row):
        off = (slope - row["tilt"]) * row["aspect"] * 0.32
        result.append([support, round(gap - off, 3), round(gap + off, 3)])
    return result


class ViewTrace:
    """One fixed reference, a bounded ledger, and provisional observations."""

    def __init__(self, anchor=1, continuity=False):
        self.continuity = continuity
        self.previous_edges = []
        self.anchor = anchor
        self.reference = None
        self.origin = {}
        self.recent = []

    def measure(self, b, rgb, masks):
        samples = [crop(im, m) for im, m in zip(rgb, masks, strict=True)]
        rows = []
        suspect = 0
        for i, sample in enumerate(samples):
            row = sample[2].copy() if sample else {}
            # A connected strip of background can pass the component filter.
            # Require simultaneous expansion, elongation and loss of occupancy.
            # A pure zoom or translation alone should never trigger this check.
            if (
                sample
                and self.origin
                and row["width"] > 1.15 * self.origin["width"]
                and row["aspect"] > 1.15 * self.origin["aspect"]
                and row["fill"] < 0.9 * self.origin["fill"]
            ):
                samples[i] = None
                rows.append({})
                suspect += 1
                continue
            if sample and self.reference is not None:
                row.update(displacement(self.reference, sample))
            rows.append(row)
        now = median(rows)
        trend = {}
        for key in ("shift", "balance", "aspect", "cx", "width", "tilt"):
            seq = [(i, r[key]) for i, r in [*self.recent, (b, now)] if key in r]
            if len(seq) >= 3 and key in now:
                slopes = [(y - x) / (j - i) for i, x in seq for j, y in seq if j > i]
                trend[key] = round(float(np.median(slopes)), 4)
        record = {
            "anchor": self.anchor,
            "origin": self.origin,
            "recent": list(self.recent),
            "valid": sum(map(bool, rows)),
            "suspect": suspect,
            "last_valid": bool(samples[-1]),
            "current": now,
            "end": median(rows[-3:]),
            "ridges": ridges(rgb[-1], rows[-1]),
            "slope": trend,
        }
        if self.continuity:
            record["projected_shift"] = forecast_shift(record)
            record["edge_samples"] = [self.previous_edges] + [
                margins(rgb[i], samples[i]) for i in (0, len(samples) // 2, -1)
            ]
        return record, samples

    def commit(self, b, record, samples):
        if self.continuity:
            self.previous_edges = record["edge_samples"][-1]
        if b == self.anchor:
            # Fixed end of a chosen, reviewed block. Never reset the reference on drift.
            self.reference = samples[-1]
            self.origin = record["end"] if self.reference else {}
        self.recent = (self.recent + [[b, record["current"]]])[-4:]
