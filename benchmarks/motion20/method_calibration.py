"""Clip-local reference statistics for a matched probe. No spatial texture copying."""

import cv2 as cv
import numpy as np

from videoedit.appearance_metrics import chroma_jump, detail, regions, stats
from videoedit.surface import compress


def lab(image):
    return cv.cvtColor(image.astype("float32") / 255, cv.COLOR_RGB2LAB)


def reference(rgb, masks):
    # One summary for the whole block. Estimate body-relative distributions rather
    # than transplanting pixels at corresponding coordinates across different poses.
    records = []
    for im, mask in zip(rgb, masks, strict=True):
        roi = regions(mask, 0.8)
        if not roi or any(roi[k].sum() < 160 for k in ("core", "inner")):
            continue
        color = lab(im)
        lo, mid, _ = detail(color[:, :, 0])
        frame = []
        for k in ("core", "inner"):
            sel = roi[k]
            frame.append(
                np.r_[
                    np.percentile(color[sel], [10, 50, 90], axis=0).flatten(),
                    np.median(abs(lo[sel])),
                    np.median(abs(mid[sel])),
                ]
            )
        records.append(frame)
    if not records or 2 * len(records) < len(rgb):
        return None
    return np.median(np.array(records), axis=0).astype("float32")


def calibrate(images, masks, ref, texture=False, gain=1.0):
    now = reference(images, masks)
    if ref is None or now is None:
        return images.copy()
    if np.array_equal(ref, now) or gain == 0:
        return images.copy()
    output = images.copy()
    for i, (img, mask) in enumerate(zip(images, masks, strict=True)):
        yy, xx = np.where(mask > 0.8)
        if len(xx) < 300:
            continue
        y = (np.arange(mask.shape[0], dtype="float32") - yy.min().item()) / max(
            1, np.ptp(yy).item()
        )
        a = np.clip((y[:, None] - 0.47) / 0.3, 0, 1)
        a = a * a * (3 - 2 * a)
        interior = cv.distanceTransform((mask > 0.55).astype("uint8"), cv.DIST_L2, 3)
        w = np.clip((interior - 1) / 6, 0, 1) * mask * gain
        support = w > 0.0001
        if not support.any():
            continue
        src = lab(img)
        fine, mid, _ = detail(src[:, :, 0])
        delta = np.zeros_like(src)
        for j, blend in enumerate((1 - a, a)):
            for k in range(3):
                x = now[j, k:9:3]
                # Preserve shading and suppress chroma tails only where they exceed
                # reference quantiles. Make the map continuous at both tails.
                q = ref[j, k:9:3] - x
                q = np.clip(q, -14, 14) * (0.35 if k == 0 else 0.9)
                if np.diff(x).min() > 0.15:
                    delta[:, :, k] += blend * np.interp(src[:, :, k], x, q)
            if texture:
                gf, gm = np.clip(
                    ref[j, 9:] / np.maximum(0.15, now[j, 9:]) - 1, -0.45, 0.8
                )
                delta[:, :, 0] += blend * 3 * np.tanh((gf * fine + gm * mid) * 2 / 3)
        adjusted = (src + delta * w[..., None])[support]
        l, u, v = adjusted.T
        rgb = cv.cvtColor(
            compress(np.clip(l, 0, 100), u, v).reshape(-1, 1, 3), cv.COLOR_LAB2RGB
        )
        output[i, support] = np.clip(np.rint(rgb.reshape(-1, 3) * 255), 0, 255).astype(
            "uint8"
        )
    return output


def tail_pressure(images, masks):
    """Soft occupancy near either end of each channel inside a tracked surface."""
    records = []
    for rgb, mask in zip(images, masks, strict=True):
        interior = cv.erode((mask > 0.7).astype("uint8"), np.ones((7, 7), "uint8")) > 0
        if interior.sum() < 300:
            continue
        x = rgb[interior].astype("float32")
        records.append(
            np.mean(np.maximum(1 - np.stack([x, 255 - x]) / 32, 0) ** 2, axis=1)
        )
    if not records or 2 * len(records) < len(images):
        return None
    return np.median(records, axis=0)


def rolloff(images, masks, ref, gain=1.0):
    """Compress only an excess shoulder or toe. Keep the midrange exactly unchanged."""
    now = tail_pressure(images, masks)
    if ref is None or now is None:
        return images.copy()
    # One control vector per block. Monotone curves meet the identity with unit slope.
    amount = np.clip(3 * (now - ref) / (now + 0.06), 0, 1) * min(1.0, max(0.0, gain))
    out = images.copy()
    for i, (rgb, mask) in enumerate(zip(images, masks, strict=True)):
        x = rgb.astype("float32")
        low = np.maximum(1 - x / 64, 0) ** 2
        high = np.maximum(1 - (255 - x) / 64, 0) ** 2
        weight = cv.GaussianBlur(mask.astype("float32"), (0, 0), 1.6) * mask
        delta = 18 * weight[..., None] * (low * amount[0] - high * amount[1])
        out[i] = np.rint(x + delta).clip(0, 255).astype("uint8")
    return out


def diagnostics(frames, masks, paired=None):
    rows = []
    previous = None
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    for i, (img, p) in enumerate(zip(frames, masks, strict=True)):
        rois = regions(p)
        if not rois or min(rois[k].sum() for k in ("inner", "core")) < 120:
            previous = None
            continue
        color = lab(img)
        bands = detail(img.astype("float32") @ np.float32([0.2126, 0.7152, 0.0722]))
        body = stats(img, color, bands, rois["core"])
        low = stats(img, color, bands, rois["inner"])
        m = rois["inner"]
        row = {
            "core_fine": body["fine50"],
            "core_mid": body["medium50"],
            "inner_C90": low["C90"],
            "inner_clip": low["clip"],
            "inner_a": low["a50"],
            "inner_b": low["b50"],
        }
        g = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
        current = (
            cv.resize(g, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA),
            color[::2, ::2, 1:].copy(),
            m[::2, ::2],
        )
        if previous is not None:
            jump, coverage = chroma_jump(previous, current, flow)
            if np.isfinite(jump):
                row.update(jump=jump, coverage=coverage)
        previous = current
        if paired:
            base, bm = paired
            a, b = p > 0.5, bm[i] > 0.5
            if b.any():
                row["silhouette_iou"] = (a & b).sum() / (a | b).sum()
                background = (
                    cv.dilate((a | b).astype("uint8"), np.ones((27, 27), "uint8")) == 0
                )
                if background.any():
                    row["background_mae"] = np.abs(img.astype("float32") - base[i])[
                        background
                    ].mean()
        rows.append(row)
    return {
        key: float(np.median([r[key] for r in rows if key in r]))
        for key in sorted({k for r in rows for k in r})
    } | {"valid": len(rows)}
