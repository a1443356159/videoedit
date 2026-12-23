"""Online measurements in image coordinates. No extrapolated world-space labels."""

import cv2 as cv
import numpy as np


def tracks(before, after, mask):
    pts = cv.goodFeaturesToTrack(before, 140, 0.016, 5, mask=mask.astype(np.uint8))
    if pts is None or len(pts) < 6:
        return None
    nxt, ok, _ = cv.calcOpticalFlowPyrLK(before, after, pts, None)
    back, valid, _ = cv.calcOpticalFlowPyrLK(after, before, nxt, None)
    keep = (ok[:, 0] > 0) & (valid[:, 0] > 0) & (np.linalg.norm(pts - back, axis=-1)[:, 0] < 1.25)
    if keep.sum() < 6:
        return None
    return (nxt - pts)[keep, 0]


def motion(rgb, masks):
    """Median feature displacement inside and beside the subject for each usable pair."""
    w = 416
    h = round(w * rgb.shape[1] / rgb.shape[2])
    size = (w, h)
    gray = [
        cv.cvtColor(cv.resize(x, size, interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY) for x in rgb
    ]
    fg = [cv.resize(m.astype(np.float32), size) > 0.55 for m in masks]
    pairs = []
    boxes = []
    for i, m in enumerate(fg):
        yy, xx = np.nonzero(m)
        if len(xx) < 100:
            continue
        l, t, r, b = xx.min(), yy.min(), xx.max(), yy.max()
        boxes.append([l / w, t / h, (w - 1 - r) / w, (h - 1 - b) / h])
        if i + 1 == len(gray):
            continue
        inside = cv.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))
        outside = ~cv.dilate(m.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
        outside[: max(0, t - 10)] = False
        outside[b + 22 :] = False
        subject = tracks(gray[i], gray[i + 1], inside)
        bg = tracks(gray[i], gray[i + 1], outside)
        if subject is None or bg is None:
            continue
        pairs.append([np.median(subject, axis=0), np.median(bg, axis=0)])
    report = {"mask_frames": len(boxes), "tracked_pairs": len(pairs)}
    if boxes:
        report["clearance_ltrb_first_last"] = np.array([boxes[0], boxes[-1]]).round(3).tolist()
    if len(pairs) >= max(2, (len(gray) - 1) // 2):
        pair = np.asarray(pairs, dtype=float)
        rel = pair[:, 0] - pair[:, 1]
        med = np.median(rel, axis=0)
        report.update(
            subject_xy=np.median(pair[:, 0], axis=0).round(2).tolist(),
            background_xy=np.median(pair[:, 1], axis=0).round(2).tolist(),
            relative_xy=med.round(2).tolist(),
            relative_mad=np.median(abs(rel - med), axis=0).round(2).tolist(),
        )
    return report
