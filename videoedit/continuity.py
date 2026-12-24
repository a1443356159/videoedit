"""Stage-matched, class-independent visual evidence. No thresholds decide release."""

import cv2 as cv
import numpy as np


def survey(rgb):
    """Summarize illumination, detail and coherent displacements without a detector."""
    frames = [cv.resize(im, (416, 240), interpolation=cv.INTER_AREA) for im in rgb]
    grey = [cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in frames]
    appearance = []
    tracks = [[], [], []]
    for k, im in enumerate(grey):
        blur = cv.GaussianBlur(im, (5, 5), 1.1)
        appearance.append(
            [
                np.median(im),
                np.mean(np.ptp(frames[k], axis=2)),
                np.mean(cv.absdiff(im, blur)),
            ]
        )
        if k == 0:
            continue
        prev = grey[k - 1]
        a = cv.goodFeaturesToTrack(prev, 180, 0.015, 7)
        if a is None:
            continue
        z, ok, _ = cv.calcOpticalFlowPyrLK(prev, im, a, None)
        back, valid, _ = cv.calcOpticalFlowPyrLK(im, prev, z, None)
        take = (ok & valid).ravel().astype(bool) & (
            np.linalg.norm(a - back, axis=2).ravel() < 1
        )
        for p, d in zip(a[take, 0], (z - a)[take, 0], strict=True):
            tracks[min(2, int(p[0] * 3 / 416))].append(d)
    row = []
    for group in tracks:
        if len(group) < 6:
            row.append(None)
            continue
        med = np.median(group, axis=0)
        spread = np.median(np.linalg.norm(np.asarray(group) - med, axis=1))
        row.append(
            [
                *np.round(med.astype(float), 2).tolist(),
                round(float(spread), 2),
                len(group),
            ]
        )
    return {"appearance": np.median(appearance, axis=0).round(2).tolist(), "flow": row}
