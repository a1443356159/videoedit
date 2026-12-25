"""Optional RGB tools. The director supplies visibility, geometry and control strength."""

import cv2
import numpy as np

from .methods import weights


def _rgb(value, dims=(3,)):
    a = np.asarray(value)
    if a.ndim not in dims or a.shape[-1] != 3 or a.dtype != np.uint8 or not a.size:
        raise ValueError("Expected nonempty uint8 RGB")
    return a


def project_background(frame, source_xy, visible=1.0):
    """Sample a past view at target-to-source pixel coordinates.

    Return aligned RGB and confidence. Unknown regions have zero confidence.
    Mask the past subject before interpolation to avoid dragging its edge along.
    """
    rgb = _rgb(frame)
    h, w = rgb.shape[:2]
    xy = np.asarray(source_xy, dtype=np.float32)
    if xy.ndim != 3 or xy.shape[2] != 2 or not xy.size or not np.isfinite(xy).all():
        raise ValueError("Expected a finite H x W x 2 inverse map")
    a = weights(visible, (h, w))[..., None]
    inside = (
        (xy[..., 0] >= 0)
        & (xy[..., 0] <= w - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= h - 1)
    )
    # Never mirror or tile the old frame into newly visible space.
    premul = cv2.remap(
        np.concatenate((rgb * a, a), axis=-1),
        np.where(inside[..., None], xy, -1.0),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    confidence = premul[..., 3].clip(0, 1)
    color = premul[..., :3] / np.maximum(confidence[..., None], 1e-8)
    return np.rint(color).clip(0, 255).astype(np.uint8), confidence


def guide_structure(prediction, reference, confidence, *, sigma):
    """Add only a masked, low-pass RGB residual to one clean prediction."""
    rgb, ref = _rgb(prediction), _rgb(reference)
    if rgb.shape != ref.shape or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Use matching RGB frames and a positive blur scale in pixels")
    a = weights(confidence, rgb.shape[:2])

    def blur(x):
        return cv2.GaussianBlur(x, (0, 0), float(sigma), borderType=cv2.BORDER_CONSTANT)

    # Normalize using valid support only. Unseen pixels cannot tint their neighbors.
    residual = (ref.astype(np.float32) - rgb) * a[..., None]
    delta = blur(residual) / np.maximum(blur(a)[..., None], 1e-8)
    return np.rint(rgb + a[..., None] * delta).clip(0, 255).astype(np.uint8)


def guide_from_history(video, branch, block, prediction, anchors, *, control, sigma):
    """Reproject selected earlier frames of the active branch into one prediction.

    Each anchor is (past_block, frame_index, source_xy, visible). Visibility is
    measured in the source view. Control is measured in the new view. At equal
    confidence the first anchor wins. Return guided RGB and known coverage.
    """
    rgb = _rgb(prediction)
    reference = np.zeros_like(rgb)
    known = np.zeros(rgb.shape[:2], dtype=np.float32)
    for past, index, xy, visible in anchors:
        if not 1 <= past < block:
            raise ValueError("An anchor must precede the current block")
        frame = video.rgb(branch, past)[index]
        aligned, confidence = project_background(frame, xy, visible)
        if confidence.shape != known.shape:
            raise ValueError("The map must cover the target frame")
        better = confidence > known
        reference[better] = aligned[better]
        known[better] = confidence[better]
    influence = known * weights(control, known.shape)
    return guide_structure(rgb, reference, influence, sigma=sigma), known


def background_view(rgb, foreground):
    """Hide the subject in a diagnostic copy of an HWC frame or THWC clip."""
    image = _rgb(rgb, (3, 4))
    out = image.copy()
    out[weights(foreground, image.shape[:-1]) > 0] = 127
    return out
