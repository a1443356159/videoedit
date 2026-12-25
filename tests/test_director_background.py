"""Pixel and branch contracts on synthetic arrays, independent of model quality."""

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from videoedit.director import Session
from videoedit.director.background import (
    background_view,
    guide_from_history,
    guide_structure,
    project_background,
)


def coordinates(h, w):
    y, x = np.indices((h, w), dtype=np.float32)
    return np.stack([x, y], axis=-1)


class BackgroundTests(unittest.TestCase):
    def test_low_frequency_control_leaves_fine_pattern(self):
        y, x = np.indices((48, 48))
        detail = 24 * ((x + y) % 2) - 12
        pred = np.repeat((110 + detail)[..., None], 3, axis=2).astype(np.uint8)
        ref = np.full_like(pred, 150)
        result = guide_structure(pred, ref, 1, sigma=2)
        np.testing.assert_array_equal(result[8:-8, 8:-8], pred[8:-8, 8:-8] + 40)
        np.testing.assert_array_equal(guide_structure(pred, ref, 0, sigma=2), pred)

    def test_hidden_pixels_never_bleed_into_the_reference(self):
        src = np.full((5, 8, 3), 90, np.uint8)
        src[:, 3] = [255, 0, 0]
        valid = np.ones((5, 8))
        valid[:, 3] = 0
        xy = coordinates(5, 8)
        xy[..., 0] += 0.5
        ref, confidence = project_background(src, xy, valid)
        np.testing.assert_array_equal(confidence[:, 2:4], 0.5)
        np.testing.assert_array_equal(confidence[:, -1], 0)
        np.testing.assert_array_equal(ref[:, :-1], 90)

    def test_pan_then_return_without_tiling_or_future_data(self):
        # In world coordinates the three windows are [0,8), [4,12), [2,10).
        frames = {1: np.full((1, 4, 8, 3), 80, np.uint8)}
        video = SimpleNamespace(rgb=lambda name, b: frames[b])
        xy = coordinates(4, 8)
        initial = np.full((4, 8, 3), 145, np.uint8)
        first, known = guide_from_history(
            video, "a", 2, initial, [(1, 0, xy + [4, 0], 1)], control=1, sigma=1
        )
        np.testing.assert_array_equal(known[:, :4], 1)
        np.testing.assert_array_equal(known[:, 4:], 0)
        np.testing.assert_array_equal(first[:, :4], 80)
        np.testing.assert_array_equal(first[:, 4:], initial[:, 4:])
        # The new right edge is now visible in a completed block.
        frames[2] = first[None]
        anchors = [(1, 0, xy + [2, 0], 1), (2, 0, xy - [2, 0], 1)]
        target = np.full_like(initial, 50)
        control = np.ones(xy.shape[:2])
        control[:, 3:5] = 0
        result, known = guide_from_history(
            video, "a", 3, target, anchors, control=control, sigma=0.5
        )
        np.testing.assert_array_equal(known, 1)
        np.testing.assert_array_equal(result[:, 3:5], 50)
        self.assertGreater(result[0, -1, 0], result[0, 0, 0])
        with self.assertRaisesRegex(ValueError, "precede"):
            guide_from_history(video, "a", 2, target, anchors, control=1, sigma=1)

    def test_memory_follows_branch_ownership_after_rewind(self):
        def block(path, b, hook, steps):
            np.save(path / "rgb.npy", np.full((1, 4, 4, 3), hook(b), np.uint8))

        backend = SimpleNamespace(
            steps=(1,), restore=lambda paths, seed: None, block=block
        )
        task = {"prompt": "pan", "seed": 7, "blocks": 3, "fps": 16}
        with tempfile.TemporaryDirectory() as root:
            video = Session(root, task, backend)
            video.render("draft", 2, hook=lambda b: 40)
            video.render("retry", 2, source="draft", start=2, hook=lambda b: 180)
            for branch, value in [("draft", 40), ("retry", 180)]:
                guided, _ = guide_from_history(
                    video,
                    branch,
                    3,
                    np.zeros((4, 4, 3), np.uint8),
                    [(2, 0, coordinates(4, 4), 1)],
                    control=1,
                    sigma=1,
                )
                np.testing.assert_array_equal(guided, value)

    def test_diagnostic_keeps_frames_and_timing_separate_from_output(self):
        clip = np.full((3, 5, 7, 3), 16, np.uint8)
        mask = np.zeros(clip.shape[:3])
        mask[1, :, 4:] = 1
        view = background_view(clip, mask)
        np.testing.assert_array_equal(view[mask > 0], 127)
        np.testing.assert_array_equal(view[mask == 0], clip[mask == 0])
        np.testing.assert_array_equal(clip, 16)
        self.assertFalse(np.shares_memory(view, clip))

    def test_invalid_geometry_or_control(self):
        image = np.full((3, 5, 3), 100, np.uint8)
        with self.assertRaises(ValueError):
            project_background(image, np.full((3, 5, 2), np.nan))
        with self.assertRaises(ValueError):
            guide_structure(image, image, 1, sigma=0)
        with self.assertRaises(ValueError):
            guide_structure(image, image, 1.1, sigma=1)
