import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from videoedit.free.experience import provision
from videoedit.free.motion import deform, trajectory
from videoedit.free.session import Session


class MotionTools(unittest.TestCase):
    def test_continuous_time_and_support(self):
        keys = [0, 2.5, 6, 10]
        pose = np.array([[2, 0], [7, 3], [14, 3], [22, -1]])
        t = np.linspace(0, 10, 121)
        path = trajectory(t, keys, pose)
        np.testing.assert_allclose(path[:, 0], 2 + 2 * t)
        np.testing.assert_allclose(path[30:73, 1], 3)
        np.testing.assert_array_equal(
            path,
            np.vstack([trajectory(t[:49], keys, pose), trajectory(t[49:], keys, pose)]),
        )
        np.testing.assert_allclose(trajectory(keys, keys, pose), pose)
        np.testing.assert_equal(trajectory([-1, 12], keys, pose), pose[[0, -1]])
        # Constant acceleration from initial velocity to landing.
        np.testing.assert_allclose(
            trajectory(t, [0, 10], [0, 0], [5, -5]), t * (10 - t) / 2
        )
        self.assertEqual(trajectory(3.2, keys, pose[:, None, :]).shape, (1, 2))

    def test_composites_premultiplied_rgb(self):
        f = np.zeros((64, 96, 3), np.uint8)
        f[..., 1] = 255
        f[12:31, 8:30] = [200, 0, 0]
        m = (f[..., 0] > 0).astype(float)
        bg = np.zeros_like(f)
        src = np.array([[14, 15]])
        got = deform(f, m, bg, src, src + [38.5, 5])
        self.assertEqual(int(got[..., 1].max()), 0)
        self.assertEqual(int(got[17, 46, 0]), 100)
        self.assertEqual(int(got[17, 47, 0]), 200)
        self.assertEqual(int(got[18, 16, 0]), 0)
        self.assertEqual(int(f[18, 16, 0]), 200)

    def test_nonrigid_and_invalid_controls(self):
        f = np.zeros((60, 80, 3), np.uint8)
        f[20, 30] = 200
        src = np.array([[0, 0], [79, 0], [0, 59], [79, 59], [30, 20]])
        dst = src.copy()
        dst[-1] += (8, 3)
        out = deform(f, 1.0, np.zeros_like(f), src, dst)
        self.assertEqual(int(out[23, 38, 0]), 200)
        self.assertRaises(ValueError, deform, f, 1.0, f, src[:2], dst[-2:])
        self.assertRaises(ValueError, deform, f, np.nan, f, src, dst)
        self.assertRaises(ValueError, trajectory, [1], [1, 1], [1, 1])
        self.assertRaises(ValueError, trajectory, [1], [0, 1], [1, 1], [2])

    def test_opt_in_and_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("D", "E"):
                d = Path(tmp) / arm
                d.mkdir()
                self.assertEqual(provision(d, arm), "")
                self.assertEqual(
                    "video.trajectory" in (d / "api.md").read_text(), arm == "E"
                )
            items = json.loads((d / "methods.json").read_text())
            scope = {}
            exec(items["motion"]["example"], scope)  # noqa: S102 - repository template
            video = Session(
                d / "data",
                {"blocks": 32, "limit": 96, "fps": 16, "seed": 1, "prompt": "test"},
                None,
            )
            path = scope["contact_path"](
                video, [0, 1, 2, 3, 4], [0, 2, 4], [2, 4], [-1, 0], [4, 0], [0, -3]
            )
            np.testing.assert_allclose(path, [[2, 4], [1, 4], [0, 4], [1, 1], [2, 4]])
            self.assertIn("trajectory", (d / "data/events.jsonl").read_text())
