import unittest
from collections import Counter

from benchmarks.motion20 import run, score
from videoedit.generation_protocol import read


class MotionTest(unittest.TestCase):
    def test_predeclared_tasks(self):
        spec = read(score.HERE / "cases.json")
        cases = spec["cases"]
        self.assertEqual(len({c["id"] for c in cases}), 20)
        self.assertEqual(len({(c["prompt"], c["seed"]) for c in cases}), 20)
        self.assertEqual(set(Counter(c["scene"] for c in cases).values()), {4})
        for c in cases:
            task = run.make_task(spec, c, score.HERE.parents[1] / spec["config"])
            self.assertEqual((task["prompt"], task["goal"]), (c["prompt"], c["prompt"]))
            self.assertEqual((task["blocks"], task["fps"]), (32, 16))

    def test_missing_frames_count_against_framing(self):
        safe, near = {"edge": 0.02}, {"edge": 0.019}
        frames = [safe, near, None, near, safe, near, near, near, None, None, None]
        result = score.framing(frames)
        self.assertEqual(result["clear"], 2)
        self.assertEqual(result["first_near"], 6)
        self.assertEqual(result["first_missing"], 9)
        self.assertEqual(result["usable_s"], 1 / 16)
        clean = score.framing([safe] * 381)
        self.assertEqual(clean["usable_s"], 381 / 16)
        self.assertIsNone(clean["first_unsafe"])

    def test_opposite_sides_and_weak_flow(self):
        motion = {"relative_xy": [-0.51, 0.0]}
        self.assertEqual(score.signed(motion, "left"), 1)
        self.assertEqual(score.signed(motion, "right"), -1)
        self.assertIsNone(score.signed(motion, "away"))
        self.assertIsNone(score.signed({}, "left"))
        self.assertEqual(score.signed({"relative_xy": [0.5, 1]}, "left"), 0)

    def test_orientation_does_not_imply_motion(self):
        def make(dx):
            return {"motion": {"relative_xy": [dx, 0], "seam_mae": 3, "within_mae": 3}}

        labels = {("test", arm, n): "left" for arm in score.ARMS for n in score.SAMPLING}
        group = score.compare_blocks(
            {"id": "test", "direction": "left"}, [make(-1)] * 32, [make(1)] * 32, labels
        )
        self.assertEqual(group["agent_facing"], 8)
        self.assertEqual(group["agent_joint"], 0)
        self.assertEqual(group["original_joint"], 8)
        self.assertEqual(group["agent_reversed"], 32)

    def test_color_uses_paired_regions_only(self):
        a = {"core": [55, 3, 1, 1, 1, 0, 0]}
        b = {"core": [55, 0, 5, 2, 2, 0, 0]}
        pairs = [(a, a)] * 57 + [(a, b)] * 60
        result = score.appearance(pairs, "core")
        self.assertEqual(result["agent_core_drift"], 5.0)
        self.assertEqual(result["agent_core_fine_ratio"], 2.0)
        self.assertEqual(result["original_core_drift"], 0.0)
        self.assertEqual(score.appearance(pairs, "lower"), {})
        self.assertEqual(score.appearance(pairs[:-41] + [(a, None)] * 41, "core"), {})
