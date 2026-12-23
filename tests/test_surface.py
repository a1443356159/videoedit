"""Synthetic checks for material-space execution and diagnostic regions."""

import json
import unittest
from pathlib import Path

import numpy as np

from videoedit.appearance_metrics import regions
from videoedit.contracts import check_plan, expand
from videoedit.material_report import bounds
from videoedit.pixels import apply, parse
from videoedit.surface import bounded_detail, compress, in_gamut
from videoedit.texture_audit import local_coherence


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((3, 64, 64, 3), 110, dtype=np.uint8)
        self.mask = np.zeros((3, 64, 64), dtype=np.float32)
        self.mask[:, 10:54, 10:54] = 1

    def test_region_boundaries(self):
        r = regions(self.mask[0])
        self.assertFalse(np.any(r["inner"] & ~r["lower"]))
        self.assertTrue(np.any(r["lower"]))
        self.assertFalse(np.any(r["core"] & r["lower"]))

    def test_missing_and_orientation(self):
        self.assertEqual(bounds([1, 2, 5], 4, 100), [1.5, 3.5])
        self.assertEqual(bounds([], 3, 100), [0, 100])
        x = np.indices((80, 80), dtype="float32")[1]
        self.assertGreater(np.median(local_coherence(np.sin(x))), 0.99)
        self.assertEqual(np.max(local_coherence(x * 0)), 0)

    def test_experimental_plans(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        task = json.loads((root / "beach.json").read_text(encoding="utf8"))
        branches = {}
        for file in ["ablation", "feedback_runs"]:
            plan = json.loads((root / "material" / (file + ".json")).read_text(encoding="utf8"))
            for branch in check_plan(plan, task)["branches"]:
                edits = expand(branch)["edits"]
                branches[branch["id"]] = [e["block"] for e in edits]
                result = apply(
                    edits[0]["program"],
                    self.rgb,
                    [self.rgb],
                    subject_masks=self.mask,
                    previous_masks=np.ones_like(self.mask),
                )
                self.assertEqual(result.shape, self.rgb.shape)
        self.assertEqual(branches["sparse"], [15, 21, 28, 35])
        self.assertEqual(branches["maintain"], list(range(12, 41)))
        self.assertEqual(branches["balance"], list(range(12, 37)))

    def test_no_op(self):
        for p, m in [("0,0,0,0", self.mask), ("12,10,-5,0", self.mask * 0)]:
            result = apply("surface:dog:" + p, self.rgb, [], subject_masks=m)
            np.testing.assert_array_equal(result, self.rgb)

    def test_committed_feedback(self):
        m = np.ones_like(self.mask)
        # Uniform colour has zero detail. Read back its luminance via the program.
        program = "surface:dog: 0.12*(shade-l), fmed, 0, 0"

        def render(ref):
            return apply(program, self.rgb, [ref], subject_masks=self.mask, previous_masks=m)

        bright = render(self.rgb + 80)
        dark = render(self.rgb - 80)
        self.assertTrue((bright[:, 30, 30, :] > dark[:, 30, 30, :]).all())
        with self.assertRaises(ValueError):
            apply(program, self.rgb, [], subject_masks=self.mask)
        with self.assertRaises(ValueError):
            parse(program, 0)
        with self.assertRaises(ValueError):
            apply(program, self.rgb, [self.rgb], subject_masks=self.mask, previous_masks=m[:1])

    def test_colour(self):
        result = apply("surface:dog:0, 10*t, -5*t,0", self.rgb, [], subject_masks=self.mask)
        np.testing.assert_array_equal(result[0], self.rgb[0])
        np.testing.assert_array_equal(result[:, 0], self.rgb[:, 0])
        self.assertGreater(result[-1, 32, 32, 0], result[-1, 32, 32, 1])
        with self.assertRaises(ValueError):
            parse("surface:../evil:0,0,0,0", 0)
        with self.assertRaises(ValueError):
            parse("surface:dog:__import__('os'),0,0,0", 0)

    def test_gamut_and_gain(self):
        l = np.array([12.0, 50.0, 93.0])
        ab = compress(l, np.array([-80.0, 60.0, -94.0]), np.array([85.0, 123.0, 33.0]))
        self.assertTrue(np.all(in_gamut(*ab.T)))
        self.assertTrue(np.max(np.abs(bounded_detail(np.zeros((48, 48), dtype="float32")))) == 0)
        y = np.arange(100, dtype="float32").reshape(10, 10)
        self.assertLess(float(np.max(np.abs(bounded_detail(y)))), 4)
