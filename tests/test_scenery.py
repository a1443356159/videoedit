import unittest

import numpy as np

from videoedit.experiment import Experiment
from videoedit.forecast import check_programs
from videoedit.generation_protocol import RenderProfile, check
from videoedit.pixels import apply, parse
from videoedit.scenery import area_bounds

PROGRAM = "scenery:car:60*ramp((x-0.2)/0.5),-12*y,1-ramp((v+0.2)/2),18"


class SceneryTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(75)
        self.rgb = rng.integers(85, 240, (4, 120, 208, 3), dtype=np.uint8)
        self.mask = np.zeros(self.rgb.shape[:3], np.float32)
        self.mask[:, 45:80, 60:130] = 1
        self.rgb[:, 80:86, 67:132] = 18

    def run_warp(self, program=PROGRAM):
        stats = {}
        result = apply(program, self.rgb, [], subject_masks=self.mask, warp_stats=stats)
        return result, stats

    def test_fixed_anchors_and_range(self):
        out, trace = self.run_warp()
        np.testing.assert_array_equal(out[0], self.rgb[0])
        np.testing.assert_array_equal(out[:, [0, -1]], self.rgb[:, [0, -1]])
        np.testing.assert_array_equal(out[:, :, [0, -1]], self.rgb[:, :, [0, -1]])
        np.testing.assert_array_equal(out[self.mask > 0], self.rgb[self.mask > 0])
        np.testing.assert_array_equal(out[:, 80:86, 67:132], self.rgb[:, 80:86, 67:132])
        self.assertGreater(trace["peak_px416"], 4)
        self.assertGreater(trace["fraction_ge_2px416"], 0.1)
        self.assertGreaterEqual(trace["min_det"], 0.08)
        self.assertLessEqual(trace["max_det"], 10)

    def test_camera_and_scenery_separable(self):
        original, stats = self.run_warp()
        combined, extra = self.run_warp(PROGRAM + ",-18")
        self.assertEqual(extra.pop("pan_px416"), -18)
        self.assertEqual(extra, stats)
        self.assertFalse(np.array_equal(original, combined))
        np.testing.assert_array_equal(combined[0], self.rgb[0])
        # Uniform pan through the center of the protected region.
        np.testing.assert_array_equal(combined[-1, 60, 85], self.rgb[-1, 60, 94])
        pan, meta = self.run_warp("scenery:car:0,0,1,20,-18")
        self.assertEqual(meta["peak_px416"], 0)
        np.testing.assert_array_equal(pan[-1, 60, 85], combined[-1, 60, 85])

    def test_joint_motion(self):
        both, stats = self.run_warp("scenery:car:0,8,1,36,-4,1,10,-4")
        self.assertEqual(stats["gain"], 1)
        np.testing.assert_array_equal(both[0], self.rgb[0])
        # At half scale the body moves +3,-2 while the road moves -2,+4.
        np.testing.assert_array_equal(both[-1, 58, 93], self.rgb[-1, 60, 90])
        np.testing.assert_array_equal(both[-1, 34, 151], self.rgb[-1, 30, 153])
        for offsets in ("1", "0,17", "x,2", "True,3"):
            with self.assertRaises(ValueError):
                parse(PROGRAM + ",0,1," + offsets, 0)

    def test_missing_frame(self):
        self.mask[2] = 0
        with self.assertRaisesRegex(ValueError, "reliable"):
            self.run_warp()

    def test_boundary_tangent_only(self):
        out, _ = self.run_warp("scenery:car:12,8,1,20,0,1")
        np.testing.assert_array_equal(out[-1, 60, -1], self.rgb[-1, 56, -1])
        np.testing.assert_array_equal(out[-1, 0, 100], self.rgb[-1, 0, 94])
        np.testing.assert_array_equal(out[-1, 0, -1], self.rgb[-1, 0, -1])

    def test_fold_at_one_corner(self):
        mapping = np.array([[[0, 0], [1, 0]], [[0, 1], [0.4, 0.4]]])
        lo, hi = area_bounds(mapping)
        self.assertLess(lo, 0)
        self.assertEqual(hi, 1)

    def test_program_contract(self):
        config = Experiment(pixel_tools=("scenery",))
        self.assertNotIn("scenery", Experiment().available("car", 5))
        self.assertEqual(config.available("none", 5), [])
        reply = {
            "action": "edit",
            "evidence": "bend",
            "preserve": "car",
            "prediction": "gentle",
            "program": PROGRAM,
        }

        def verify(category, experiment, missing=None):
            check(
                reply,
                "predict",
                5,
                12,
                category,
                2,
                RenderProfile(),
                experiment=experiment,
                missing_masks=missing,
            )

        verify("car", config)
        for args in [("dog", config), ("car", Experiment()), ("car", config, [3])]:
            with self.assertRaises(ValueError):
                verify(*args)
        check_programs([{"scene": False, "block": 5, "program": PROGRAM}], "car", 5, 6)
        for suffix in ("9", "65", "t", "12,-25", "12,x", "12,1,2", "12,True"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                parse("scenery:car:5,6,1," + suffix, 0)
