import importlib.util
import unittest

import numpy as np

from videoedit.contact import LocalTrace, local_flow
from videoedit.experiment import Experiment
from videoedit.generation_protocol import STATE, RenderProfile, check, check_events
from videoedit.pixels import apply, parse
from videoedit.review_page import collect


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Experiment(
            physics=True, start_block=13, pixel_tools=("field",), history_tools=("scene",)
        )
        self.pred = {
            "action": "edit",
            "alarm": "warning",
            "evidence": "left",
            "preserve": "contact",
            "prediction": "pan",
            "program": "field:car:-12,0,6,0",
        }
        self.review = {
            "action": "continue",
            "assessment": "moved",
            "history": "scene",
            "state": dict(
                dict.fromkeys(STATE, "tracked"), contact="unknown", wake="trailing", status="stable"
            ),
        }

    def test_time_gate(self):
        for option in (0, 1.5, -2, False):
            with self.assertRaises(ValueError):
                Experiment(start_block=option)
        for option in (0.0, float("inf"), True, 1.5):
            with self.assertRaises(ValueError):
                Experiment(scene_gain=option)
        self.assertFalse(self.cfg.available("car", 12))
        self.assertFalse(self.cfg.can_revise("car", 12))
        self.assertEqual(self.cfg.history(11, 32, "car"), ["full"])
        self.assertEqual(self.cfg.history(12, 32, "car"), ["full", "scene"])
        self.assertEqual(self.cfg.history(32, 32, "car"), ["full"])
        self.assertFalse(self.cfg.available("none", 13))
        self.assertTrue(self.cfg.can_revise("car", 13))
        with self.assertRaises(ValueError):
            check(self.pred, "predict", 12, 32, "car", 2, RenderProfile(), experiment=self.cfg)
        with self.assertRaises(ValueError):
            check(self.review, "review", 11, 32, "car", 0, RenderProfile(), experiment=self.cfg)

    def test_protocol(self):
        check(self.pred, "predict", 13, 32, "car", 2, RenderProfile(), experiment=self.cfg)
        check(self.review, "review", 12, 32, "car", 0, RenderProfile(), experiment=self.cfg)
        for bad in [dict(self.pred, alarm="bad"), dict(self.pred, program="field:dog:0,0,1,0")]:
            with self.assertRaises(ValueError):
                check(bad, "predict", 13, 32, "car", 2, RenderProfile(), experiment=self.cfg)
        with self.assertRaises(ValueError):
            check(
                dict(self.review, state=dict.fromkeys(STATE, "ok")),
                "review",
                12,
                32,
                "car",
                0,
                RenderProfile(),
                experiment=self.cfg,
            )
        for invalid in ["field:dog:shade,0,1,0", "field:dog:0,v,0,sum(x)", "field:dog:r,0,1,2"]:
            with self.assertRaises(ValueError):
                parse(invalid, 1)

    def test_coupled_field(self):
        data = np.zeros((4, 240, 416, 3), np.uint8)
        data[:, :, :, 0] = np.arange(416, dtype=np.uint8)
        mask = np.zeros(data.shape[:3], np.float32)
        mask[:, 60:160, 110:205] = 1
        mask[1] = 0
        out = apply(self.pred["program"], data, [], subject_masks=mask)
        np.testing.assert_array_equal(data[0], out[0])
        self.assertEqual(out[-1, 110, 156, 0], 168)
        self.assertEqual(out[-1, 165, 156, 0], 168)
        self.assertEqual(out[-1, 110, 50, 0], 44)
        self.assertEqual(out[1, 110, 156, 0], 160)
        with self.assertRaises(ValueError):
            apply(self.pred["program"], data, [], subject_masks=mask * 0)

    def test_layers_leave_pavement_under_subject(self):
        im = np.full((3, 240, 416, 3), 160, np.uint8)
        mask = np.zeros(im.shape[:3], np.float32)
        mask[:, 80:160, 145:255] = 1
        im[:, 80:160, 145:255] = (200, 15, 0)
        im[:, 162:185, 188:192] = 255
        out = apply("layers:car:16,0,0,0", im, [], subject_masks=mask)
        np.testing.assert_array_equal(out[0], im[0])
        self.assertGreater(out[-1, 171, 190, 1], 245)
        self.assertLess(out[-1, 130, 264, 1], 30)
        self.assertGreater(out[-1, 130, 149, 1], 125)
        cfg = Experiment(pixel_tools=("layers",))
        action = dict(self.pred, program="layers:car:16,0,0,0")
        action.pop("alarm")
        check(action, "predict", 9, 20, "car", 2, RenderProfile(), experiment=cfg)
        with self.assertRaises(ValueError):
            check(action, "predict", 9, 20, "car", 2, RenderProfile())
        with self.assertRaises(ValueError):
            check(action, "predict", 9, 20, "dog", 2, RenderProfile(), experiment=cfg)

    def test_local_evidence(self):
        rng = np.random.default_rng(12)
        im = rng.integers(24, 200, size=(240, 416), dtype=np.uint8)
        mask = np.zeros((6, 240, 416), np.float32)
        mask[:, 44:184, 143:255] = 1
        gray = np.stack(
            [
                np.where(m, np.roll(im, i, axis=1), np.roll(im, -3 * i, axis=1))
                for i, m in enumerate(mask)
            ]
        )
        frames = np.repeat(gray[..., None], 3, axis=-1)
        self.assertEqual(local_flow(frames, mask * 0), {})
        t = LocalTrace()
        record = t.observe(frames, mask)
        self.assertAlmostEqual(record["current"]["body"][0], 1, delta=0.25)
        self.assertAlmostEqual(record["current"]["left"][0], -3, delta=0.25)
        self.assertEqual(t.observe(frames, mask * 0)["early"], [])
        t.commit(1, record)
        self.assertEqual(t.observe(frames, mask * 0)["early"], [record["current"]])
        self.assertEqual(record["early"], [])
        self.assertNotIn("upper", record["current"])
        for i, frame in enumerate(frames):
            frame[:44] = np.roll(im[:44], 2*i, axis=1)[..., None]
        bands = LocalTrace(strata=True).observe(frames, mask)["current"]
        self.assertAlmostEqual(bands["upper"][0], 2, delta=.25)
        self.assertAlmostEqual(bands["lower"][0], -3, delta=.25)

    def test_scene_verification(self):
        e = {
            "block": 7,
            "seed": 1,
            "history": "scene",
            "frames": 12,
            "edits": [],
            "aux": [1, 2, 6],
            "scene_gain": 0.72,
            "delta1": 0.2,
            "delta2": 0.1,
            "delta3": 0.05,
        }
        check_events(e, 7, {"seed": 1}, {"action": "keep"}, "scene", 12)
        cfg = {"seed": 1, "experiment": {"scene_anchor": 4}}
        check_events(dict(e, aux=[1, 2, 4]), 7, cfg, {"action":"keep"}, "scene", 12)
        with self.assertRaises(ValueError):
            check_events(e, 7, cfg, {"action":"keep"}, "scene", 12)
        for bad in (
            dict(e, aux=[1, 2, 3]),
            dict(e, delta2=0),
            dict(e, scene_gain=0.32),
            dict(e, delta4=0.2),
        ):
            with self.assertRaises(ValueError):
                check_events(bad, 7, {"seed": 1}, {"action": "keep"}, "scene", 12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch optional")
    def test_scene_same_input_and_full_final(self):
        import torch

        from videoedit.adapters.scene import Scene

        class Alternate:
            def predict(self, x, t, pos):
                self.query = (x, t, pos)
                return torch.ones_like(x)

        model = Alternate()
        tool = Scene(model, 0.8)
        tool.event, tool.pos = {}, 3
        x = torch.zeros(1, 3, 3, 2, 2)
        for step in range(1, 4):
            out = tool.refine(step, x, 8, x)
            self.assertIs(model.query[0], x)
            gain = 0.8 * (1, 0.8, 0.45)[step - 1]
            expected = torch.tensor([0.35, 0.675, 1.0]) * gain
            torch.testing.assert_close(out.mean(dim=(0, 2, 3, 4)), expected)
        self.assertGreater(tool.event["delta1"], tool.event["delta3"])
        self.assertIs(tool.refine(4, x, 0, x), x)
        self.assertNotIn("delta4", tool.event)

    def test_first_alarm_not_replaced_on_retry(self):
        seq = [
            dict(self.pred, phase="predict", block=1, step=2),
            dict(self.review, phase="review", block=1, action="revise"),
            dict(self.pred, phase="predict", block=1, step=2, alarm="failure"),
            dict(self.review, phase="review", block=1, action="finish"),
        ]
        pair = {
            "director_report": {"frames": 9, "history_calls": []},
            "lengths": [9],
            "fps": 16,
            "seed": 1,
            "prompt": "run",
            "settings": {},
        }
        first = collect("shot", seq, pair)["blocks"][0]
        self.assertEqual(first["alarm"], "warning")
        self.assertEqual(first["status"], "stable")
