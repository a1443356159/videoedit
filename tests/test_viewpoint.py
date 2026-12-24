import json
import unittest
from argparse import Namespace

import numpy as np

from benchmarks.motion20.view_probe import Feedback, forecast_shift
from videoedit.experiment import Experiment
from videoedit.forecast import ForecastAudit
from videoedit.generate import TextToVideo
from videoedit.pixels import parse
from videoedit.viewpoint import ViewTrace, crop, displacement, ridges


def samples(left=24, offset=0):
    image = np.zeros((160, 360, 3), np.uint8)
    alpha = np.zeros(image.shape[:2], np.float32)
    rng = np.random.default_rng(51)
    alpha[24:136, left : left + 240] = 1
    first = left + offset + 28
    image[36:124, first : first + 180] = rng.integers(
        0, 256, (88, 180, 3), dtype=np.uint8
    )
    return np.stack([image] * 3), np.stack([alpha] * 3)


class ViewTests(unittest.TestCase):
    def test_forecast_does_not_invert_on_a_weak_match(self):
        def point(s, n=45):
            return {"shift": s, "points": n, "spread": 0.01}

        view = {"recent": [[1, point(0.02)], [2, point(0.03)]], "end": point(-0.08, 10)}
        self.assertAlmostEqual(forecast_shift(view), 0.04)
        view["end"] = point(-0.08)
        self.assertAlmostEqual(forecast_shift(view), -0.08)
        view["end"] = point(0.04)
        self.assertAlmostEqual(forecast_shift(view), 0.06)
        view["recent"][-1][1] = {}
        self.assertAlmostEqual(forecast_shift(view), 0.04)

    def test_feedback_uses_runtime_subject_and_sign(self):
        config = Namespace(
            cut=4,
            no_pixels=False,
            strength=1,
            tangent=True,
            direction=-1,
            pace=3,
            perspective=True,
            corridor=0.2,
            span=0.3,
            predict=False,
            category="horse",
        )
        ref = {"cx": 0.45, "cy": 0.5, "width": 0.52, "aspect": 2.2, "tilt": 0.04}
        view = {
            "origin": ref,
            "valid": 12,
            "end": dict(ref, cx=0.54, tilt=0.01),
            "slope": {},
            "ridges": [[200, 0.07, 0.02]],
        }
        data = {"view_trace": view, "motion": {"relative_xy": [-1, 0]}}
        probe = Feedback(config)
        self.assertAlmostEqual(probe.clearance(view), 0.07 - 0.3 * 2.2 * 0.01)
        left = probe.decide(None, 5, 2, diagnostics=data)
        self.assertEqual(parse(left, 2)[1], "horse")
        config.direction = 1
        right = probe.decide(None, 5, 2, diagnostics=data)
        self.assertNotEqual(left, right)
        view["valid"] = 2
        self.assertIsNone(probe.decide(None, 5, 2, diagnostics=data))
        view["origin"] = {}
        with self.assertRaises(ValueError):
            probe.decide(None, 5, 2, diagnostics=data)

    def test_box_motion_is_removed(self):
        ref = crop(*(v[0] for v in samples()))
        for offset in (0, -4, 6):
            other = crop(*(v[0] for v in samples(63, offset)))
            d = displacement(ref, other)
            self.assertAlmostEqual(d["shift"], offset / 240, delta=0.005)

    def test_unknown_is_not_stability(self):
        self.assertIsNone(crop(*(v[0] for v in samples(0))))
        x, m = samples()
        m[:, :, 140:170] = 0
        self.assertIsNone(crop(x[0], m[0]))
        record, _ = ViewTrace().measure(1, x, m * 0)
        self.assertEqual(record["valid"], 0)
        self.assertFalse(record["end"])

    def test_connected_background_is_not_a_new_view(self):
        x, m = samples()
        trace = ViewTrace()
        trace.commit(1, *trace.measure(1, x, m))
        m[:, 90:108, 255:345] = 1
        record, _ = trace.measure(2, x, m)
        self.assertEqual(record["suspect"], 3)
        self.assertFalse(record["end"])
        m[:, 18:150, 24:345] = 1
        record, _ = trace.measure(2, x, m)
        self.assertEqual(record["valid"], 3)

    def test_reference_and_revision(self):
        trace = ViewTrace(2)
        trace.commit(1, *trace.measure(1, *samples()))
        trace.measure(2, *samples(offset=9))
        self.assertIsNone(trace.reference)
        for i in range(2, 10):
            trace.commit(i, *trace.measure(i, *samples(offset=i)))
        report, _ = trace.measure(10, *samples(offset=10))
        self.assertEqual([k for k, _ in report["recent"]], [6, 7, 8, 9])
        self.assertAlmostEqual(report["current"]["shift"], 8 / 240, delta=0.005)
        self.assertAlmostEqual(report["slope"]["shift"], 1 / 240, delta=0.001)

    def test_audit_rejects_stale_branch(self):
        task = {
            "director": {},
            "blocks": 5,
            "director_category": "horse",
            "experiment": {"view_anchor": 1},
        }
        trace = ViewTrace(1)
        audit = ForecastAudit(task)
        for i, decision in [
            (1, "continue"),
            (2, "revise"),
            (2, "continue"),
            (3, "continue"),
        ]:
            data, crops = trace.measure(i, *samples())
            data = json.loads(json.dumps(data))
            audit.observe(
                {"phase": "review", "block": i, "events": {"view_trace": data}},
                {"action": decision},
            )
            if decision == "continue":
                trace.commit(i, data, crops)
        with self.assertRaises(ValueError):
            audit.observe({"phase": "predict", "block": 4, "view_trace": data}, {})

    def test_ridge_sign_and_scale(self):
        image = np.zeros((240, 416, 3), np.uint8)
        box = {"cx": 0.5, "cy": 0.5, "aspect": 2, "width": 0.5}
        for gap in (-20, 20):
            frame = image.copy()
            frame[171 + gap : 174 + gap] = 240
            votes, offset, slope = ridges(frame, box)[0]
            self.assertLess(abs(slope), 0.04)
            self.assertGreater(votes, 90)
            self.assertAlmostEqual(offset, gap / 104, delta=0.04)
        self.assertFalse(ridges(image, box))

    def test_option_validation(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            TextToVideo(blocks=4, config={"view_anchor": 4})
        for bad in (True, -1, 0.5):
            with self.assertRaises(ValueError):
                Experiment(view_anchor=bad)
        self.assertIn("view_trace", Experiment(view_anchor=2).instruction())

    def test_bad_reference_is_not_replaced_silently(self):
        trace = ViewTrace()
        rgb, m = samples()
        m[-1] = 0
        trace.commit(1, *trace.measure(1, rgb, m))
        record, _ = trace.measure(2, *samples())
        self.assertFalse(record["origin"])
        self.assertNotIn("shift", record["current"])

    def test_origin_matches_accepted_result(self):
        task = {
            "director": {},
            "blocks": 2,
            "director_category": "dog",
            "experiment": {"view_anchor": 1},
        }
        audit = ForecastAudit(task)
        trace = ViewTrace()
        data, crops = trace.measure(1, *samples())
        trace.commit(1, data, crops)
        audit.observe(
            {"phase": "review", "block": 1, "events": {"view_trace": data}},
            {"action": "continue"},
        )
        second, _ = trace.measure(2, *samples())
        second["origin"] = {}
        with self.assertRaises(ValueError):
            audit.observe({"phase": "predict", "block": 2, "view_trace": second}, {})
