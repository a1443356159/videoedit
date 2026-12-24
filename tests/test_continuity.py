import tempfile
import unittest

import numpy as np

from videoedit.continuity import survey
from videoedit.experiment import Experiment
from videoedit.forecast import (
    CHECKS,
    ForecastAudit,
    check_outlook,
    ledger_entry,
    packet,
)
from videoedit.generation_protocol import read
from videoedit.guard import generate
from videoedit.pixels import apply, parse
from videoedit.trajectory import audit
from videoedit.viewpoint import ViewTrace, forecast_shift

if __package__:
    from .test_forecast import forecast
    from .test_generation import fake_renderer, predict, reply
else:
    from test_forecast import forecast
    from test_generation import fake_renderer, predict, reply


def outlook(b, n=0):
    return dict(
        forecast(b),
        risk=dict.fromkeys(CHECKS, 15),
        target="identity",
        relation="camera orbits as bird passes behind branch",
        basis="inferred",
        preview=n,
    )


class Tests(unittest.TestCase):
    def test_config_and_fallback(self):
        for v in [True, 1, -1, 5, 3.5]:
            with self.assertRaises(ValueError):
                Experiment(continuity=True, lookahead=v)
        with self.assertRaises(ValueError):
            Experiment(lookahead=2)
        e = Experiment(
            continuity=True,
            pixel_tools=(
                "geometry",
                "scenery",
                "field",
                "layers",
                "surface",
                "tone",
                "cabin",
                "retime",
            ),
        )
        self.assertEqual(e.available("none", 3), ["geometry", "tone"])
        self.assertEqual(e.available("car", 4, [2]), ["geometry", "tone"])
        self.assertIn("layers", e.available("car", 4, []))
        self.assertEqual(e.history(6, 10, "none"), ["full"])

    def test_reverse_only_before_first_seam(self):
        x = np.arange(36, dtype=np.uint8).reshape(3, 2, 2, 3)
        np.testing.assert_equal(apply("retime:reverse", x, []), x[::-1])
        for cmd, h in [("retime:reverse", 1), ("retime:other", 0)]:
            with self.assertRaises(ValueError):
                parse(cmd, h)

    def test_temporal_evidence(self):
        blank = np.zeros((3, 120, 208, 3), np.uint8)
        self.assertEqual(survey(blank)["flow"], [None] * 3)
        img = np.random.default_rng(12).integers(0, 255, (120, 208, 3), dtype=np.uint8)
        out = survey([np.roll(img, i, axis=1) for i in range(5)])
        self.assertAlmostEqual(out["flow"][1][0], 2, delta=0.15)
        tr = ViewTrace(1, continuity=True)
        row, samples = tr.measure(1, blank, np.zeros(blank.shape[:3]))
        self.assertIsNone(forecast_shift(row))
        self.assertEqual(row["edge_samples"], [[]] * 4)
        self.assertEqual(tr.recent, [])
        tr.commit(1, row, samples)
        self.assertEqual(tr.origin, {})

    def test_linked_and_provisional(self):
        s = packet([], 1, 4, 6, False, experiment={"continuity": True, "lookahead": 3})

        def accept(**changes):
            check_outlook(
                {"action": "continue", "forecast": dict(outlook(1), **changes)}, s, 1
            )

        accept(preview=2)
        for d in (
            {"preview": 4},
            {"preview": 1},
            {"preview": True},
            {"event": "fog"},
            {"relation": ""},
            {"risk": {"motion": 80}},
            {"basis": "guess"},
        ):
            with self.assertRaises(ValueError):
                accept(**d)
        scores = dict.fromkeys(CHECKS, "pass")
        scores["material"] = "unknown"
        events = {
            "history": "full",
            "edits": [],
            "survey": {"final": {"appearance": [81, 24, 1]}},
        }
        ledger = [ledger_entry(1, 4, 6, outlook(1, 3), False, events, scores)]
        current = packet(
            ledger, 2, 4, 6, False, experiment={"continuity": True, "lookahead": 3}
        )
        self.assertEqual(current["seen_through"], 4)
        self.assertNotIn("material", current["references"])
        self.assertEqual(current["references"]["identity"], [1, 1])
        self.assertEqual(current["appearance"], {})

    def test_forecast_exposure(self):
        cfg = {"continuity": True, "lookahead": 3}
        a = ForecastAudit(
            {
                "experiment": cfg,
                "seed": 2,
                "blocks": 6,
                "director": {"forecast": 4, "tracking": 1, "guarded": True},
            }
        )
        a.ledger.append(ledger_entry(1, 4, 6, outlook(1, 3), False))
        info = {
            "phase": "predict",
            "block": 2,
            "images": ["future.jpg"],
            "guard": {"outlook": packet(a.ledger, 2, 4, 6, False, experiment=cfg)},
        }
        with self.assertRaises(ValueError):
            a.observe(info, {})
        info["preview"] = {
            "source": 1,
            "through": 4,
            "seed": 2,
            "history": "full",
            "rgb_sha256": ["a" * 64] * 3,
        }
        a.observe(info, {})
        info["preview"]["seed"] = 3
        with self.assertRaises(ValueError):
            a.observe(info, {})

    def test_rewind_with_continuity(self):
        def agent(p):
            i = read(p / "input.json")
            b = i["block"]
            s = i["guard"]["outlook"]
            r = reply(i)
            if i["phase"] == "review":
                r["checks"] = dict.fromkeys(CHECKS, "pass")
                if b == 3 and not s["post_rollback"]:
                    r.update(action="rollback", restart=2)
                else:
                    r["tracking"] = {}
                    if r["action"] == "continue":
                        r["forecast"] = outlook(b)
                    if s["due"]:
                        r["followup"] = "emergence seen"
            elif i["phase"] == "predict" and i["guard"]["repair"]:
                return predict("edit", "tone:r+0.02*t,g,b,1")
            return r

        with tempfile.TemporaryDirectory() as root:
            run = generate(
                "move",
                lambda: agent,
                root=root,
                renderer=fake_renderer,
                blocks=4,
                track=True,
                forecast=2,
                config={"continuity": True},
            ).parent
            result = audit(run)
            self.assertEqual(result["delivered_frames"], 45)
            self.assertEqual(result["rollbacks"], 1)
