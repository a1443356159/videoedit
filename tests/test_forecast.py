import copy
import tempfile
import unittest

from videoedit.forecast import check_forecast, check_outlook, check_plan, observation
from videoedit.generation_protocol import read, verify_generation
from videoedit.guard import AXES, generate, verify_lineage

if __package__:
    from .test_generation import fake_renderer as renderer
    from .test_generation import predict, reply
else:
    from test_generation import fake_renderer as renderer
    from test_generation import predict, reply


def forecast(b):
    return {
        "risk": {"motion": 35, "framing": 18, "view": 82},
        "target": "view",
        "present": [],
        "onset": b + 1,
        "last": b + 1,
        "act": b + 1,
        "fallback": b,
        "evidence": "rear expanding",
        "trigger": "plate eclipses doors",
    }


class ForecastTests(unittest.TestCase):
    def test_diagnostics_optional(self):
        self.assertEqual(
            observation({"history": "full", "edits": []}),
            {"history": "full", "edits": []},
        )
        row = observation(
            {
                "history": "scene",
                "edits": [],
                "local_flow": {"current": {"left": [-1, 1, 2]}},
                "motion": {"mask_frames": 3, "relative_xy": None},
            }
        )
        self.assertIsNone(row["motion"]["relative_xy"])
        self.assertEqual(row["flow"]["left"], [-1, 1, 2])

    def test_windows_and_recovery(self):
        from benchmarks.motion20.forecast_report import flags, prediction, stats

        record = {
            "events": [
                ["view", 43, 48, "angle"],
                ["framing", 47, 52, "tail"],
                ["motion", 94, 141, "road"],
                ["artifact", 65, 68, "damage"],
            ]
        }
        controls = flags(record, 141)
        self.assertEqual(stats(controls, 46, 93)["initial"], 0)
        self.assertEqual(stats(controls, 46, 93)["clear"], 41)
        self.assertEqual(stats(controls, 46, 93)["artifact"], 4)
        self.assertFalse(prediction(forecast(4), controls, 4, "motion")["event"])
        p = prediction(forecast(4), controls, 4, "view")
        self.assertTrue(p["ongoing"])
        self.assertEqual(p["first"], 46)
        self.assertEqual(prediction(forecast(6), controls, 6, "motion")["first"], 94)

    def test_windows(self):
        q = forecast(4)
        check_forecast(q, 4, 8)
        for patch in [
            {"act": 4},
            {"act": 6},
            {"last": 9},
            {"onset": True},
            {"fallback": 5},
            {"risk": {"motion": 35, "view": True, "framing": 17}},
            {"trigger": " "},
            {"last": None},
            {"present": ["unknown"]},
            {"evidence": ""},
        ]:
            with self.assertRaises(ValueError):
                check_forecast({**q, **patch}, 4, 8)
        check_forecast(dict(q, present=["view"], last=None), 4, 8)
        with self.assertRaises(ValueError):
            check_outlook(
                {"action": "continue", "forecast": q}, {"through": 8, "due": [3]}, 4
            )

    def test_scheduled_pixels(self):
        q = dict(
            forecast(4),
            actions=[{"block": 5, "scene": True, "program": "field:car:3,0,1,0"}],
        )
        check_plan(q, "car", 4, 4)
        with self.assertRaises(ValueError):
            check_plan(q, "horse", 4, 4)
        for patch in [
            {"block": 4},
            {"block": 6},
            {"scene": 1},
            {"program": "pose:car:5,1,0,0"},
        ]:
            r = copy.deepcopy(q)
            r["actions"][0].update(patch)
            with self.assertRaises(ValueError):
                check_plan(r, "car", 4, 4)

    def test_only_latest_path_steers(self):
        from videoedit.forecast import ledger_entry, packet

        ledger = []
        triple = ["continuous edge", "two clear tires", "parallel"]
        for b in (1, 2, 3):
            info = packet(ledger, b, 2, 4, False, rolling=True)
            f = dict(forecast(b), act=None, last=None, onset=None)
            r = {"action": "continue", "forecast": f}
            if b > 1:
                self.assertEqual(info["due"], [b - 1])
                r["followup"] = "edge held"
            for bad in ([], [triple[:2]], [["", "a", "b"]], None):
                f["path"] = bad
                with self.assertRaises(ValueError):
                    check_outlook(r, info, b)
            f["path"] = [triple] * min(2, 4 - b)
            check_outlook(r, info, b)
            ledger.append(ledger_entry(b, 2, 4, f, False))
        self.assertNotIn("path", info["active"][0]["forecast"])
        self.assertIn("path", info["active"][1]["forecast"])
        self.assertIn("path", ledger[0]["forecast"])
        with self.assertRaises(ValueError):
            check_outlook(r, dict(info, rolling=False), 3)

    def test_rollout_configuration_and_missing_forecast(self):
        from videoedit.forecast import ForecastAudit
        from videoedit.guard import Guard

        for flags in (
            {"forecast": 4},
            {"track": True},
            {"forecast": 4, "track": True, "rolling": 1},
        ):
            with self.assertRaises(ValueError):
                Guard(None, 3, 2, **{"rolling": True, **flags})
        verifier = ForecastAudit(
            {
                "blocks": 10,
                "director": {
                    "forecast": 4,
                    "guarded": True,
                    "tracking": 1,
                    "rolling": True,
                },
            }
        )
        state = {
            "through": 5,
            "post_rollback": False,
            "active": [],
            "due": [],
            "rolling": True,
        }
        info = {"phase": "review", "block": 1, "guard": {"outlook": state}}
        with self.assertRaisesRegex(ValueError, "lacks forecast"):
            verifier.observe(info, {"action": "continue"})
        state["active"].append({"issued": 2})
        with self.assertRaisesRegex(ValueError, "ledger changed"):
            verifier.observe(info, {"action": "abort"})

    def test_rolling_rewind(self):
        self.run_rewind(True)

    def test_live_rewind(self):
        self.run_rewind(False)

    def run_rewind(self, rolling):
        observed = []

        def agent(path):
            info = read(path / "input.json")
            b = info["block"]
            state = info["guard"]["outlook"]
            observed.append((b, info["phase"], state))
            r = reply(info)
            if info["phase"] == "review":
                r["checks"] = dict.fromkeys(AXES, "pass")
                if b == 3 and not state["post_rollback"]:
                    r.update(action="rollback", restart=2)
                elif r["action"] in ("continue", "finish"):
                    if rolling:
                        r["tracking"] = {}
                    if r["action"] == "continue":
                        r["forecast"] = forecast(b)
                        if rolling:
                            r["forecast"]["path"] = [["edge", "contact", "angle"]] * (
                                state["through"] - b
                            )
                    if state["due"]:
                        r["followup"] = "rear stable after camera change"
            elif info["phase"] == "predict" and info["guard"]["repair"]:
                return predict("edit", "tone:r+0.025*t,g,b,1")
            return r

        with tempfile.TemporaryDirectory() as root:
            run = generate(
                "move",
                lambda: agent,
                root=root,
                renderer=renderer,
                forecast=2,
                rolling=rolling,
                track=rolling,
                blocks=4,
            ).parent
            self.assertEqual(verify_generation(run)["director"]["forecast"], 2)
            self.assertEqual(len(verify_lineage(run)), 1)
            if rolling:
                from videoedit.trajectory import audit

                self.assertEqual(audit(run)["delivered_frames"], 45)
            after = [s for b, p, s in observed if p == "predict" and s["post_rollback"]]
            self.assertEqual(
                [[r["issued"] for r in s["active"]] for s in after],
                [[1], [1, 2], [2, 3]],
            )
            self.assertEqual(
                [r["post_rollback"] for r in after[1]["active"]], [False, True]
            )
            self.assertEqual(after[-1]["through"], 4)
            self.assertEqual(after[-1]["due"], [3])
            self.assertEqual(after[-1]["active"][0]["observed"]["edits"][0]["step"], 2)
