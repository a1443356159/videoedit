import tempfile
import unittest
from pathlib import Path

import numpy as np

from videoedit import Experiment, RenderProfile
from videoedit.compare_generation import validate_pair
from videoedit.generation_protocol import check, evidence
from videoedit.motion import motion
from videoedit.render import save
from videoedit.resume_generation import Recovery
from videoedit.shot_metrics import MaterialTrace, summarize


class ExperimentTests(unittest.TestCase):
    def test_presets(self):
        path = Path(__file__).resolve().parents[1] / "examples/generation"
        self.assertGreater(len(list(path.glob("*.json"))), 6)
        for item in path.glob("*.json"):
            cfg = Experiment.parse(item)
            self.assertEqual(cfg, Experiment.parse(cfg.data()))
        self.assertEqual(Experiment.parse(path / "default.json"), Experiment())

    def test_bad_config(self):
        for config in (
            {"pixel_gain": float("nan")},
            {"pixel_gain": 0},
            {"edit_steps": [True]},
            {"recent_blocks": 6},
            {"pixel_tools": ["python"]},
            {"history_tools": ["clean", "clean"]},
            {"egit_step": 1},
            {"literal_prompt": 1},
            {"allow_revision": "false"},
        ):
            with self.assertRaises(ValueError):
                Experiment.parse(config)

    def test_tool_boundaries(self):
        cfg = Experiment(edit_steps=(3,), pixel_tools=("tone",), history_tools=())
        pred = {
            "action": "edit",
            "evidence": "p",
            "prediction": "a",
            "preserve": "z",
            "program": "tone:r,g,b+0.1,1",
        }
        check(pred, "predict", 2, 5, "dog", 3, RenderProfile(), experiment=cfg)
        for s, code in ((2, pred["program"]), (3, "x,y,1,0")):
            with self.assertRaises(ValueError):
                check(
                    {**pred, "program": code},
                    "predict",
                    2,
                    5,
                    "dog",
                    s,
                    RenderProfile(),
                    experiment=cfg,
                )
        self.assertEqual(cfg.history(6, 9, "dog"), ["full"])
        self.assertFalse(Experiment(pixel_tools=()).can_revise("dog", 4))
        self.assertFalse(Experiment(pixel_tools=("memory",)).can_revise("car", 4))
        self.assertFalse(Experiment(allow_revision=False).can_revise("horse", 1))
        self.assertFalse(Experiment(pixel_tools=("memory",)).can_revise("horse", 3))
        self.assertTrue(Experiment(pixel_tools=("memory",)).can_revise("horse", 4))

    def test_literal(self):
        cfg = Experiment(literal_prompt=True)
        plan = {"action": "render", "plan": "shot", "category": "car", "prompt": "drive"}
        check(plan, "plan", 0, 3, "none", 0, RenderProfile(), experiment=cfg, request="drive")
        with self.assertRaises(ValueError):
            check(plan, "plan", 0, 3, "none", 0, RenderProfile(), experiment=cfg, request="other")

    def test_evidence_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "old"
            packet = parent / "requests" / "0000_plan_0000_0"
            packet.mkdir(parents=True)
            (parent / "render").mkdir()
            save(parent / "render/task.json", {"director": {"kind": "mailbox"}})
            save(parent / "failed.json", {"error": "TimeoutError"})
            info = {
                "request": "drive",
                "phase": "plan",
                "blocks": 2,
                "block": 0,
                "profile": {},
                "plan": {},
                "revision": None,
            }
            plan = {"action": "render", "plan": "shot", "category": "car", "prompt": "drive"}
            save(packet / "input.json", info)
            save(packet / "reply.json", plan)
            save(
                parent / "timeline.json",
                [{"key": packet.name, **plan, "evidence_files": evidence(packet)}],
            )
            new = Path(tmp) / "new" / "requests" / packet.name
            new.mkdir(parents=True)
            (new / "READY").touch()
            save(new / "input.json", {**info, "blocks": 5})
            restore = Recovery(parent)
            with self.assertRaisesRegex(ValueError, "Replay differs"):
                restore(new)
            save(new / "input.json", info)
            self.assertEqual(restore(new), plan)
            self.assertTrue((new.parent.parent / "recovery.json").exists())

    def test_rejected_material_never_enters_memory(self):
        trace = MaterialTrace()
        im = np.zeros((2, 144, 240, 3), np.uint8)
        alpha = np.ones((2, 144, 240), np.float32)
        trace.measure("S2", im + 180, alpha)
        good = trace.measure("S2", im + 45, alpha)
        self.assertEqual(good["previous"], {})
        trace.commit(1, {"S2": good})
        self.assertEqual(trace.measure("S2", im, alpha)["early"], good["current"])
        self.assertEqual(trace.measure("final", im, alpha)["early"], {})

    def test_motion_and_missing_tracking(self):
        rng = np.random.default_rng(238)
        texture = rng.integers(25, 220, (240, 416), dtype=np.uint8)
        alpha = np.zeros((5, 240, 416), np.float32)
        alpha[:, 44:184, 143:255] = 1
        frames = np.stack(
            [
                np.where(
                    alpha[i], np.roll(texture, 2 * i, axis=1), np.roll(texture, -3 * i, axis=1)
                )
                for i in range(5)
            ]
        )
        rgb = np.repeat(frames[:, :, :, None], 3, axis=-1)
        result = motion(rgb, alpha)
        self.assertAlmostEqual(result["relative_xy"][0], 5, delta=0.3)
        self.assertNotIn("relative_xy", motion(rgb, np.zeros_like(alpha)))

    def test_unknown_is_not_safe(self):
        f = {"edge": 0.01, "area": 0.35}
        result = summarize([{"frames": [f, None, f, f, f, None, None, None], "motion": {}}])
        self.assertEqual(result["detected"], 4)
        self.assertEqual(result["first_three_near"], 3)
        self.assertEqual(result["first_three_missing"], 6)

    def test_unmatched_baseline_rejected(self):
        task = {"prompt": "move", "seed": 2}
        raw = {
            "task": task,
            "branch": {"id": "baseline", "start": 1},
            "adapter": "self_forcing",
            "timeline": [task],
            "lengths": [9],
            "parent": None,
        }
        active = {**raw, "branch": {"id": "active", "start": 1}}
        validate_pair(raw, active)
        for bad in (
            {"task": {**task, "seed": 1}},
            {"lengths": [8]},
            {"parent": "other"},
            {"branch": {"id": "active"}},
        ):
            with self.assertRaises(ValueError):
                validate_pair({**raw, **bad}, active)
