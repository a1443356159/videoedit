import tempfile
import unittest

import numpy as np

from videoedit.experiment import Experiment
from videoedit.forecast import CHECKS
from videoedit.generation_protocol import RenderProfile, check, check_events, read
from videoedit.guard import generate
from videoedit.pixels import apply
from videoedit.temporal import sample, schedule
from videoedit.trajectory import audit

if __package__:
    from .test_continuity import outlook
    from .test_generation import fake_renderer, predict, reply
else:
    from test_continuity import outlook
    from test_generation import fake_renderer, predict, reply


class TemporalTests(unittest.TestCase):
    def test_observation_schedule(self):
        self.assertEqual(sample([5, [3, 4]], 12, 6), [1, 3, 4, 6, 11, 12])
        for bad in ([], [True], [7], [1, [3, 9]], [1, [9, 10]], [1, [4, 3]]):
            with self.assertRaises(ValueError):
                sample(bad, 9, 6)

    def test_windows_compose_and_keep_global_time(self):
        rgb = np.zeros((12, 12, 12, 3), dtype=np.uint8)
        code = "@2-4:tone:t,g,b,1;@4-4:tone:r,r,b,1;@9-9:tone:0,0,1,x"
        phases = []
        result = apply(code, rgb, [], phase_stats=phases)
        self.assertEqual(len(phases), 3)
        self.assertEqual(result[3, 0, 0].tolist(), [70, 70, 0])
        self.assertEqual(result[8, 0, -1].tolist(), [0, 0, 255])
        self.assertFalse(result[[0, 4, 5, 6, 7, 9, 10, 11]].any())
        self.assertFalse(rgb.any())
        mae = result.mean(axis=(1, 2, 3)).tolist()
        event = {
            "step": 2,
            "program": code,
            "phases": phases,
            "frame_mae": mae,
            "rgb_mae": 1,
            "latent_rms": 0.01,
        }
        task = {"seed": 1, "experiment": {"segment_frames": 6}}
        events = {
            "block": 2,
            "seed": 1,
            "frames": 12,
            "history": "full",
            "edits": [event],
        }
        decision = dict(predict("edit", code), step=2)
        check_events(events, 2, task, decision, "full", 12)
        mae[4] = 1
        with self.assertRaises(ValueError):
            check_events(events, 2, task, decision, "full", 12)

    def test_each_component_is_validated(self):
        def accept(s, limit=6, b=1):
            cfg = Experiment(segment_frames=limit, pixel_tools=("tone", "geometry"))
            check(
                predict("edit", s),
                "predict",
                b,
                3,
                "none",
                2,
                RenderProfile(),
                experiment=cfg,
            )

        code = "@2-3:x+.01*t,y,1,0;@8-9:tone:r,g,b,1"
        accept(code)
        accept("@11-12:x,y,1,-1", b=2)
        for bad in (
            "@0-1:x,y,1,0",
            "@1-7:x,y,1,0",
            "@9-10:x,y,1,0",
            "@1-1:retime:reverse",
            code + ";@2-2:layers:dog:0,1,0,0",
            code + ";@5-5:x,y,1,1",
            code + ";@6-6:__import__('abc')",
            "@1-2:@1-1:tone:r,g,b,1",
        ):
            with self.assertRaises(ValueError):
                accept(bad)
        for limit in (0, 1):
            with self.assertRaises(ValueError):
                accept(code, limit)
        self.assertEqual(len(schedule(code, 9)), 2)

    def test_next_scan_and_dense_inspection(self):
        def agent(p):
            i = read(p / "input.json")
            b = i["block"]
            r = reply(i)
            if i["phase"] == "predict":
                if b == 2 and i["step"] == 2:
                    self.assertEqual(i["sampled_frames"], [1, 4, 5, 6, 11, 12])
                    return predict("inspect")
                self.assertEqual(
                    i["sampled_frames"], list(range(1, 10 if b == 1 else 13))
                )
            if i["phase"] == "review":
                r["checks"] = dict.fromkeys(CHECKS, "pass")
                r["tracking"] = {}
                if r["action"] == "continue":
                    r["forecast"] = dict(outlook(b), scan=[5, [4, 6]])
                if i["guard"]["outlook"]["due"]:
                    r["followup"] = "observed"
            return r

        with tempfile.TemporaryDirectory() as root:
            result = generate(
                "move",
                lambda: agent,
                root=root,
                renderer=fake_renderer,
                blocks=2,
                track=True,
                forecast=2,
                config={"continuity": True, "scan_stride": 6},
            )
            self.assertEqual(audit(result.parent)["delivered_frames"], 21)
