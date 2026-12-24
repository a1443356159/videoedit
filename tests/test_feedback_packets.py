import tempfile
import unittest
from pathlib import Path

from PIL import Image

from videoedit.adapters.writeback import refine
from videoedit.experiment import Experiment
from videoedit.feedback import anonymize, decision_set, packet


class FeedbackTests(unittest.TestCase):
    def test_bounded_writeback_keeps_prefix_and_limits_correction(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional model dependency")
        old = torch.zeros(1, 3, 1, 9, 9)
        proposed = torch.ones_like(old)
        x = torch.zeros(13, 18, 18, 3)
        x[0] = 0.25
        y = x.clone()
        y[-1, 8, 8] = 0.5

        def encode(pixels):
            self.assertTrue(torch.equal(pixels[:1], x[:1]))
            self.assertEqual(pixels.shape, x.shape)
            return -100 * proposed

        def run(mode):
            return refine(
                mode, old, proposed, x, y, 12, proposed, lambda z: x[1:], encode
            )

        self.assertIs(run("base"), proposed)
        spatial = run("spatial")
        bounded = run("bounded")
        self.assertEqual(bounded[..., 0, 0].count_nonzero().item(), 0)
        self.assertTrue(torch.all(bounded[..., 4, 4] > 1))
        self.assertAlmostEqual(
            ((bounded - spatial).norm() / spatial.norm()).item(), 0.5, places=5
        )

    def test_writeback_is_opt_in(self):
        self.assertNotIn("writeback", Experiment().data())
        for m in ("feedback", "bounded", "spatial"):
            cfg = Experiment(writeback=m)
            self.assertEqual(Experiment.parse(cfg.data()), cfg)
        with self.assertRaises(ValueError):
            Experiment(writeback="bounded", pixel_gain=0.2)
        with self.assertRaises(ValueError):
            Experiment(writeback="invalid")

    def test_holdout_starts_after_plan_and_preview(self):
        seen, hidden = decision_set(6, 8)
        self.assertEqual(list(seen), [6, 7, 8, 9, 10])
        self.assertEqual(list(hidden), [11, 12])
        for invalid in [(0, 1), (5, 4), (1, 2, 0), (1, 2, 1, False)]:
            with self.assertRaises(ValueError):
                decision_set(*invalid)

    def test_same_assignment_independent_of_input_order(self):
        a = ["p1", "off", "independent", "feedback"]
        self.assertEqual(anonymize(a, "test", 10), anonymize(a[::-1], "test", 10))
        with self.assertRaises(ValueError):
            anonymize(["off", "off"], "test", 0)

    def test_no_future_disclosure_or_reselection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            arms = {k: root / k for k in ("p1", "off", "independent", "feedback")}

            def write_frames(names, blocks):
                for arm in names:
                    for b in blocks:
                        folder = arms[arm] / f"b{b:04}" / "frames"
                        folder.mkdir(parents=True)
                        for j in range(4):
                            Image.new("RGB", (6, 5), (j, 20, 30)).save(
                                folder / f"{j}.jpg"
                            )

            write_frames(["off", "p1"], [3, 4, 5])
            r = packet(root, "x", arms, 8, 3, 3)
            self.assertEqual(list(r["order"].values()), ["off", "p1"])
            self.assertEqual([x.name for x in (root / "edit").iterdir()], ["x.jpg"])
            write_frames(["independent", "feedback"], [3, 4, 5])
            j = packet(root, "x", arms, 8, 3, 3, phase="judge")
            self.assertEqual(j["blocks"], [3, 4, 5])
            with self.assertRaises(FileExistsError):
                packet(root, "x", arms, 8, 3, 3, phase="judge")
            with self.assertRaises(ValueError):
                packet(root, "x", arms, 8, 3, 3, phase="audit")
            write_frames(arms, [6, 7])
            a = packet(root, "x", arms, 8, 3, 3, phase="audit")
            self.assertEqual(a["order"], j["order"])
            self.assertEqual(a["blocks"], [6, 7])
