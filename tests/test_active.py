import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from videoedit.active import Control, validate
from videoedit.observe import observe
from videoedit.pixels import parse


def reply(action="keep", program=""):
    return {
        "evidence": "B2, frame 3",
        "prediction": "watch B3",
        "preserve": "motion",
        "action": action,
        "program": program,
    }


class ActiveTest(unittest.TestCase):
    def test_examples(self):
        from videoedit.contracts import check_plan, check_review

        ex = Path(__file__).resolve().parents[1] / "examples"
        d = ex / "active"

        def read(p):
            return json.loads(p.read_text(encoding="utf8"))

        records = read(d / "decisions_active.json")
        for scene in ["rally", "turn", "beach"]:
            plan = check_plan(read(d / (scene + "_active.json")), read(ex / (scene + ".json")))
            for branch in plan["branches"]:
                rows = records[branch["id"]]
                self.assertEqual(
                    [x["program"] for x in rows if x["action"] == "edit"],
                    [x["program"] for x in branch["edits"]],
                )
                self.assertEqual(set(branch), {"id", "edits", "start"})
                for x in rows:
                    validate({k: x[k] for k in reply()}, x["block"], x["step"])
        for path in d.glob("*judge.json"):
            check_review(read(path), ["A", "B"])

    def test_invalid_reply_can_be_fixed_without_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            c = Control(d / "q", [2])
            (d / "b0002").mkdir()

            def pack(run, b, s, request, memory):
                request.mkdir()
                (request / "contact.jpg").write_bytes(b"pic")
                request.with_suffix(".json").write_text(json.dumps(reply("edit", "x, y, 1, 7")))
                (c.folder / "b0002s2_retry.json").write_text(json.dumps(reply()))

            with patch("videoedit.active.observe", pack):
                self.assertIsNone(c.decide(d, 2, 2))
            self.assertEqual(len(c.memory), 1)
            retry = c.folder / "b0002s2_retry"
            self.assertIn("source offset", (retry / "error.json").read_text())
            self.assertEqual(b"pic", (retry / "contact.jpg").read_bytes())

    def test_packet_boundaries(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task.json").write_text(
                json.dumps({"goal": "go", "prompt": "go", "fps": 16, "blocks": 3})
            )

            def fill(b, k, value):
                d = root / f"b{b:04}" / k
                d.mkdir(parents=True, exist_ok=True)
                for j in range(1, 4):
                    Image.new("RGB", (12, 12), (value, 1, 2)).save(d / f"{j:02}.jpg")

            for k in ["frames", "step2", "draft2"]:
                fill(1, k, 32)
            (root / "b0001" / "decision2.json").write_text(
                json.dumps(dict(reply("edit", "x-.02*t,y,1,0"), block=1, step=2))
            )
            fill(2, "step2", 70)

            def packet(key):
                dest = root / key
                observe(root, 2, 2, dest)
                return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in dest.iterdir()}

            first = packet("before")
            self.assertIn("feedback.jpg", first)
            fill(2, "frames", 250)
            fill(2, "step3", 80)
            fill(3, "step2", 151)
            self.assertEqual(first, packet("after"))

    def test_contract(self):
        for invalid in [
            dict(reply(), seed=21),
            reply("keep", "x,y,1,0"),
            reply("inspect"),
            reply("edit", "x,y,1,2"),
            reply("edit", 'tone: r,g,b,__import__("os")'),
        ]:
            with self.assertRaises(ValueError):
                validate(invalid, 2, 3)
        validate(reply("edit", "tone: r,g,b,ramp(t)"), 1, 2)
        with self.assertRaises(ValueError):
            parse("r,g,b,0", 1)

    def test_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            c = Control(d / "q", [2])
            (d / "b0002").mkdir()

            def pack(run, b, s, request, memory):
                request.mkdir()
                (request / "contact.jpg").write_bytes(b"pic")
                act = reply("inspect") if s == 2 else reply("edit", "x-.01*t,y,1,0")
                request.with_suffix(".json").write_text(json.dumps(act))

            with patch("videoedit.active.observe", pack):
                self.assertFalse(c.wants(1, 2))
                self.assertFalse(c.wants(2, 3))
                self.assertIsNone(c.decide(d, 2, 2))
                self.assertTrue(c.wants(2, 3))
                self.assertEqual(c.decide(d, 2, 3), "x-.01*t,y,1,0")
                self.assertFalse(c.wants(2, 3))
                self.assertEqual(len(c.memory), 2)

    def test_tone(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("optional pixels")
        from videoedit.pixels import apply

        self.assertTrue(cv2.__version__)
        frames = np.full((3, 20, 22, 3), 60, dtype=np.uint8)
        y = apply("tone: r+.1,g,b,ramp(t)*ramp(x)", frames, [])
        np.testing.assert_array_equal(y[0], frames[0])
        np.testing.assert_array_equal(y[..., 1:], frames[..., 1:])
        self.assertEqual(y[-1, 0, 0, 0], 60)
        self.assertGreater(y[-1, 0, -1, 0], 80)
        np.testing.assert_array_equal(apply("tone: r,g,b,1", frames, []), frames)
