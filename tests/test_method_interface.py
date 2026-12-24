import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoedit.free.experience import EXAMPLES, old_text, provision
from videoedit.free.methods import edit, selection
from videoedit.free.prepare import prepare

ROOT = Path(__file__).resolve().parents[1]


class MethodTest(unittest.TestCase):
    def test_detail_and_transfer(self):
        rng = np.random.default_rng(0)
        frames = rng.integers(30, 180, size=(3, 64, 80, 3), dtype=np.uint8)
        mask = np.zeros(frames.shape[:-1])
        mask[:, 12:39, 28:55] = 0.8
        blank = np.full_like(frames, 100)
        for rgb, ref in [(frames, None), (blank, frames[0])]:
            copy = rgb.copy()
            changed = edit(rgb, mask, 1, ref)
            self.assertEqual(changed.dtype, rgb.dtype)
            self.assertTrue(np.array_equal(copy, rgb))
            self.assertFalse(np.array_equal(changed, rgb))
            self.assertTrue(np.array_equal(changed[mask == 0], rgb[mask == 0]))
            self.assertTrue(np.array_equal(edit(rgb, mask, 0, ref), rgb))
        self.assertTrue(np.array_equal(edit(frames, mask, 1, frames), frames))
        for bad in [-1, 2, np.nan, np.ones((3, 3))]:
            self.assertRaises(ValueError, edit, frames, bad, 1)

    def test_causal_history(self):
        for ids in ([1, 8], [2, 1], [], [1, 1], [False], list(range(1, 8))):
            self.assertRaises(ValueError, selection, {"read": ids}, 8, (1, 7))
        self.assertRaises(ValueError, selection, {"unknown": True}, 8, (1, 7))
        self.assertEqual(selection({"read": [1, 7]}, 8, [1, 7])["read"], [1, 7])

    def test_library_isolation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("videoedit.free.prepare.subprocess.run") as ssh,
        ):
            cards = {}
            for arm in "ABCD":
                dest = Path(tmp) / arm
                task = {
                    "prompt": "a man in red",
                    "seed": 42,
                    "limit": 96,
                    "blocks": 32,
                    "fps": 16,
                    "audit": 0,
                }
                prepare(dest, "host", "runs/example", task)
                content = provision(dest, arm, ROOT)
                self.assertEqual(json.loads(ssh.call_args.kwargs["input"]), task)
                self.assertEqual(bool(content), arm == "B")
                self.assertNotIn("Forbid arbitrary", content)
                self.assertNotIn("JSON", content)
                self.assertNotIn('"action"', content)
                self.assertEqual(
                    len(content.splitlines()), len(set(content.splitlines()))
                )
                self.assertEqual((dest / "methods.json").exists(), arm in "CD")
                if arm in "CD":
                    cards[arm] = json.loads((dest / "methods.json").read_text())
            self.assertEqual(cards["C"].keys(), cards["D"].keys())
            for key, item in cards["D"].items():
                example = item.pop("example", None)
                self.assertEqual(item, cards["C"][key])
                self.assertEqual(bool(example), key in EXAMPLES)
                self.assertFalse(
                    any(t in str(item) for t in ("M09", "M19", "p04", "p06", "20272"))
                )
        self.assertGreater(len(list(old_text(ROOT))), 0)

    def test_client_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            provision(folder, "C")
            script = ROOT / "videoedit/free/client.py"
            (folder / "client.py").write_bytes(script.read_bytes())
            for flag in ["--methods", "--example"]:
                subprocess.run(
                    [sys.executable, str(folder / "client.py"), flag, "motion"],
                    capture_output=True,
                    check=True,
                )
            hits = [
                json.loads(x)["hit"]
                for x in (folder / "access.jsonl").read_text().splitlines()
            ]
            self.assertEqual(hits, [True, False])

    def test_templates(self):
        for key, src in EXAMPLES.items():
            env = {}
            exec(src, env)  # noqa: S102 - only bundled example templates
            rgb = np.ones((4, 12, 16, 3), np.uint8) * 50
            if key == "motion":
                result = env["phase_composite"](
                    rgb, [0, 1, 2, 3], [3, 2, 1, 0], np.ones(rgb.shape[:-1])
                )
            elif key == "framing":
                result = env["ease_shift"](rgb, 2, 3)
            else:
                xy = np.indices((12, 16))[::-1].transpose(1, 2, 0)
                result = env["layer"](rgb[0], rgb[0], xy, np.zeros((12, 16)))[None]
            self.assertTrue((result == 50).all())
