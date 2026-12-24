"""Regression checks for the anonymous comparison and missing observations."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.motion20.free_review import collect
from benchmarks.motion20.free_tables import first_pair, row
from videoedit.free.session import put


class FreeStudyTests(unittest.TestCase):
    def test_first_pair_requires_two_observations(self):
        self.assertIsNone(first_pair([False, True, None, True]))
        self.assertEqual(first_pair([False, True, True, True]), 2)
        r = row({"1": {"gaps": [None, 14, 18], "features": {}}}, 1, 1)
        self.assertEqual((r["frames"], r["detected"], r["margin_lt16"]), (3, 2, 1))
        self.assertEqual(r["upper_rel_blocks"], 0)
        self.assertIsNone(r["aspect"])

    def test_audit_is_sealed_and_linked_to_selection(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            exp = root / "expts" / "trial"
            data = exp / "data"
            controls = root / "controls" / "trial"
            task = {"prompt": "p", "seed": 7, "blocks": 1, "audit": 1}
            for folder in (exp, data, controls):
                folder.mkdir(parents=True, exist_ok=True)
                put(folder / "task.json", task)
            put(data / "final.json", {"name": "a"})
            d = data / "a" / "b0001"
            d.mkdir(parents=True)
            put(d.parent / "branch.json", {"owners": ["a"]})
            put(
                d / "trace.json",
                {"block": 1, "seed": 7, "history": [], "latent": "h", "edits": [{}]},
            )
            a = exp / "audit" / "b0002"
            a.mkdir(parents=True)
            put(a.parent / "done.json", {"name": "a"})
            trace = {
                "block": 2,
                "seed": 7,
                "history": ["h"],
                "latent": "z",
                "edits": [],
            }
            # Mock only link handling to avoid needing symlink privileges on Windows.
            with (
                patch.object(Path, "symlink_to"),
                patch.object(Path, "resolve", return_value=Path("same")),
            ):
                for invalid in [{"history": ["other"]}, {"edits": [{}]}, {"seed": 42}]:
                    put(a / "trace.json", {**trace, **invalid})
                    self.assertRaises(ValueError, collect, root, "trial", ("free",))
                put(a / "trace.json", trace)
                t, arms, _ = collect(root, "trial", ("free",))
                self.assertEqual(task, t)
                self.assertEqual(list(arms), ["free"])
