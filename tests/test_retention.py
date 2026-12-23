"""Memory, selective prefill and optional Wan cache tests."""

import json
import unittest
from pathlib import Path

import numpy as np

from videoedit.coat import NAMES, Coat
from videoedit.contracts import check_plan
from videoedit.memory_plan import make
from videoedit.pixels import MEMORY, apply, parse
from videoedit.retention import check, route, torso_tokens, trim_tokens
from videoedit.scale_audit import canonical

E = Path(__file__).resolve().parents[1] / "examples"


def read(file):
    return json.loads((E / file).read_text(encoding="utf-8-sig"))


class RetentionTest(unittest.TestCase):
    def setUp(self):
        self.rule = dict(method="score", category="dog", **read("fur/historian.json"))
        self.task = read("beach.json")
        self.early = {i: [1, 2, 0.4, 30, 0] for i in range(1, 4)}

    def test_selective(self):
        self.early[4] = [0.25, 0.9, 0.21, 13, 60]
        self.early[5] = None
        self.assertEqual(route(self.rule, self.early, 6)[0], [1, 2, 3, 5])
        self.early[6] = [1, 2, 0.4, 30, 0]
        self.assertEqual(route(self.rule, self.early, 6)[0], [1, 2, 3, 5])
        self.assertEqual(route(self.rule, self.early, 12)[0], [1, 11])
        for i in range(7, 12):
            self.early[i] = self.early[2]
        self.assertEqual(route(dict(self.rule, anchors=3), self.early, 12)[0], [1, 2, 3, 9, 10, 11])
        self.assertEqual(route(dict(self.rule, method="fixed"), {}, 12)[0], [1, 11])
        for invalid in (
            {"anchors": 0},
            {"threshold": np.nan},
            {"weights": [1, 2]},
            {"recent": True},
        ):
            with self.assertRaises(ValueError):
                check(dict(self.rule, **invalid))

    def test_replay(self):
        for file in ("material", "routes", "second", "matched", "frame"):
            plan = read("fur/" + file + ".json")
            check_plan(plan, self.task)
        h = read("fur/historian.json")
        material = read("fur/fibereditor.json")
        plan = make(self.task, "test", 6, "dog", h, material)
        self.assertEqual(plan["branches"][0]["history"], self.rule)
        with self.assertRaises(ValueError):
            make(self.task, "test", 3, "dog", h, material)
        with self.assertRaises(ValueError):
            make(self.task, "test", 6, "cat", h, material)
        self.assertEqual(NAMES, MEMORY)
        with self.assertRaises(ValueError):
            parse("surface:dog: fiber,0,0,0", 3)

    def test_anchor(self):
        rng = np.random.default_rng(9)
        sample = rng.integers(50, 150, (4, 96, 164, 3), dtype="uint8")
        m = np.zeros(sample.shape[:3], "float32")
        m[:, 10:88, 15:145] = 1
        norm = canonical(sample[0], m[0], span=90)
        self.assertGreater(norm["canon_fine"], 0)
        self.assertEqual(norm["edge"], 0)
        self.assertEqual(canonical(sample[0], m[0] * 0), {})
        bank = Coat(sample, m)
        old = bank.features.copy()
        raw = np.full_like(sample, 120)
        program = "memory:dog: coat*(fiber+loss*tuft),0,0,0"

        def edit():
            return apply(program, raw, [sample], subject_masks=m, previous_masks=m, memory=bank)

        a = edit()
        self.assertTrue(np.any(a != raw))
        np.testing.assert_array_equal(a[:, 0], raw[:, 0])
        np.testing.assert_array_equal(a, edit())
        np.testing.assert_array_equal(old, bank.features)
        with self.assertRaises(ValueError):
            apply(program, raw, [sample], subject_masks=m, previous_masks=m)
        with self.assertRaises(ValueError):
            Coat(raw, m * 0)

    def test_framing_override(self):
        policy = dict(self.rule, method="framing")
        rows = {i: [1, 2, 0.4, 30, 0, 0.15] for i in (1, 2, 3)}
        for i in range(4, 9):
            rows[i] = [0.3, 0.4, 0.3, 20, 45, 0.15]
        for area, expected in [(0.15, [1, 8]), (0.19, [1, 7, 8]), (0.24, [1, 6, 7, 8])]:
            rows[8][5] = area
            self.assertEqual(route(policy, rows, 9)[0], expected)
        rows[8] = None
        self.assertEqual(route(policy, rows, 9)[0], [1, 6, 7, 8])

    def test_token_grid(self):
        m = np.zeros((12, 480, 832), dtype="float32")
        m[4:8, 100:350, 220:620] = 1
        a = torso_tokens(m).reshape(3, 30, 52)
        self.assertTrue(a[1, 10, 26])
        self.assertFalse(a[1, 21, 26])
        self.assertFalse(a[0].any() or a[2].any())
        self.assertTrue(torso_tokens(m[3:]).reshape(3, 30, 52)[1, 10, 26])

    def test_attention_offsets(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional model environment")
        x = torch.arange(7).view(1, 7, 1, 1)
        layer = {
            "k": x.clone(),
            "v": x.clone() + 100,
            "local_end_index": torch.tensor([6]),
            "global_end_index": torch.tensor([6]),
        }
        self.assertEqual(trim_tokens([layer], np.array([0, 1, 1, 0, 0, 0], bool)), 2)
        self.assertEqual(layer["local_end_index"].item(), 4)
        self.assertEqual(layer["global_end_index"].item(), 6)
        self.assertEqual(layer["v"][0, :4].flatten().tolist(), [100, 103, 104, 105])
        self.assertEqual(layer["k"][0, :4].flatten().tolist(), [0, 3, 4, 5])
