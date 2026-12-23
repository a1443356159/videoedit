"""Check mathematical and scheduling invariants separately from video quality."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from videoedit.routing import Router, common_support, indices

try:
    import torch
except ImportError:
    torch = None


class RouteTest(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads(
            (Path(__file__).resolve().parents[1] / "examples/router/value.json").read_text()
        )

    def test_history_only(self):
        rgb = np.zeros((12, 4, 4, 3), np.uint8)
        alpha = np.full(rgb.shape[:3], 255, np.uint8)
        router = Router(self.policy)
        for b in range(1, 8):
            reference = np.array([1.0, 2.0, 0.5, 128, 128])
            if b > 3:
                reference[:2] *= 0.1
            event = {}
            with patch("videoedit.routing.feature", return_value=reference):
                router.observe(b, rgb, alpha, event)
            if b == 4:
                self.assertEqual(event["observation"]["gain"], 0)
            if b == 5:
                self.assertAlmostEqual(event["observation"]["gain"], 0.8)
        with patch("videoedit.routing.feature", return_value=None):
            router.observe(8, rgb, alpha, {})
        self.assertNotIn(8, router.memory)
        self.assertEqual(router.streak, 0)
        self.assertNotIn(1, router.memory)
        self.assertNotIn(3, router.memory)

    def test_missing_support(self):
        m = np.full((12, 4, 6), 255, np.uint8)
        m[:4, :, :2] = 0
        m[4:8, :2, 2:] = 0
        self.assertEqual(indices(common_support(m, 4, 6)).shape, (2, 4))
        m[8:] = 0
        self.assertFalse(common_support(m, 4, 6).any())

    def test_invalid_policy(self):
        for invalid in ({"strength": 2}, {"weights": [0] * 4}, {"start": 0.6}):
            with self.assertRaises(ValueError):
                Router(self.policy | invalid)


@unittest.skipUnless(torch is not None, "torch optional")
class TensorTest(unittest.TestCase):
    def test_selective_contraction(self):
        from videoedit.routing import contract

        v = torch.randn(1, 3 * 16 * 3, 2, 4)
        orig = v.clone()
        support = np.ones((4, 4), bool)
        support[1, 1] = False
        idx = torch.from_numpy(indices(support, 48))
        contract(v, idx, torch.ones(4), 16)
        delta = (v - orig).view(3, 3, 4, 4, -1)
        self.assertTrue((delta[[0, 2]] == 0).all())
        self.assertTrue((delta[1, :, 1, 1] == 0).all())
        self.assertGreater(delta.abs().max().item(), 0)
        self.assertLess(delta.diff(dim=1).abs().max().item(), 1e-6)
        self.assertLess(delta.reshape(3, 3, 2, 2, 2, 2, -1).sum((3, 5)).abs().max().item(), 1e-5)

    def test_hook(self):
        from types import SimpleNamespace

        policy = {
            "mode": "value",
            "after_step": 2,
            "strength": 0.8,
            "start": 0.18,
            "full": 0.55,
            "protect_recent": 1,
            "weights": [0.4, 0.25, 0.25, 0.1],
            "persistence": 2,
        }
        r = Router(policy)
        support = np.ones((30, 52), bool)
        r.memory = {i: (0.7, support) for i in (4, 5, 6)}
        shape = 1, 4680 * 7, 1, 2
        layer = {"k": torch.randn(shape), "v": torch.randn(shape)}
        k, v = layer["k"].clone(), layer["v"].clone()
        event = {"b": 7}
        _, tap = r.apply(SimpleNamespace(kv=[layer]), list(range(1, 7)), [], event)
        self.assertEqual(set(event["affected"]), {4, 5})
        tap(1, None)
        self.assertTrue(torch.equal(layer["v"], v))
        tap(2, None)
        self.assertTrue(torch.equal(layer["k"], k))
        self.assertFalse(torch.equal(layer["v"], v))
        self.assertTrue(torch.equal(layer["v"][:, 4680 * 5 :], v[:, 4680 * 5 :]))
        self.assertTrue(torch.equal(layer["v"][:, : 4680 * 3], v[:, : 4680 * 3]))
