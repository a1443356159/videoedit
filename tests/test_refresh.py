import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None,
    "Requires torch",
)
class TestRefresh(unittest.TestCase):
    def test_layout(self):
        from videoedit.projection import align

        old = np.zeros((480, 832), np.uint8)
        old[110:310, 220:620] = 255
        new = np.roll(old, 25, axis=0)
        weight = np.zeros_like(old, np.float32)
        weight[110:210, 220:420] = 1
        out = align(weight, old, new, size=(832, 480))
        self.assertEqual(out[145, 240], 1)
        self.assertEqual(out[112, 240], 0)
        self.assertEqual(out[145, 500], 0)
        self.assertFalse(align(weight, old, new * 0).any())

    def test_motion_and_bound(self):
        import torch

        from videoedit.projection import fuse

        x = torch.zeros(1, 3, 16, 60, 104)
        y = torch.tensor([-1.0, 0.0, 1.0])[None, :, None, None, None].expand_as(x)
        mask = torch.ones(1, 3, 1, 60, 104)
        self.assertLess(fuse(x, y, mask, 1).abs().max().item(), 1e-5)
        mask[..., 40:] = 0
        z = fuse(x, torch.ones_like(x) * 2, mask, 1)
        self.assertFalse(z[..., 40:].any())
        self.assertAlmostEqual(z[..., 10].mean().item(), 0.6, 5)
        self.assertTrue(torch.equal(fuse(x, y, mask * 0, 1), x))
