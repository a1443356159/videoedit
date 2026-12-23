import unittest

import numpy as np

from videoedit.palette import correct, shifts, stats


class PaletteTest(unittest.TestCase):
    def test_correction(self):
        mask = np.zeros((12, 80, 100), np.uint8)
        mask[:, 10:70, 10:90] = 255
        now = np.full(mask.shape + (3,), [109, 169, 113], np.uint8)
        ref = np.full_like(now, 128)
        p = {"color_gain": 1, "light_gain": 1, "color_cap": 32, "light_cap": 32}
        lut = shifts(stats(now, mask), stats(ref, mask), p)
        risk = np.ones(mask.shape[1:], np.float32)
        risk[:, :40] = 0
        x = correct(now[0], mask[0], risk, lut, 6)
        self.assertTrue(np.array_equal(x[:, :40], now[0, :, :40]))
        self.assertTrue(np.array_equal(x[mask[0] == 0], now[0][mask[0] == 0]))
        self.assertLess(np.max(np.abs(x[40, 60].astype(float) - 128)), 4)
        self.assertIsNone(stats(now, mask * 0))

    def test_neutral(self):
        im = np.random.default_rng(15).integers(0, 256, (44, 63, 3), dtype=np.uint8)
        mask = np.full(im.shape[:2], 255, np.uint8)
        weight = np.ones_like(mask, np.float32)
        self.assertTrue(
            np.array_equal(im, correct(im, mask, weight, np.zeros((3, 256), np.float32), 3))
        )
