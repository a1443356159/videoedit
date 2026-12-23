"""Synthetic causal checks independent of the subject category."""

import unittest

import numpy as np

from videoedit.zones import Zones


def block(n=12, x=20, textured=False):
    rgb = np.zeros((n, 100, 200, 3), np.uint8)
    mask = np.zeros(rgb.shape[:3], np.uint8)
    mask[:, 10:90, x : x + 120] = 255
    patch = rgb[:, 10:90, x : x + 120]
    patch[:] = 122
    if textured:
        patch[:, :, ::4] = 195
    return rgb, mask


class ZonesTest(unittest.TestCase):
    def baseline(self, textured=False):
        zones = Zones()
        for b in range(1, 4):
            rgb, mask = block(9 if b == 1 else 12, textured=textured)
            risk = zones.observe(b, rgb, mask)
            self.assertEqual(risk.dtype, np.float32)
            self.assertEqual(risk.shape, mask.shape[1:])
            self.assertFalse(risk.any())
        return zones

    def test_local_cast_and_recovery(self):
        zones = self.baseline()
        rgb, mask = block(x=60)
        rgb[mask == 0] = (128, 180, 80)
        self.assertFalse(zones.observe(4, rgb, mask).any())
        rgb[:, 10:90, 60:84] = (100, 155, 100)
        for b in (5, 6, 7):
            risk = zones.observe(b, rgb, mask)
            self.assertGreater(risk[30:70, 65:78].mean(), 0.5)
            self.assertFalse(risk[mask[-1] == 0].any())
            self.assertFalse(risk[:, 120:].any())
            self.assertTrue(np.all((risk >= 0) & (risk <= 1)))
        self.assertFalse(zones.observe(8, *block()).any())

    def test_detail_both_directions(self):
        for textured in (True, False):
            zones = self.baseline(textured)
            changed = zones.observe(4, *block(textured=not textured))
            self.assertGreater(changed[30:70, 40:120].mean(), 0.5)

    def test_missing_masks_or_reference(self):
        rgb, mask = block(textured=True)
        self.assertFalse(Zones().observe(4, rgb, mask).any())
        zones = self.baseline()
        mask[-1] = 0
        self.assertFalse(zones.observe(4, rgb, mask).any())
        mask[:] = 0
        self.assertFalse(zones.observe(5, rgb, mask).any())
        self.assertFalse(zones.observe(6, *block()).any())
