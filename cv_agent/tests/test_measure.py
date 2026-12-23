"""Measurements are computed by code. Synthetic images, no models."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import measure  # noqa: E402


def film(points, width=7, dark=60):
    gray = np.full((400, 300), 160, np.uint8)
    import cv2
    cv2.polylines(gray, [np.int32(points)], False, dark, width)
    tooth = np.zeros(gray.shape, bool)
    tooth[20:380, 50:250] = True
    return gray, tooth


class MeasureTest(unittest.TestCase):
    line = [[150, 50], [150, 330]]

    def test_straight_canal(self):
        m = measure.canal(*film(self.line), self.line, 0.02)
        self.assertEqual((m["length_px"], m["length_mm"], m["curvature"]), (280.0, 5.6, "slight"))

    def test_known_width(self):
        m = measure.canal(*film(self.line), self.line, 0.02)
        for level in ("orifice", "middle", "apical"):
            self.assertAlmostEqual(m["width_px"][level], 7, delta=2)
        self.assertTrue(m["narrow"])  # 7 px in a 200 px root

    def test_no_pixel_size(self):
        m = measure.canal(*film(self.line), self.line, None, crown_px=50)
        self.assertIsNone(m["length_mm"])
        self.assertIsNone(m["working_length_est_mm"])
        self.assertIsNone(m["width_mm"]["middle"])

    def test_faint_line(self):
        m = measure.canal(*film(self.line, dark=156), self.line, 0.02)
        self.assertEqual(m["width_px"], {"orifice": None, "middle": None, "apical": None})
        self.assertIsNone(m["narrow"])

    def test_curved_canal(self):
        pts = [[150, 50], [150, 200], [150 + 150 * np.sin(np.radians(30)), 200 + 150 * np.cos(np.radians(30))]]
        m = measure.canal(*film(pts), pts, 0.02)
        self.assertAlmostEqual(m["schneider_deg"], 30, delta=5)

    def test_curve_words(self):
        self.assertEqual([measure.curve_word(a) for a in (9, 25, 31)], ["slight", "moderate", "high"])

    def test_working_length_margin_once(self):
        traced = {"canals": [{"root": "single", "length_px": 280.0, "working_length_est_mm": 6.1}]}  # (280+50)*.02 - .5
        crown = measure.crown_px(traced, 0.02)
        self.assertEqual(crown, {"single": 50.0})
        m = measure.canal(*film(self.line), self.line, 0.02, crown_px=crown["single"])
        self.assertEqual(m["working_length_est_mm"], 6.1)


if __name__ == "__main__":
    unittest.main()
