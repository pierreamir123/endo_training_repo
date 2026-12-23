"""Mask fusion: DenPAR tooth outlines, PRNet pulp and other classes. Synthetic arrays, no models."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from masks.fuse import fuse  # noqa: E402


def box(x0, y0, x1, y1, shape=(400, 600)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def split(mask):  # stand-in for trace.tooth_instances
    return np.isin(mask, (1, 3, 4, 6, 7)).astype(np.int32)


class FuseTest(unittest.TestCase):
    def prnet(self):
        m = np.zeros((400, 600), np.uint8)
        m[50:350, 50:150] = 1
        m[100:300, 90:110] = 7  # pulp
        return m

    def test_outside_spill_removed(self):
        m = self.prnet()
        m[300:340, 150:400] = 1  # bleed into bone, attached to the tooth
        mask, teeth, _ = fuse(m, [(box(50, 50, 150, 350), 0.9)], split)
        self.assertEqual(mask[320, 300], 0)
        self.assertEqual(teeth.max(), 1)

    def test_pulp_kept_past_clipped_outline(self):
        mask, teeth, _ = fuse(self.prnet(), [(box(50, 50, 150, 250), 0.9)], split)
        self.assertEqual(mask[290, 100], 7)
        self.assertEqual(teeth[290, 100], 1)

    def test_missed_tooth_with_pulp_kept(self):
        m = self.prnet()
        m[50:350, 300:400] = 1
        m[100:300, 340:360] = 7
        mask, teeth, info = fuse(m, [(box(50, 50, 150, 350), 0.9)], split)
        self.assertEqual(teeth.max(), 2)
        self.assertEqual(info[2]["source"], "prnet")
        self.assertEqual(mask[200, 350], 7)

    def test_uncovered_blob_without_pulp_dropped(self):
        m = self.prnet()
        m[50:350, 300:400] = 1
        mask, teeth, _ = fuse(m, [(box(50, 50, 150, 350), 0.9)], split)
        self.assertEqual(teeth.max(), 1)
        self.assertEqual(mask[200, 350], 0)

    def test_inside_outline_bone_becomes_dentin_and_other_classes_stay(self):
        m = self.prnet()
        m[60:80, 60:80] = 2
        m[5:20, 500:520] = 5
        mask, _, _ = fuse(m, [(box(50, 50, 150, 350), 0.9)], split)
        self.assertEqual(mask[70, 70], 1)
        self.assertEqual(mask[10, 510], 5)

    def test_stray_blob_of_an_instance_dropped(self):
        m = self.prnet()
        m[360:380, 400:440] = 2
        loose = box(50, 50, 150, 350) | box(400, 360, 440, 380)
        mask, teeth, _ = fuse(m, [(loose, 0.9)], split)
        self.assertEqual((teeth[370, 420], mask[370, 420]), (0, 2))

    def test_no_instances_is_prnet(self):
        m = self.prnet()
        mask, teeth, info = fuse(m, [], split)
        np.testing.assert_array_equal(mask, m)
        self.assertEqual(info[1]["source"], "prnet")

    def test_overlap_higher_score_wins(self):
        _, teeth, info = fuse(self.prnet(), [(box(50, 50, 150, 350), 0.5), (box(120, 50, 220, 350), 0.9)], split)
        self.assertEqual(teeth[200, 130], teeth[200, 200])
        self.assertNotEqual(teeth[200, 130], teeth[200, 60])
        self.assertTrue(info[int(teeth[200, 200])]["check"])  # a tooth PRNet does not see


if __name__ == "__main__":
    unittest.main()
