"""Export files of one run. A stand-in for Reviewer, no models."""
import csv
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import export  # noqa: E402


def review(d):
    gray = np.full((400, 300), 160, np.uint8)
    tooth = np.zeros(gray.shape, bool)
    tooth[20:380, 50:250] = True
    mask = tooth.astype(np.uint8)
    mask[60:340, 140:160] = 7
    canals = [{"id": "C1", "root": "single", "centreline": [[145, 60], [145, 340]]},
              {"id": "C2", "root": "single", "centreline": [[155, 60], [155, 340]]}]
    np.save(os.path.join(d, "mask.npy"), mask)
    return SimpleNamespace(d=d, gray=gray, tooth=tooth, mask=mask, mmpp=0.02, crown_px={},
                           result={"canals": canals}, support=lambda p: 0.8, outline_gap=lambda c: 40)


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.d = self.enterContext(tempfile.TemporaryDirectory())
        self.r = review(self.d)
        self.before = open(os.path.join(self.d, "mask.npy"), "rb").read()
        self.files = export.write(self.r, {"C1": ("reviewed", "")})
        self.out = os.path.join(self.d, "export")

    def test_all_files(self):
        self.assertEqual(sorted(self.files), sorted(["tooth_mask.png", "pulp_mask.png", "canal_mask.png",
                                                     "traces.json", "measurements.csv", "measurements.json"]))
        self.assertTrue(all(os.path.getsize(os.path.join(self.out, f)) for f in self.files))

    def test_originals_untouched(self):
        self.assertEqual(open(os.path.join(self.d, "mask.npy"), "rb").read(), self.before)

    def test_index_per_canal(self):
        with Image.open(os.path.join(self.out, "canal_mask.png")) as im:
            a = np.array(im)
        self.assertEqual((a[200, 145], a[200, 155], a[200, 100]), (1, 2, 0))

    def test_status_and_csv_row_per_canal(self):
        with open(os.path.join(self.out, "traces.json"), encoding="utf-8") as f:
            traces = json.load(f)
        self.assertEqual([t["status"] for t in traces], ["reviewed", "unreviewed"])
        with open(os.path.join(self.out, "measurements.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["id"] for r in rows], ["C1", "C2"])
        self.assertEqual(rows[0]["length_mm"], "5.6")


if __name__ == "__main__":
    unittest.main()
