"""Regression checks for staged corrections and per-edit replay. No models, Docker or patient files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

import mask_review
from review import Reviewer
from run_budget import Budget


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        m = np.zeros((300, 200), np.uint8)
        m[40:240, 60:140] = 1
        np.save(self.d / "mask.npy", m)
        np.save(self.d / "tooth.npy", m)
        cv2.imwrite(str(self.d / "image.png"), m * 160)
        (self.d / "roi.json").write_text("{}")
        result = {"roots": [{"root": 1, "canals": ["C1"]}], "canals": [
            {"id": "C1", "root": 1, "kind": "visible", "centreline": [[100, 50], [100, 230]], "schneider_deg": 0}],
            "axis": {"crown_xy": [100, 40], "apex_xy": [100, 240]}}
        self.sb = Mock()
        self.sb.upload_files.return_value = []
        self.sb.execute.return_value.exit_code = 0
        self.sb.download_files.return_value = [Mock(content=json.dumps(result))]
        self.r = Reviewer(str(self.d), result, self.sb)
        self.r.mask_open = True
        self.r.budget = Budget()
        self.initial = m

    def run_check(self, landmark=(100, 238), **proposal):
        model = Mock()
        model.invoke.return_value.text = json.dumps({"roots": [{"reason": "Test only", "root": 1, **proposal}]})
        decision = model.invoke.return_value
        first = Mock(text=json.dumps({"roots": [{"root": 1, "tip": landmark, "evidence": "film-only test"}]}))
        model.invoke.side_effect = [first, decision, decision]
        events = list(mask_review.run(self.r, model))
        return next(e["review"] for e in reversed(events) if e["type"] == "mask_review")

    def test_keep_and_uncertain(self):
        self.assertEqual(self.run_check(action="uncertain")["status"], "unresolved")
        self.assertTrue(self.r.mask_open)
        self.assertEqual(self.run_check(action="keep")["status"], "unchanged")
        self.assertFalse(self.r.mask_open)
        self.sb.execute.assert_not_called()

    def test_rejected(self):
        self.assertEqual(self.run_check(action="add", polygon=[[0, 0], [20, 0], [20, 20]])["status"], "unresolved")
        self.assertEqual(self.run_check(action="extend", canal="C9", tip=[100, 250])["status"], "unresolved")
        self.assertEqual(self.run_check(action="keep", root=2)["status"], "unresolved")
        self.sb.execute.assert_not_called()

    def test_keep_cannot_override_missing_tip(self):
        record = self.run_check(action="keep", landmark=(100, 271))
        self.assertEqual(record["status"], "unresolved")
        self.assertGreater(record["roots"][0]["gap"], 30)
        self.assertTrue(self.r.mask_open)
        self.sb.execute.assert_not_called()

    def test_rollback(self):
        self.sb.execute.return_value.exit_code = 1
        record = self.run_check(action="add", polygon=[[92, 230], [108, 230], [100, 256]])
        self.assertEqual(record["status"], "unresolved")
        self.assertTrue(self.r.mask_open)
        self.assertTrue(np.array_equal(self.r.mask, self.initial))
        self.assertFalse((self.d / "mask_ai.npy").exists())

    def test_diff_and_snapshot(self):
        record = self.run_check(action="erase", landmark=(100, 229), polygon=[[95, 230], [105, 230], [100, 250]])
        self.assertEqual(record["status"], "corrected", record)
        self.sb.execute.assert_called_once()
        view = self.r.result["mask_view"]
        self.assertGreater(view["removed"], 0)
        self.assertEqual(view["added"], 0)
        self.assertTrue(np.array_equal(np.load(self.d / "mask.npy"), self.initial))
        self.assertFalse(np.array_equal(np.load(self.d / "mask_ai.npy"), self.initial))
        self.r.track_attempts(2)
        for y in [225, 220]:
            self.r.result["canals"][0]["centreline"][-1][1] = y
            self.r._save()
        self.assertEqual([e["n"] for e in self.r.snapshots], [3, 4])
        self.assertEqual(self.r.snapshots[0]["result"]["canals"][0]["centreline"][-1][1], 225)


if __name__ == "__main__":
    unittest.main()
