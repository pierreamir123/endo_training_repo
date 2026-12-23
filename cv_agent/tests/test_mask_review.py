"""Regression checks for staged corrections and per-edit replay. No models, Docker or patient files."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openai import LengthFinishReasonError

from masks import mask_review
from masks import mask_code
from tracing.review import Reviewer
from team.run_budget import Budget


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

    def test_tooth_erase_preserves_pulp(self):
        self.r.mask[100:105, 100:105] = 7
        before = self.r.mask == 7
        result = self.r.edit_mask("erase", "tooth", [[98, 98], [107, 98], [107, 107], [98, 107]], "test")
        self.assertFalse(result.startswith("Rejected"), result)
        np.testing.assert_array_equal(self.r.mask == 7, before)

    def test_sandbox_failure_is_sent_back_for_code_repair(self):
        model = Mock()
        model.invoke.side_effect = [
            Mock(text="def refine(gray, mask, flood, tip):\n    return mask"),
            Mock(text="def refine(gray, mask, flood, tip):\n    return flood"),
        ]
        candidate = np.zeros_like(self.r.tooth)
        candidate[240:245, 90:110] = True
        inputs = {1: [0, 0, 200, 300]}
        landmarks = {1: {"tip": (100, 244), "gap": 6}}
        with patch("masks.mask_code.execute", side_effect=[ValueError("OpenCV error: src.type() == CV_8UC1"), {1: candidate}]) as execute, \
             patch("masks.mask_code.validate", return_value=candidate), patch("masks.mask_evidence.apex_crop", return_value=None), \
             patch("masks.mask_flood.preview", return_value=("/preview", "image")):
            stream = mask_code.propose(self.r, model, inputs, landmarks, {}, [1])
            events = []
            while True:
                try:
                    events.append(next(stream))
                except StopIteration as done:
                    proposals = done.value
                    break
        self.assertEqual(execute.call_count, 2)
        self.assertIn(1, proposals)
        self.assertTrue(any("single-channel uint8" in str(e.get("body")) for e in events))
        second_prompt = model.invoke.call_args_list[1].args[0][0].content[0]["text"]
        self.assertIn("single-channel uint8", second_prompt)
        self.assertIn("Revise this code", second_prompt)

    def test_sandbox_reports_opencv_failure(self):
        sandbox = Mock()
        sandbox.upload_files.return_value = []
        sandbox.execute.return_value = Mock(exit_code=1, output="Traceback\ncv2.error: OpenCV(5) /path/file.cpp: error: (-215) src.type() == CV_8UC1")
        image = np.zeros((20, 20), np.uint8)
        with patch("masks.mask_code.DockerSandbox", return_value=sandbox):
            with self.assertRaisesRegex(ValueError, "CV_8UC1"):
                mask_code.execute("def refine(*args): pass", {"r": (image, image, image, (1, 1))}, 30)
        sandbox.close.assert_called_once()

    def test_failed_medsam_and_code_continue_to_review(self):
        self.r.code_refinement = True
        model = Mock()
        model.invoke.side_effect = [
            Mock(text=json.dumps({"roots": [{"root": 1, "tip": [100, 267], "evidence": "visible outline"}]})),
            *[Mock(text=json.dumps({"roots": [{"root": 1, "action": "uncertain", "reason": "Unclear outline"}]})) for _ in range(8)],
        ]
        def fail_code(*args, **kwargs):
            raise RuntimeError("test failure")
            yield
        with patch("masks.medsam.available", return_value=True), patch("masks.medsam.predict", side_effect=RuntimeError("test")), \
             patch("masks.mask_code.propose", side_effect=fail_code), patch("masks.mask_search.search", return_value=(None, "no candidate")):
            events = list(mask_review.run(self.r, model))
        titles = [e.get("title") for e in events]
        self.assertIn("MedSAM unavailable", titles)
        self.assertIn("Code refinement unavailable", titles)
        self.assertIn("Continuing outline review", titles)
        self.assertIn("Reinspecting outline", titles)
        self.assertEqual(self.r.result["mask_review"]["status"], "unresolved")
        np.testing.assert_array_equal(self.r.mask, self.initial)
        self.sb.execute.assert_not_called()

    def test_retry_can_correct_outline_after_medsam_failure(self):
        self.r.code_refinement = True
        model = Mock()
        model.invoke.return_value.text = json.dumps({"roots": [{"root": 1, "tip": [100, 250], "evidence": "visible outline"}]})
        self.r.mask[120:125, 100:105] = 7
        pulp_before = self.r.mask == 7
        attempts = iter([
            [mask_review.Check(root=1, action="uncertain", reason="Need another look")],
            [mask_review.Check(root=1, action="add", label="tooth", polygon=[[75, 230], [125, 230], [125, 252], [75, 252]], reason="Visible boundary")],
        ])
        def assess(*args, **kwargs):
            if False:
                yield
            return next(attempts)
        def unchanged(*args, **kwargs):
            if False:
                yield
            return args[-1]
        def no_candidate(*args, **kwargs):
            if False:
                yield
            return {}
        def keep_reconsidered(review, model, boxes, landmarks, sheets, checks, floods, refined):
            if False:
                yield
            return checks
        with patch("masks.medsam.available", return_value=True), patch("masks.medsam.predict", side_effect=RuntimeError("test")), \
             patch("masks.mask_code.propose", side_effect=no_candidate), patch("masks.mask_review.assess", side_effect=assess), \
             patch("masks.mask_review.reconsider", side_effect=keep_reconsidered), patch("masks.mask_review.revise_unresolved", side_effect=unchanged), \
             patch("masks.mask_review.automatic_search", side_effect=unchanged):
            events = list(mask_review.run(self.r, model))
        self.assertIn("Reinspecting outline", [e.get("title") for e in events])
        self.assertEqual(self.r.result["mask_review"]["status"], "corrected", events)
        self.assertFalse(self.r.mask_open)
        self.sb.execute.assert_called_once()
        np.testing.assert_array_equal(self.r.mask == 7, pulp_before)

    def run_check(self, landmark=(100, 238), **proposal):
        model = Mock()
        model.invoke.return_value.text = json.dumps({"roots": [{"reason": "Test only", "root": 1, **proposal}]})
        decision = model.invoke.return_value
        first = Mock(text=json.dumps({"roots": [{"root": 1, "tip": landmark, "evidence": "film-only test"}]}))
        model.invoke.side_effect = [first, decision, decision]
        events = list(mask_review.run(self.r, model))
        return next(e["review"] for e in reversed(events) if e["type"] == "mask_review")

    def test_localization_timeout_then_recovery(self):
        model = Mock(model_name="deepseek/deepseek-v4.1-flash-1017")
        model.invoke.side_effect = [
            TimeoutError(),
            Mock(text='{"roots":[{"root":1,"tip":[100,238],"evidence":"Test margins"}]}'),
            Mock(text='{"roots":[{"root":1,"action":"keep","reason":"Test only"}]}'),
        ]
        events = list(mask_review.run(self.r, model))
        messages = [e["review"]["message"] for e in events if e["type"] == "mask_review"
                    and e["review"]["status"] == "checking"]
        self.assertIn("Attempt 1 timed out", messages[1])
        self.assertIn("Mask comparison", messages[2])
        self.assertEqual(events[-2]["review"]["status"], "unchanged")
        self.assertEqual(model.invoke.call_args_list[0].kwargs["timeout"], 26)

    def test_truncated_model_response_is_retried(self):
        model = Mock()
        completion = Mock(usage=None)
        model.invoke.side_effect = [
            LengthFinishReasonError(completion=completion),
            Mock(text='{"roots":[{"root":1,"tip":[100,238],"evidence":"visible outline"}]}'),
            Mock(text='{"roots":[{"root":1,"action":"keep","reason":"Outline follows margins"}]}'),
        ]
        events = list(mask_review.run(self.r, model))
        self.assertEqual(events[-2]["review"]["status"], "unchanged")
        self.assertEqual(model.invoke.call_count, 3)

    def test_localization_splits_roots_after_length_failures(self):
        self.r.budget = Budget(open_ended=True)
        model = Mock(model_name="deepseek/deepseek-v4.1-flash-1017")
        completion = Mock(usage=None)
        model.invoke.side_effect = [
            LengthFinishReasonError(completion=completion), LengthFinishReasonError(completion=completion),
            Mock(text='{"roots":[{"root":1,"tip":[90,230],"evidence":"visible margins"}]}'),
            Mock(text='{"roots":[{"root":2,"tip":[110,230],"evidence":"visible margins"}]}'),
        ]
        stream = mask_review.locate(self.r, model, {1: [0, 0, 200, 300], 2: [0, 0, 200, 300]})
        events = []
        while True:
            try:
                events.append(next(stream))
            except StopIteration as done:
                landmarks = done.value
                break
        self.assertEqual(set(landmarks), {1, 2})
        self.assertIn("Localizing roots separately", [e.get("title") for e in events])
        self.assertIsNone(model.invoke.call_args_list[1].kwargs["max_completion_tokens"])
        self.assertEqual(model.invoke.call_args_list[0].kwargs["extra_body"]["reasoning"]["effort"], "medium")

    def test_stop_before_request(self):
        model = Mock()
        stream = mask_review.run(self.r, model)
        next(stream)
        next(stream)
        self.r.budget.stop = lambda: True
        self.assertIn("stopped by user", list(stream)[-1]["text"])
        model.invoke.assert_not_called()
        self.assertTrue(self.r.mask_open)

    def test_timeout_preserves_mask(self):
        model = Mock()
        model.invoke.side_effect = TimeoutError()
        events = list(mask_review.run(self.r, model))
        self.assertEqual(model.invoke.call_count, 2)
        self.assertIn("Root localization failed. Attempt 2 timed out", events[-1]["text"])
        self.assertTrue(self.r.mask_open)
        np.testing.assert_array_equal(self.r.mask, self.initial)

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

    def test_flood_extension(self):
        cv2.ellipse(self.r.gray, (100, 230), (31, 38), 0, 0, 360, 160, -1)
        record = self.run_check(action="flood", landmark=(100, 267))
        self.assertEqual(record["status"], "corrected", record)
        self.assertTrue(self.r.tooth[255, 100])
        self.assertFalse(self.r.tooth[255, 40])
        self.sb.execute.assert_called_once()
        np.testing.assert_array_equal(np.load(self.d / "mask.npy"), self.initial)

    def test_open_hook_is_not_a_valid_extension(self):
        from masks import mask_flood
        tooth = self.initial.astype(bool)
        hook = np.zeros_like(tooth)
        hook[240:270,120:138] = True
        hook[256:270,82:138] = True
        with self.assertRaisesRegex(ValueError, "Hooked"):
            mask_flood.check_shape(tooth, hook)
        cleaned = mask_flood.continuous_extension(tooth, hook, ~tooth, (90,265))
        self.assertFalse(cleaned[262,90])
        self.assertFalse(cleaned[245,90])

    def test_flood_flat_film(self):
        self.r.gray.fill(100)
        record = self.run_check(action="flood", landmark=(100, 267))
        self.assertEqual(record["status"], "unresolved")
        np.testing.assert_array_equal(self.r.mask, self.initial)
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
