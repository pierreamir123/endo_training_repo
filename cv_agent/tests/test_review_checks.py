"""Run with Python alone, without imaging libraries, model keys or patient files."""
import unittest
from types import SimpleNamespace

from tracing.review_checks import findings, plan_blocker

ONE = "C1 kept based on visible outline evidence and continuous ridge."
TWO = "C2 uncertain due to low contrast and a gap near the tip."


class ReviewChecks(unittest.TestCase):
    def setUp(self):
        self.review = SimpleNamespace(result={"canals": [{"id": "C1"}, {"id": "C2"}], "roots": [{}, {}]},
                                      mask_open=False, pending_mask=False, need_delegate=True, delegated=2)

    def test_replayed_job(self):
        reports = {"a": ONE + "\n" + TWO}
        reports["a"] = ONE + "\n" + TWO
        self.assertTrue(plan_blocker(self.review, reports))
        reports["b"] = TWO
        self.assertIsNone(plan_blocker(self.review, reports))

    def test_missing_canal(self):
        for extra in ("C2", "C2 kept", "C2 outline", "C20 kept with evidence", "I will check C2"):
            self.assertIn("C2", plan_blocker(self.review, {"a": ONE, "b": ONE + "\n" + extra}))

    def test_gates(self):
        reports = {"a": ONE, "b": TWO}
        for flag in ("mask_open", "pending_mask"):
            setattr(self.review, flag, True)
            self.assertTrue(plan_blocker(self.review, reports))
            setattr(self.review, flag, False)
        self.review.result["canals"][0]["paired"] = {"verdict": None}
        self.assertIn("Paired", plan_blocker(self.review, reports))

    def test_markdown(self):
        self.assertEqual(set(findings("- **" + ONE + "**\n" + TWO, self.review.result["canals"])), {"C1", "C2"})
