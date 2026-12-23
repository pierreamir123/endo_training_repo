"""Per-root hand-ins and code-enforced gates (plan/02-workflow.md). No models."""
import copy
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import measure  # noqa: E402
from tracing.review import Reviewer, _kinks, _smooth  # noqa: E402
from tracing.states import Board  # noqa: E402

PATH = [[150, 60], [165, 190], [150, 340]]


def reviewer(roots=(1,)):
    d = tempfile.mkdtemp()
    img = np.full((400, 300), 160, np.uint8)
    cv2.polylines(img, [np.array(PATH, np.int32)], False, 90, 7)
    cv2.imwrite(os.path.join(d, "image.png"), img)
    tooth = np.zeros(img.shape, np.uint8)
    tooth[30:370, 80:230] = 1
    np.save(os.path.join(d, "mask.npy"), tooth)
    np.save(os.path.join(d, "tooth.npy"), tooth)
    with open(os.path.join(d, "roi.json"), "w") as f:
        json.dump({"mm_per_px": 0.02}, f)
    return Reviewer(d, {"canals": [], "roots": [{"root": n, "name": f"root {n}"} for n in roots],
                        "axis": {"crown_xy": [150, 30], "apex_xy": [150, 370]}})


def to_trace(board):
    for root in board.roots:
        board.record_mask(root)
        board.record_mask_review(root, "accept")


class BoardTest(unittest.TestCase):
    def test_trace_refused_before_masks_done(self):
        r = reviewer()
        r.board = Board([1])
        out = r.guarded(("set", "C1"), lambda: r.set_trace("C1", 1, PATH, "x"), "C1")
        self.assertTrue(out.startswith("Rejected"), out)
        to_trace(r.board)
        out = r.guarded(("set", "C1", 2), lambda: r.set_trace("C1", 1, PATH, "x"), "C1")
        self.assertFalse(out.startswith("Rejected"), out)

    def test_outline_stage_off_starts_at_the_engineer(self):
        board = Board([1, 2], outline=False)
        self.assertEqual(board.state, {1: "engineer", 2: "engineer"})
        self.assertIsNone(board.refuse("set", "C1", 1, 1))
        self.assertTrue(board.refuse("mask").startswith("Rejected"))

    def test_out_of_turn_refused(self):
        b = Board([1])
        self.assertTrue(b.record_report(1, []).startswith("Rejected"))
        self.assertTrue(b.record_mask_review(1, "accept").startswith("Rejected"))
        self.assertEqual(b.state[1], "mask")

    def test_stops_at_round_three(self):
        b = Board([1])
        for _ in range(3):
            b.record_mask(1)
            b.record_mask_review(1, "redo", "tip short")
        self.assertEqual(b.state[1], "engineer")
        for _ in range(3):
            b.record_report(1, [("C1", "drawn", "dark line")])
            b.record_review(1, [("C1", "redo", "stops short")])
        self.assertEqual(b.state[1], "anatomy")
        b.record_anatomy(1, [("C1", "accept", "")])
        self.assertIsNone(b.done_blocker())
        self.assertEqual(b.status()["C1"], ("flagged", "stops short"))

    def test_accepted_canal_is_reviewed_and_blocker_names_open_roots(self):
        b = Board([1, 2])
        to_trace(b)
        b.record_report(1, [("C1", "drawn", "x")])
        b.record_review(1, [("C1", "accept", "")])
        b.record_anatomy(1, [("C1", "accept", "")])
        self.assertIn("root 2", b.done_blocker())
        self.assertEqual(b.status()["C1"][0], "reviewed")

    def test_other_root_refused(self):
        r = reviewer((1, 2))
        r.board = Board([1, 2])
        to_trace(r.board)
        r.acting = 2
        out = r.guarded(("set", "C1"), lambda: r.set_trace("C1", 1, PATH, "x"), "C1", root=1)
        self.assertIn("root 1", out)
        self.assertEqual(r.result["canals"], [])

    def test_worse_redo_restored(self):
        r = reviewer()
        r.set_trace("C1", 1, PATH, "x")
        good = copy.deepcopy(r.result["canals"])
        r.board = Board([1])
        to_trace(r.board)
        r.board.record_report(1, [("C1", "drawn", "x")])
        r.board.record_review(1, [("C1", "redo", "check the middle")])
        out = r.guarded(("set", "C1"), lambda: r.set_trace("C1", 1, [[105, 60], [105, 340]], "moved", snap=False), "C1", root=1)
        self.assertTrue(out.startswith("Rejected"), out)
        self.assertEqual(r.result["canals"], good)

    def test_only_redo_canals_editable(self):
        r = reviewer()
        r.set_trace("C1", 1, PATH, "x")
        r.board = Board([1])
        to_trace(r.board)
        r.board.record_report(1, [("C1", "drawn", "x"), ("C2", "drawn", "y")])
        r.board.record_review(1, [("C1", "accept", ""), ("C2", "redo", "wrong")])
        out = r.guarded(("del", "C1"), lambda: r.delete_trace("C1", "x"), "C1")
        self.assertTrue(out.startswith("Rejected"), out)


class RedrawTest(unittest.TestCase):
    def test_snap_jitter_is_smoothed_away(self):
        y = np.arange(0, 400.0)
        jagged = np.c_[150 + 14 * np.sign(np.sin(y / 14)), y]
        self.assertGreaterEqual(_kinks(jagged), 3)
        smooth = _smooth(jagged)
        self.assertLess(_kinks(smooth), 3)
        np.testing.assert_array_equal(smooth[[0, -1]], jagged[[0, -1]])

    def misplaced(self):
        r = reviewer()
        r.set_trace("C1", 1, PATH, "x")
        r.result["canals"][0]["centreline"] = [[205, y] for y in range(60, 341, 20)]
        return r

    def test_better_line_may_move_far_from_a_wrong_one(self):
        self.assertTrue(self.misplaced().set_trace("C1", 1, PATH, "the real line").startswith("C1 drawn"))

    def test_refusals_count_per_canal_and_round(self):
        r = reviewer()
        r.board = Board([1], outline=False)
        bad = lambda cid, n: r.guarded(("set", cid, n), lambda: "Rejected: no", cid, 1)  # noqa: E731
        for n in range(3):
            bad("C1", n)
        self.assertIn("closed", bad("C1", 9))
        self.assertEqual(r.closed(), {"C1"})
        self.assertEqual(bad("C2", 1), "Rejected: no")
        r.board.record_report(1, [("C1", "kept", "x")], r.closed())
        r.board.record_review(1, [("C1", "redo", "wrong")])
        self.assertEqual(r.closed(), set())
        self.assertEqual(bad("C1", 10), "Rejected: no")

    def test_new_canal_allowed_in_a_redo_round(self):
        b = Board([1], outline=False)
        b.record_report(1, [("C1", "kept", "x"), ("C2", "kept", "x")])
        b.record_review(1, [("C1", "redo", "follows C2"), ("C2", "accept", "")])
        self.assertIsNone(b.refuse("set", "C3", 1, 1))
        self.assertIn("only C1", b.refuse("set", "C2", 1, 1))

    def test_closed_redo_ends_the_loop_flagged(self):
        b = Board([1], outline=False)
        b.record_report(1, [("C1", "kept", "x")])
        b.record_review(1, [("C1", "redo", "wrong path")])
        b.record_report(1, [("C1", "could not redraw", "x")], {"C1"})
        self.assertEqual(b.state[1], "anatomy")
        b.record_anatomy(1, [("C1", "redo", "wrong path")])
        self.assertIsNone(b.done_blocker())
        self.assertEqual(b.status()["C1"][0], "flagged")

    def test_line_hugging_the_root_wall_is_refused(self):
        r = reviewer()
        r.g[60:341, 90:97] = 0  # a dark line 10-16 px inside the wall for 60% of the path, then the middle
        path = [[94, 60], [94, 220], [150, 260], [150, 340]]
        self.assertIn("outer edge", r.set_trace("C1", 1, path, "wall", snap=False))

    def test_same_ends_say_how_far_apart_the_paths_run(self):
        r = reviewer()
        r.result["canals"] = [{"id": "C1", "root": 1, "centreline": [[150, 60], [150, 200], [150, 340]]},
                              {"id": "C2", "root": 1, "centreline": [[150, 60], [190, 200], [150, 340]]},
                              {"id": "C3", "root": 1, "centreline": [[151, 60], [151, 200], [151, 340]]}]
        twins = r.twins(r.result["canals"][0])
        self.assertIn("38 px apart", twins["C2"])  # nearest distance to a slanted path
        self.assertIn("not a duplicate", twins["C2"])
        self.assertIn("same path", twins["C3"])

    def test_one_length_everywhere(self):
        r = reviewer()
        r.set_trace("C1", 1, PATH, "x")
        self.assertAlmostEqual(r.result["canals"][0]["length_px"], measure.tooth(r)[0]["length_px"], delta=0.2)


class MaskGateTest(unittest.TestCase):
    square = staticmethod(lambda x, y, s: [[x, y], [x + s, y], [x + s, y + s], [x, y + s]])

    def test_mask_edit_outside_tooth_refused(self):
        r = reviewer()
        r.mask[0:10, 0:10] = 1
        self.assertTrue(r.edit_mask("erase", "tooth", self.square(285, 385, 10), "x").startswith("Rejected"))

    def test_total_mask_change_limit(self):
        r = reviewer()  # tooth 340 x 150 = 51000 px, 10% = 5100
        r.staging = True
        self.assertIn("px changed", r.edit_mask("erase", "tooth", self.square(80, 30, 60), "x"))
        out = r.edit_mask("erase", "tooth", self.square(170, 30, 59), "x")
        self.assertIn("10%", out)

    def test_failed_retrace_restores(self):
        r = reviewer()
        r.staging, r.quick = True, "trace"

        class Box:
            def upload_files(self, files):
                return []

            def execute(self, cmd):
                return type("R", (), {"exit_code": 1})()

        r.sb = Box()
        before = r.tooth.copy()
        r.edit_mask("erase", "tooth", self.square(80, 30, 40), "x")
        self.assertTrue(r.retrace().startswith("Rejected"))
        np.testing.assert_array_equal(r.tooth, before)
        self.assertFalse(r.pending_mask)
        self.assertEqual(r.mask_changed, 0)


if __name__ == "__main__":
    unittest.main()
