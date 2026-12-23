"""Checks for canal trace scoring."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.trace_metrics import mean_distance, match_canals, score_case, run_cost


class TraceMetricTests(unittest.TestCase):
    def test_identical_line_is_zero(self):
        line = [[0, 0], [0, 50], [0, 100]]
        self.assertAlmostEqual(mean_distance(line, line), 0.0, places=3)

    def test_parallel_offset_is_the_offset(self):
        a = [[0, 0], [0, 100]]
        b = [[5, 0], [5, 100]]
        self.assertAlmostEqual(mean_distance(a, b), 5.0, places=1)

    def test_apex_short_line_is_penalised_both_ways(self):
        full = [[0, 0], [0, 100]]
        short = [[0, 0], [0, 60]]
        self.assertGreater(mean_distance(short, full), 4.0)  # ~4.2: only the missing 40% is off, averaged both ways
        self.assertAlmostEqual(mean_distance(short, full), mean_distance(full, short))

    def test_match_pairs_nearest_and_reports_misses(self):
        agent = {"C1": [[0, 0], [0, 100]], "C2": [[40, 0], [40, 100]]}
        doctor = {"A": [[1, 0], [1, 100]]}
        pairs, missed, extra = match_canals(agent, doctor)
        self.assertEqual(pairs, [("C1", "A")])
        self.assertEqual(missed, [])
        self.assertEqual(extra, ["C2"])

    def test_score_case_counts_canals(self):
        result = {"canals": [{"id": "C1", "centreline": [[0, 0], [0, 100]]}]}
        doctor = {"traces": [{"label": "x", "points": [[2, 0], [2, 100]]},
                             {"label": "y", "points": [[60, 0], [60, 100]]}]}
        s = score_case(result, doctor)
        self.assertEqual((s["n_agent"], s["n_doctor"], s["n_missed"]), (1, 2, 1))
        self.assertAlmostEqual(s["mean_px"], 2.0, places=1)

    def test_run_cost_from_journal_events(self):
        events = [{"type": "step", "at_ms": 1000}, {"type": "call", "at_ms": 3000},
                  {"type": "call", "at_ms": 5000}, {"type": "final", "at_ms": 11000}, {"type": "todos"}]
        self.assertEqual(run_cost(events), {"seconds": 10.0, "calls": 2, "steps": 1})
        self.assertEqual(run_cost([]), {"seconds": 0.0, "calls": 0, "steps": 0})


if __name__ == "__main__":
    unittest.main()
