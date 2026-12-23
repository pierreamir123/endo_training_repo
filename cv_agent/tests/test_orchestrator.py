"""Checks for the bounded coordinator."""
import unittest
from types import SimpleNamespace

from team.orchestrator import Orchestrator, MAX_CODE_RUNS, MAX_STAGNANT_CALLS, MAX_TURNS, RUN_LIMIT
from team.run_budget import Budget, EXPLORE, TimedReview
from app.sessions import Job


class OrchestratorTests(unittest.TestCase):
    def test_repeated_call_and_progress_reset(self):
        orchestrator = Orchestrator()
        call = {"name": "execute", "args": {"command": "inspect"}}
        self.assertIsNone(orchestrator.observe(call))
        self.assertIsNone(orchestrator.observe(call))
        self.assertIn("Repeated", orchestrator.observe(call))
        orchestrator.progress()
        self.assertIsNone(orchestrator.observe(call))

    def test_reading_a_skill_again_is_not_a_loop(self):
        orchestrator = Orchestrator()
        call = {"name": "read_file", "args": {"file_path": "/skills/cv-engineer/SKILL.md"}}
        for _ in range(MAX_STAGNANT_CALLS + 1):
            self.assertIsNone(orchestrator.observe(call, "engineer-root-1"))

    def test_different_calls_cannot_run_forever(self):
        orchestrator = Orchestrator()
        for number in range(MAX_STAGNANT_CALLS - 1):
            self.assertIsNone(orchestrator.observe({"name": "evidence", "args": {"box": number}}))
        self.assertIn(str(MAX_STAGNANT_CALLS), orchestrator.observe({"name": "evidence", "args": {"box": "last"}}))

    def test_budget_and_phase_deadline(self):
        now = [0.0]
        budget = Budget(clock=lambda: now[0], run_limit=RUN_LIMIT, max_turns=MAX_TURNS, max_code_runs=MAX_CODE_RUNS)
        self.assertEqual(budget.left(EXPLORE), 330)
        now[0] = 10
        self.assertEqual(budget.left(budget.within(EXPLORE, 26)), 26)
        self.assertEqual(sum(budget.take_turn() for _ in range(50)), MAX_TURNS)
        self.assertEqual(Job(SimpleNamespace(), "agent").limit, RUN_LIMIT)

    def test_agent_runs_have_no_code_or_turn_cap(self):
        coordinator = Orchestrator()
        self.assertTrue(coordinator.budget.open_ended)
        review = SimpleNamespace(budget=coordinator.budget, decision=None)
        guard = TimedReview(review)
        request = SimpleNamespace(tool_call={"name": "execute", "id": "test", "args": {}})
        for _ in range(MAX_CODE_RUNS + 10):
            self.assertEqual(guard.wrap_tool_call(request, lambda _: "ran"), "ran")
        self.assertEqual(sum(coordinator.budget.take_turn() for _ in range(MAX_TURNS + 10)), MAX_TURNS + 10)

    def test_capped_budget_still_enforces_code_runs(self):
        budget = Budget(max_code_runs=2)
        guard = TimedReview(SimpleNamespace(budget=budget, decision=None))
        request = SimpleNamespace(tool_call={"name": "execute", "id": "test", "args": {}})
        for _ in range(2):
            self.assertEqual(guard.wrap_tool_call(request, lambda _: "ran"), "ran")
        rejected = guard.wrap_tool_call(request, lambda _: self.fail("Code ran past its limit"))
        self.assertIn("limit", rejected.content.lower())


if __name__ == "__main__":
    unittest.main()
