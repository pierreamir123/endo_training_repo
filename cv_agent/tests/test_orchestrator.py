"""Checks for the bounded coordinator and its supervisor."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.messages import AIMessage
from orchestrator import Orchestrator, MAX_CODE_RUNS, MAX_TURNS, RUN_LIMIT
from run_budget import Budget, EXPLORE, TimedReview
from sessions import Job


class OrchestratorTests(unittest.TestCase):
    def test_repeated_call_and_progress_reset(self):
        orchestrator = Orchestrator()
        call = {"name": "execute", "args": {"command": "inspect"}}
        self.assertIsNone(orchestrator.observe(call))
        self.assertIsNone(orchestrator.observe(call))
        self.assertIn("Repeated", orchestrator.observe(call))
        orchestrator.progress()
        self.assertIsNone(orchestrator.observe(call))

    def test_different_calls_cannot_run_forever(self):
        orchestrator = Orchestrator()
        for number in range(17):
            self.assertIsNone(orchestrator.observe({"name": "read_file", "args": {"path": str(number)}}))
        self.assertIn("18", orchestrator.observe({"name": "read_file", "args": {"path": "17"}}))

    def test_budget_and_phase_deadline(self):
        now = [0.0]
        budget = Budget(clock=lambda: now[0], run_limit=RUN_LIMIT, max_turns=MAX_TURNS, max_code_runs=MAX_CODE_RUNS)
        self.assertEqual(budget.left(EXPLORE), 330)
        now[0] = 10
        self.assertEqual(budget.left(budget.within(EXPLORE, 26)), 26)
        self.assertEqual(sum(budget.take_turn() for _ in range(50)), MAX_TURNS)
        self.assertEqual(Job(SimpleNamespace(), "agent").limit, RUN_LIMIT)

    def test_supervisor_decision_and_malformed_fallback(self):
        coordinator = Orchestrator()
        model = Mock()
        model.invoke.return_value = AIMessage('{"action":"stop","reason":"Repeated work"}')
        self.assertEqual(coordinator.supervisor(model, "outline", "test")["action"], "stop")
        model.invoke.return_value = AIMessage('{"action":"approve","reason":"unknown"}')
        self.assertEqual(coordinator.supervisor(model, "outline", "test")["action"], "continue")

    def test_agent_runs_have_no_code_or_turn_cap(self):
        coordinator = Orchestrator()
        self.assertTrue(coordinator.budget.open_ended)
        review = SimpleNamespace(budget=coordinator.budget, decision=None)
        guard = TimedReview(review)
        request = SimpleNamespace(tool_call={"name": "execute", "id": "test"})
        for _ in range(MAX_CODE_RUNS + 10):
            self.assertEqual(guard.wrap_tool_call(request, lambda _: "ran"), "ran")
        self.assertEqual(sum(coordinator.budget.take_turn() for _ in range(MAX_TURNS + 10)), MAX_TURNS + 10)

    def test_capped_budget_still_enforces_code_runs(self):
        budget = Budget(max_code_runs=2)
        guard = TimedReview(SimpleNamespace(budget=budget, decision=None))
        request = SimpleNamespace(tool_call={"name": "execute", "id": "test"})
        for _ in range(2):
            self.assertEqual(guard.wrap_tool_call(request, lambda _: "ran"), "ran")
        rejected = guard.wrap_tool_call(request, lambda _: self.fail("Code ran past its limit"))
        self.assertIn("limit", rejected.content.lower())


if __name__ == "__main__":
    unittest.main()
