"""Offline timing tests. Pass an existing local case ID for an optional isolated Docker replay."""
import json
import sys
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from team import agent
from app import sessions
from langchain_core.messages import AIMessage, ToolMessage
from team.run_budget import Budget, EXPLORE, PLAN_END, TimedReview
from tracing.review_checks import findings


class TimingTests(unittest.TestCase):
    def test_open_ended_request_still_has_its_own_timeout(self):
        budget = Budget(open_ended=True)
        future = Mock()
        future.result.side_effect = TimeoutError
        future.done.return_value = False
        with patch("team.run_budget.time.monotonic", side_effect=[0, 21.9, 21.9, 22]):
            with self.assertRaises(TimeoutError):
                budget.wait(future, 22, timeout=22)
        self.assertAlmostEqual(future.result.call_args.kwargs["timeout"], 0.1)

    def test_code_must_draw(self):
        review = SimpleNamespace(budget=Budget(open_ended=True), decision=None)
        mw, ran = TimedReview(review, engineer=True), []
        def call(cmd):
            req = SimpleNamespace(tool_call={"name": "execute", "id": "1", "args": {"command": cmd}})
            return mw.wrap_tool_call(req, lambda r: ran.append(cmd) or ToolMessage(content="ok", tool_call_id="1"))
        self.assertIn("cvout.emit", call("python -c 'print(1)'").content)
        self.assertEqual(call("python -c 'import cvout; cvout.emit(\"t\")'").content, "ok")
        self.assertEqual(call("ls /case").content, "ok")
        self.assertEqual(len(ran), 2)

    def test_engineering_result_status(self):
        review = SimpleNamespace(calls=1, BUDGET=18, result={"canals": [{"id": "C1"}]})
        line = "C1 kept based on continuous ridge and outline evidence."
        for status, expected in [("success", "ok"), ("error", "rejected")]:
            message = ToolMessage(content=[{"type": "text", "text": line}], name="task",
                                  status=status, tool_call_id="root-job-1")
            self.assertEqual(agent.activity(message, review, [])[0]["status"], expected)

    def test_reserved_plan_time(self):
        now = [0]
        budget = Budget(clock=lambda: now[0])
        now[0] = EXPLORE
        self.assertFalse(budget.take_turn())
        self.assertEqual(budget.left(PLAN_END), 120)
        with self.assertRaises(TimeoutError):
            budget.wait(Future(), EXPLORE)
        guard = TimedReview(SimpleNamespace(budget=budget, decision=None))
        self.assertFalse(guard.wrap_model_call(None, lambda _: self.fail()).result[0].tool_calls)

    def test_stalled_worker(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "case" / "runs" / "case-deadbeef1234"
            folder.mkdir(parents=True)
            job = sessions.Job(folder, "agent")
            job.deadline = time.monotonic() + .15

            def stuck(stop):
                yield {"type": "step"}
                stop.wait(3)
                yield {"type": "final"}

            started = time.monotonic()
            job.work(stuck)
            self.assertLess(time.monotonic() - started, 1)
            self.assertTrue(job.stop.is_set())
            self.assertEqual([json.loads(x)["type"] for x in job.lines], ["step", "error"])

    def test_report(self):
        canals = [{"id": "C1"}]
        self.assertFalse(findings("I'll start by reading the relevant skills and looking at the assigned root.", canals))
        self.assertFalse(findings("C10 kept based on the evidence from the image and 70% support.", canals))
        self.assertTrue(findings("C1 kept based on the evidence from the image and 70% support.", canals))

    def test_progress_driven_agent(self):
        now = [0]
        budget = Budget(clock=lambda: now[0], open_ended=True)
        now[0] = 901
        self.assertTrue(all(budget.take_turn() for _ in range(30)))
        ready = Future()
        ready.set_result("completed")
        self.assertEqual(budget.wait(ready, EXPLORE), "completed")
        budget.stop = lambda: True
        self.assertFalse(budget.take_turn())
        with self.assertRaises(TimeoutError):
            budget.wait(Future(), EXPLORE)

    def test_shared_limits(self):
        budget = Budget()
        self.assertEqual(sum(budget.take_turn() for _ in range(50)), 17)


if __name__ == "__main__":
    unittest.main()
