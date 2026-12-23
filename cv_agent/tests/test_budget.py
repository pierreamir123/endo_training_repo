"""Offline timing tests. Pass an existing local case ID for an optional isolated Docker replay."""
import json
import shutil
import sys
import tempfile
import time
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent
import sessions
from llm import ToolArgsChat
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from run_budget import write_plan, Budget, EXPLORE, PLAN_END, TimedReview
from review_checks import findings


class TimingTests(unittest.TestCase):
    def test_open_ended_request_still_has_its_own_timeout(self):
        budget = Budget(open_ended=True)
        future = Mock()
        future.result.side_effect = TimeoutError
        future.done.return_value = False
        with patch("run_budget.time.monotonic", side_effect=[0, 21.9, 21.9, 22]):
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

    def test_plan_correction(self):
        review = SimpleNamespace(budget=Budget(), result={"canals": [{"id": "C1"}], "roots": [{}]},
                                 mask_open=False, pending_mask=False, need_delegate=True, delegated=1,
                                 summary=lambda: "C1", candidates=lambda: [], notes=[], changes=[],
                                 picture=lambda: None, evidence_picture=lambda: None, decision=None)
        model, submit = Mock(), Mock()
        model.invoke.side_effect = [AIMessage("Access only"), AIMessage("Shaping Irrigation Obturation Risks Questions")]
        def accept(data):
            review.decision = data["decision"]
            return "Recorded"
        submit.invoke.side_effect = accept
        self.assertIn("incomplete", write_plan(review, model, "", {}, "", submit, ""))
        model.invoke.assert_not_called()
        self.assertEqual(write_plan(review, model, "", {"job": "C1 kept based on the evidence from the image and 70% support."}, "", submit, ""), "Recorded")
        self.assertEqual(model.invoke.call_count, 2)
        submit.invoke.assert_called_once()

    def test_truncated_plan_never_submitted(self):
        review = SimpleNamespace(budget=Budget(), result={"canals": [{"id": "C1"}], "roots": [{}]},
                                 mask_open=False, pending_mask=False, need_delegate=False, delegated=0,
                                 summary=lambda: "C1", candidates=lambda: [], notes=[], changes=[],
                                 picture=lambda: None, evidence_picture=lambda: None, decision=None)
        truncated = AIMessage("Shaping Irrigation Obturation Risks Questions", response_metadata={"finish_reason": "length"})
        model, submit = Mock(), Mock()
        model.invoke.return_value = truncated
        self.assertIn("truncated", write_plan(review, model, "", {}, "", submit, ""))
        self.assertEqual(model.invoke.call_count, 2)
        submit.invoke.assert_not_called()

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


def offline_case(cid):
    """Replay local inputs, never call a hosted model and never write to case history."""
    source = sessions.current(sessions.resolve(agent.CASES, cid))
    model = ToolArgsChat(model="offline", api_key="offline", base_url="http://127.0.0.1:1", max_retries=0)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("image.png", "mask.npy", "tooth.npy", "roi.json"):
            shutil.copy2(source / name, Path(tmp) / name)
        turns = []

        def script(self, messages, **kwargs):
            tools = [x["function"]["name"] for x in kwargs.get("tools", []) if "function" in x]
            if not tools and "locate" not in turns:
                turns.append("locate")
                r = sessions.read(Path(tmp) / "result.json")
                tips = [{"root": x["root"], "tip": list(map(round, next(c for c in r["canals"] if c["root"] == x["root"])["centreline"][-1])),
                         "evidence": "offline fixture"} for x in r["roots"]]
                msg = AIMessage(json.dumps({"roots": tips}))
            elif not tools and "mask" not in turns:
                turns.append("mask")
                r = sessions.read(Path(tmp) / "result.json")
                checks = [{"root": x["root"], "action": "keep", "reason": "offline fixture"} for x in r["roots"]]
                msg = AIMessage(json.dumps({"roots": checks}))
            elif not tools:
                turns.append("plan")
                result = sessions.read(Path(tmp) / "result.json")
                ids = [x["id"] for x in result["canals"]]
                ids += [f"R{i+1}" for i in range(len(result["hidden_search"]["rejected"]))]
                msg = AIMessage("OFFLINE TEST ONLY. " + " ".join(ids) +
                                " outline. Operation plan. Access. Working length. Shaping. Irrigation. Obturation. Risks. Questions.")
            elif "task" not in tools:
                turns.append("engineer")
                msg = AIMessage("\n".join(c["id"] + " kept based on visible outline evidence. Test only."
                                         for c in sessions.read(Path(tmp) / "result.json")["canals"]))
            else:
                msg = AIMessage("Done")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        start = time.monotonic()
        with patch.object(agent, "classify", return_value=(None, "offline")), patch.object(agent, "claude_model", return_value=None), \
                patch.object(agent, "nvidia_model", return_value=None), patch.object(agent, "openrouter_model", return_value=model), \
                patch.object(ToolArgsChat, "_generate", script):
            for event in agent.run_case(tmp):
                if event.get("title") in ("warning", "Incomplete review"):
                    print(event["body"][:300])
        print("Offline stages", turns, "seconds", round(time.monotonic() - start, 1))
        assert turns.count("engineer") == 2 and turns[-1] == "plan"
        assert sessions.read(Path(tmp) / "result.json")["review_status"] == "reviewed"


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        offline_case(sys.argv[1])
    else:
        unittest.main()
