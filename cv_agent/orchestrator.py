"""Bounded supervision of review progress, independent of provider behavior."""
import json
from collections import deque

from langchain_core.messages import HumanMessage

from run_budget import Budget, EXPLORE, PLAN_END, background
from model_output import output_problem

RUN_LIMIT = 600
MAX_TURNS = 36
MAX_CODE_RUNS = 24
MAX_STAGNANT_CALLS = 18
MAX_IDENTICAL_CALLS = 3


class Orchestrator:
    def __init__(self, stop=None):
        # no time, turn or code-run cap: the run ends when the agent is done or the dentist presses stop.
        # The repeat / no-progress guards below still stop a stuck loop.
        self.budget = Budget(stop, open_ended=True, run_limit=RUN_LIMIT, max_turns=MAX_TURNS, max_code_runs=MAX_CODE_RUNS)
        self.recent = deque(maxlen=MAX_STAGNANT_CALLS)
        self.stagnant = 0

    def progress(self):
        self.stagnant = 0
        self.recent.clear()

    def observe(self, call):
        """Count calls between accepted edits or reports, including repeated identical requests."""
        name = call.get("name", "")
        if name in ("task", "write_todos"):
            return None
        signature = json.dumps([name, call.get("args", {})], sort_keys=True, default=str)
        self.recent.append(signature)
        self.stagnant += 1
        if sum(s == signature for s in self.recent) >= MAX_IDENTICAL_CALLS:
            return f"Repeated {name} with the same inputs without a verified change."
        if self.stagnant >= MAX_STAGNANT_CALLS:
            return "No accepted edit or usable report after 18 tool calls."
        return None

    def supervisor(self, model, phase, summary):
        """Ask for a brief advisory checkpoint. Budgets and validation remain authoritative."""
        fallback = {"action": "continue", "reason": "Supervisor unavailable; use the normal review checks."}
        deadline = PLAN_END if phase == "plan" else EXPLORE
        if not model or self.budget.stop() or self.budget.left(deadline) < 15:
            return fallback
        prompt = ("You coordinate the workers in an image-review workflow. Decide whether they should "
                  "continue or stop based only on the supplied workflow status. Return only JSON with "
                  "action set to continue or stop and a brief reason. Do not infer image findings, "
                  "give clinical advice, change budgets, or approve a result. Phase: " + phase + ". Status: " + summary[:1200])
        try:
            options = {}
            if getattr(model, "model_name", "") == "deepseek/deepseek-v4.1-flash-1017":
                options = {"extra_body": {"reasoning": {"effort": "medium"}},
                           "response_format": {"type": "json_object"}}
            reply = self.budget.wait(background(lambda: model.invoke([HumanMessage(content=prompt)], **options)), deadline, timeout=60)
            if not output_problem(reply):
                data = json.loads(reply.text.strip())
                if isinstance(data, dict) and data.get("action") in ("continue", "stop") and isinstance(data.get("reason"), str):
                    return {"action": data["action"], "reason": data["reason"][:400]}
        except Exception:
            pass
        return fallback
