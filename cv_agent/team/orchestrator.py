"""Loop guards for a review run, plain code, independent of provider behavior."""
import json
from collections import deque

from team.run_budget import Budget

RUN_LIMIT = 600
MAX_TURNS = 36
MAX_CODE_RUNS = 24
MAX_STAGNANT_CALLS = 60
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

    def observe(self, call, who=None):
        """Count calls between accepted edits or reports, including repeated identical requests."""
        name = call.get("name", "")
        if name in ("task", "write_todos", "case_status", "look", "read_file", "ls", "glob", "grep"):  # repeats are normal in a team
            return None
        signature = json.dumps([who, name, call.get("args", {})], sort_keys=True, default=str)
        self.recent.append(signature)
        self.stagnant += 1
        if sum(s == signature for s in self.recent) >= MAX_IDENTICAL_CALLS:
            return f"Repeated {name} with the same inputs without a verified change."
        if self.stagnant >= MAX_STAGNANT_CALLS:
            return f"No accepted edit or usable report after {MAX_STAGNANT_CALLS} tool calls."
        return None
