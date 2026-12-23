"""Cooperative cancellation and optional phase deadlines for bounded runs."""
import contextvars
import threading
import time
from concurrent.futures import Future

from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from tracing.review_checks import EXHAUSTED

LIMIT = 300
ENGINEER_TURNS = 10
DRAWS = ("cvout.emit", "cvout.insights", "lab.save", "/skills/canal-trace/trace.py")  # scripts whose output the UI shows
NEED_EMIT = ("Not run: every Python script must end with cvout.emit so the dentist sees the result on the X-ray. "
             "Send it like this (execute runs a shell; the heredoc runs Python):\n"
             "python3 - <<'EOF'\n"
             'import sys; sys.path.insert(0, "/skills/cv-engineer"); import cvout\n'
             "gray, tooth, result = cvout.load()\n"
             "...your measurement...\n"
             'cvout.emit("what it measures", lines={"name": [[x, y], ...]}, points={"name": [x, y]}, note="what it shows", image=None)  # image=: your own picture (array), e.g. an enhanced crop\n'
             "EOF\n"
             "(full-image pixels; the points/lines where you measured or what you found). (cvout.insights(box) or lab.save(...) also count.)")
EXPLORE = 165
PLAN_END = 285


def background(fn):
    # Only use for independent inference. A late reply must never execute edits.
    future = Future()
    context = contextvars.copy_context()

    def worker():
        try:
            future.set_result(context.run(fn))
        except BaseException as error:
            future.set_exception(error)

    threading.Thread(target=worker, daemon=True).start()
    return future


class Budget:
    def __init__(self, stop=None, clock=time.monotonic, *, open_ended=False, run_limit=LIMIT,
                 max_turns=17, max_code_runs=5):
        self.open_ended = open_ended
        self.clock = clock
        self.start = clock()
        self.stop = stop or (lambda: False)
        self.lock = threading.Lock()
        self.turns = 0
        self.code_runs = 0
        self.run_limit = run_limit
        self.max_turns = max_turns
        self.max_code_runs = max_code_runs

    def left(self, phase):
        if self.open_ended:
            return float("inf")
        return max(0, self.start + phase * self.run_limit / LIMIT - self.clock())

    def within(self, phase, seconds):
        """A phase deadline no more than seconds from now, in phase units."""
        if self.open_ended:
            return phase
        scale = self.run_limit / LIMIT
        return phase - max(0, self.left(phase) - seconds) / scale

    def wait(self, future, phase, *, timeout=125):
        # Bound a stalled request independently of total elapsed run time.
        until = time.monotonic() + timeout
        while not self.stop() and self.left(phase) > 0 and time.monotonic() < until:
            try:
                return future.result(timeout=max(0, min(0.25, self.left(phase), until - time.monotonic())))
            except TimeoutError:
                if future.done():
                    return future.result()
        raise TimeoutError("Stage budget reached or stop requested")

    def take_turn(self):
        with self.lock:
            if self.stop() or self.left(EXPLORE) < 3 or (not self.open_ended and self.turns >= self.max_turns):
                return False
            self.turns += 1
            return True


class TimedReview(AgentMiddleware):
    """Bound model latency inside retry middleware. Tool execution stays on the graph thread."""
    def __init__(self, review, engineer=False):
        self.review = review
        self.engineer = engineer

    def wrap_model_call(self, request, handler):
        budget = self.review.budget
        if self.engineer:
            # Each engineer graph has its own messages, while its middleware instance is shared.
            turns = sum(isinstance(m, AIMessage) for m in request.messages)
            recent = [str([(t["name"], t["args"]) for t in m.tool_calls])
                      for m in request.messages if isinstance(m, AIMessage) and m.tool_calls][-3:]
            repeating = len(recent) == 3 and len(set(recent)) == 1
            turn_limit = 8 if budget.run_limit > LIMIT else 3
            # ponytail: open-ended runs have no time cap, but an engineer still reports after ENGINEER_TURNS
            # (without it, it explored until the no-progress guard stopped the whole run with no report)
            if repeating or turns >= (ENGINEER_TURNS if budget.open_ended else turn_limit):
                request = request.override(tools=[], tool_choice=None, messages=[*request.messages, HumanMessage(
                    "Return the engineering report now, as plain text. For each assigned canal give its C number, "
                    "kept or changed, its final start and end point and the image evidence. No uncertainty section. No more tools.")])
        if not self.review.decision and budget.take_turn():
            try:
                return budget.wait(background(lambda: handler(request)), EXPLORE)
            except TimeoutError:
                pass
        return ModelResponse(result=[AIMessage(content=EXHAUSTED)])

    def wrap_tool_call(self, request, handler):
        from langchain_core.messages import ToolMessage
        budget = self.review.budget
        call = request.tool_call
        cmd = str(call["args"].get("command", ""))
        is_py = "python" in cmd or cmd.lstrip().startswith(("import ", "from "))
        if call["name"] == "execute" and is_py and not any(k in cmd for k in DRAWS):
            # the UI draws code output only from cvout.emit's PLOT line; weak models ignore the prompt, so refuse instead
            return ToolMessage(content=NEED_EMIT, tool_call_id=call["id"], name=call["name"])
        with budget.lock:
            if call["name"] == "execute":
                budget.code_runs += 1
            if (budget.stop() or self.review.decision or budget.left(EXPLORE) <= 0
                    or (not budget.open_ended and call["name"] == "execute" and budget.code_runs > budget.max_code_runs)):
                return ToolMessage(content="Exploration limit reached. Return findings now.",
                                   tool_call_id=call["id"], name=call["name"])
        return handler(request)
