"""One orchestrator, three subagents per root (plan/01-architecture.md). Order and permissions are enforced by states.Board."""
import functools
import json
import os
from typing import Literal

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, TodoListMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel

from metrics import measure
from team import roles
from team import workspace
from team.run_budget import TimedReview
from tracing.states import MASK_STATES

from paths import CV as HERE
TURNS = {"engineer": 20, "endodontist": 10, "anatomy": 8}  # reading its skills costs an agent several turns
LAST = 3  # turns kept for handing in
HAND_IN = ("record_mask", "record_report", "record_review", "record_mask_review", "record_anatomy")
ORCHESTRATOR_TURNS = 40
CALLS_PER_PHASE = 4

LOOK = ("look", "evidence")
CANAL = ("filter_stack", "lab_candidates", "set_trace", "move_point", "extend_trace", "trim_trace",
         "accept_candidate", "delete_trace")
TOOLS = {"engineer": (*LOOK, *CANAL, "edit_mask", "extend_root", "retrace", "note"),
         "endodontist": (*LOOK, "filter_stack", "check_two_canals", "judge_two_canals", "note"),
         "anatomy": (*LOOK, "note")}

DUTY = {
    "engineer": ("You are the computer-vision engineer of root {n}. Outline phase: check that the blue outline reaches "
                 "the root tip and goes no further, fix it (extend_root, or edit_mask then retrace), then record_mask. "
                 "Trace phase: for every canal of your root draw the line you see on the film, orifice to apex, then "
                 "record_report with one entry per canal. In a redo, redraw only the canals named."),
    "endodontist": ("You are the endodontist of root {n}. You never draw. Critique every canal of your root on the film: "
                    "wrong path, stops short, missed second canal. Settle possible_two_canals. Then record_review, one "
                    "judgement per canal; a redo names the place (x, y) and what would settle it."),
    "anatomy": ("You are the anatomy doctor of root {n}. You never draw. Outline phase: record_mask_review (accept, or "
                "redo with the place). Trace phase: check each canal stays inside its root and the numbers from "
                "measurements fit the picture, then record_anatomy, one judgement per canal."),
}

OUTLINE_TOOLS = ("edit_mask", "extend_root", "retrace", "record_mask", "record_mask_review")
TRACE_ONLY = {
    "engineer": ("You are the computer-vision engineer of root {n}. For every canal of your root draw the line you see on "
                 "the film, orifice to apex, then record_report with one entry per canal. In a redo, redraw only the "
                 "canals named."),
    "anatomy": ("You are the anatomy doctor of root {n}. You never draw. Check each canal stays inside its root and the "
                "numbers from measurements fit the picture, then record_anatomy, one judgement per canal."),
}
NO_OUTLINE = " The tooth outline is not part of this job: do not judge or report it, whatever a skill says."

ORCHESTRATOR = """You run a team that traces the canals of one tooth on one periapical X-ray. You never draw.
Each root has an engineer, an endodontist and an anatomy doctor. case_status says where every root stands and who is next.
1. Outlines first, one root at a time: engineer, then anatomy; repeat while the status says redo.
2. Then traces: engineer, endodontist, anatomy. Different roots may run in one reply.
Give each job in one or two sentences with the coordinates that matter. Stop when case_status says every root is done.
Pass no advice of your own about where a canal runs, and no lengths: the agents have the measurements."""


class Judgement(BaseModel):
    id: str
    action: Literal["accept", "redo"]
    problem: str = ""


class CanalReport(BaseModel):
    id: str
    verdict: str
    evidence: str


FILTERS = {
    "engineer": (" Before you draw: run filter_stack with the existing filters and look(negative=True). Where they "
                 "disagree or a canal fades, write your own filter (trace-lab skill: lab.FILTERS, lab.save), run it with "
                 "execute and load it with lab_candidates. In your report name the filters that show each canal."),
    "endodontist": " Check each canal with filter_stack and look(negative=True) before you judge it.",
}


def lessons():
    """the dentist's case-independent lessons; subagents do not get the memory= the orchestrator gets"""
    p = os.path.join(HERE, "memory", "AGENTS.md")
    if not os.path.exists(p):
        return ""
    with open(p, encoding="utf-8") as f:
        return f.read()


def _bound(review, inner, root, who):
    """the reviewer's tool, run as this agent: the gates and the repeat-look check need to know who is calling"""
    func = inner.func

    @functools.wraps(func)
    def run(*a, **k):
        review.acting, review.who = root, who
        try:
            return func(*a, **k)
        finally:
            review.acting, review.who = None, None
    return StructuredTool.from_function(run, name=inner.name, description=inner.description, args_schema=inner.args_schema)


def _hand_ins(review, root, role):
    board = review.board

    def noted(out, text):
        if not out.startswith("Rejected"):
            workspace.note(review.d, root, f"{role}: {text}")
        return out

    def judged(record, judgements):
        js = [(j.id, j.action, j.problem) for j in judgements]
        return noted(record(root, js), "; ".join(f"{i} {a} {p}".strip() for i, a, p in js))

    if role == "engineer":
        @tool
        def record_mask(note: str) -> str:
            """Hand in the outline of your root. note: what you saw at the apex and what you changed."""
            if review.pending_mask:
                return "Rejected: retrace the changed mask first."
            return noted(board.record_mask(root), note)

        @tool
        def record_report(reports: list[CanalReport]) -> str:
            """Hand in your traces: one entry per canal of your root (id, verdict, image evidence)."""
            mine = {c["id"] for c in review.result["canals"] if c["root"] == root}
            missing = mine - {r.id for r in reports}
            if missing or not reports:
                return f"Rejected: report every canal of root {root}. Missing {', '.join(sorted(missing)) or 'all'}."
            return noted(board.record_report(root, [(r.id, r.verdict, r.evidence) for r in reports], review.closed()),
                         "; ".join(f"{r.id} {r.verdict}: {r.evidence}" for r in reports))
        return [record_mask, record_report]

    if role == "endodontist":
        @tool
        def record_review(judgements: list[Judgement]) -> str:
            """Your critique: one judgement (accept or redo) per canal of your root."""
            return judged(board.record_review, judgements)
        return [record_review]

    @tool
    def record_mask_review(action: Literal["accept", "redo"], problem: str = "") -> str:
        """Outline phase: accept the outline of your root, or redo with the place and the problem."""
        return noted(board.record_mask_review(root, action, problem), f"outline {action} {problem}".strip())

    @tool
    def record_anatomy(judgements: list[Judgement]) -> str:
        """Trace phase: one judgement (accept or redo) per canal of your root."""
        return judged(board.record_anatomy, judgements)

    @tool
    def measurements() -> str:
        """Code-computed length, working length, curvature and width of every canal of your root."""
        return json.dumps([r for r in measure.tooth(review) if r["root"] == root])
    return [record_mask_review, record_anatomy, measurements]


def specs(review):
    """the subagent definitions, one of each role per root"""
    base = {t.name: t for t in review.tools()}
    learned, seen = lessons(), workspace.index(review.d)
    out = []
    for x in review.result["roots"]:
        root = x["root"]
        for role in ("engineer", "endodontist", "anatomy"):
            name = f"{role}-root-{root}"
            tools = [_bound(review, base[n], root, name) for n in TOOLS[role]]
            tools += _hand_ins(review, root, role)
            tools.append(workspace.save_image_tool(review.d, review.picture))
            duty = DUTY[role]
            if not review.board.outline:
                tools = [t for t in tools if t.name not in OUTLINE_TOOLS]
                duty = TRACE_ONLY.get(role, duty) + NO_OUTLINE
            duty += FILTERS.get(role, "")
            prompt = "\n\n".join(p for p in (
                duty.format(n=root) + f" The root is {x.get('name')}.",
                "Coordinates are full-image pixels, from the grid on the pictures. If a call is refused, read why and "
                "change the call. One film: never name buccal or lingual, never invent a number.",
                roles.skill_block(role), learned, seen) if p)
            out.append({"name": name, "description": f"The {role} of root {root} ({x.get('name')}).",
                        "system_prompt": prompt, "tools": tools,
                        "middleware": [ModelCallLimitMiddleware(run_limit=TURNS[role], exit_behavior="end"), HandIn(TURNS[role]),
                                       *([Code(review)] if role == "engineer" and hasattr(review, "budget") else [])]})
    return out


class HandIn(AgentMiddleware):
    """an agent that spends every turn looking leaves its root open: in its last turns only the hand-in tools exist"""
    def __init__(self, turns):
        self.turns = turns

    def wrap_model_call(self, request, handler):
        if sum(isinstance(m, AIMessage) for m in request.messages) < self.turns - LAST:
            return handler(request)
        return handler(request.override(
            tools=[t for t in request.tools if getattr(t, "name", "") in HAND_IN],
            messages=[*request.messages, HumanMessage("Hand in now with what you have seen: call your record tool. "
                                                      "No other tool works any more.")]))


class Code(AgentMiddleware):
    """the engineers' scripts must show their result on the film, and the stop button reaches them"""
    wrap_tool_call = TimedReview.wrap_tool_call

    def __init__(self, review):
        self.review = review


class Delegation(AgentMiddleware):
    """only the team can be called, and each member at most CALLS_PER_PHASE times per phase"""
    def __init__(self, review):
        self.review, self.calls = review, {}

    def wrap_tool_call(self, request, handler):
        call = request.tool_call
        if call["name"] != "task":
            return handler(request)
        name = call["args"].get("subagent_type", "")
        names = [f"{role}-root-{r}" for r in self.review.board.roots for role in TURNS]
        if name not in names:
            return ToolMessage(content=f"Rejected: call one of {', '.join(names)}.", tool_call_id=call["id"])
        root = int(name.rsplit("-", 1)[1])
        key = (name, self.review.board.state[root] in MASK_STATES)
        self.calls[key] = self.calls.get(key, 0) + 1
        if self.calls[key] > CALLS_PER_PHASE:
            return ToolMessage(content=f"Rejected: {name} was already called {CALLS_PER_PHASE} times in this phase. "
                               "Go on without it.", tool_call_id=call["id"])
        return handler(request)


def orchestrator_prompt(outline):
    if outline:
        return ORCHESTRATOR
    head, rest = ORCHESTRATOR.split("1. Outlines first", 1)
    return head + "For each root:" + rest.split("2. Then traces:", 1)[1] + NO_OUTLINE


def build(sandbox, review, model, weak, routes):
    """weak: middleware for non-Claude models; routes: the read-only /skills/ and /memories/ backends"""
    backend = CompositeBackend(default=sandbox, routes={**routes, **workspace.routes(review.d)})
    look = next(t for t in review.tools() if t.name == "look")

    @tool
    def case_status() -> str:
        """Where every root stands, what is open, and the current canals."""
        b = review.board
        return json.dumps({"roots": b.state, "outline_problems": {r: p for r, p in b.notes.items() if p},
                           "redo": {r: sorted(s) for r, s in b.redo.items() if s},
                           "open": b.done_blocker() or "every root is done"}) + "\n" + review.summary()

    subagents = [{**s, "middleware": [*weak, *s["middleware"]]} for s in specs(review)]
    return create_deep_agent(model=model, system_prompt=orchestrator_prompt(review.board.outline), backend=backend,
                             tools=[case_status, _bound(review, look, None, "orchestrator")], subagents=subagents,
                             memory=["/memories/AGENTS.md"],
                             middleware=[TodoListMiddleware(), *weak, Delegation(review),
                                         ModelCallLimitMiddleware(run_limit=ORCHESTRATOR_TURNS, exit_behavior="end")])
