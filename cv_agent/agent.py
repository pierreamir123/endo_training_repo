"""Deep agent that writes and runs CV code on one premolar case, inside a Docker sandbox.

Host folders:  cv_agent/skills/ (read by the agent at /skills/, mounted read-only in the sandbox)
               cv_agent/memory/AGENTS.md (lessons from dentist feedback, at /memories/AGENTS.md)
               cv_agent/cases/<id>/ (inputs, outputs, transcript - patient data, git-ignored)
"""
import copy
import mask_review
import json
import os
import shutil
import subprocess
import uuid

import numpy as np
from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, TodoListMiddleware
from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.protocol import DeleteResult, EditResult, FileUploadResponse, WriteResult
from PIL import Image

from agent_tools import limit_images, retry_loops
from llm import chat_model, claude_model, nvidia_model, openrouter_model
from classify import MODEL, classify, compare
from plan import facts
from review import Reviewer
from run_budget import Budget, TimedReview, background, write_plan, EXPLORE
from review_checks import findings, plan_blocker
from orchestrator import Orchestrator
from sandbox import DockerSandbox

HERE = os.path.dirname(os.path.abspath(__file__))
SKILLS, MEMORY, CASES = (os.path.join(HERE, d) for d in ("skills", "memory", "cases"))

SYSTEM = """You are an endodontist preparing a root canal treatment for ONE tooth (premolar or molar) from its
periapical X-ray. Your job: trace every canal of the tooth as accurately as the film allows and record the evidence.
Search every visible root systematically for possible missed canals, compare each trace with the original film,
and report uncertainty where this projection cannot establish a path. An automated candidate or filter is a reason
to inspect, not evidence by itself. Evaluate the selected tooth mask and preserve pulp labels during tooth corrections.
The host then writes the operation plan from your traces, notes and the engineers' reports. A measuring tool (the tracer) has drawn a first draft of the
canals; it is often wrong. YOU decide the final traces: edit the draft until it matches what the image shows. The
message also carries "Measured facts for the plan" computed by code (existing fillings, crown, root filling, periapical
radiolucency, orifice positions, lengths, curvature): use those numbers, never invent measurements.

Pictures: left = plain X-ray, right = same crop with traces (green = seen in the segmentation, orange = hidden or
yours, thin yellow R1, R2 ... = rejected candidates), tooth outline blue, pulp outline red, and a grid labelled in
full-image pixels. Always give coordinates using those grid numbers.

The outline was checked separately before you received these current images. A correction, if any,
has already been retraced. Review canal geometry only. The host dispatches the engineering jobs first.

YOUR MAIN GOAL is to find HIDDEN canals: ones that are faint or invisible on the plain X-ray. The second picture
of the first message shows the processing images. To enhance the image further, run code in the sandbox. ONE call
runs ALL the filters on a box and shows where they agree:
import sys; sys.path.insert(0, "/skills/cv-engineer"); import cvout; cvout.insights([x0, y0, x1, y1])  (cvout.filters() gives every map). A thin line that several methods mark inside a root, apart from the canals already
traced and from the root wall, is a hidden-canal suspect even when the plain X-ray barely shows it: check it with your own
code on that root, then accept_candidate or set_trace it. Record your assessment of each R candidate in note() with the reason.
Also check where every traced canal ENDS: a canal normally reaches close to the root apex. If one stops partway and a
candidate or the processing images carry on to the apex, extend it: accept_candidate(R, canal_id=that canal) when the
candidate covers the whole canal, else set_trace the same id with waypoints from orifice to apex. A root of a molar
(especially the mesial root of a lower molar) often holds TWO canals: look for the second one in the images.

A canal marked possible_two_canals has a double-width dark band: it may be two canals pressed together. Read
/skills/two-canals/SKILL.md, call check_two_canals(id), look at the picture, then judge_two_canals(id, verdict, reason).
Do this first. Every marked canal needs a verdict. Do not draw the pair yourself.

Never repeat the engineering jobs or their measurements.

Tool-call rules: pass only the parameters the tool lists, with valid JSON values (box = four integers, points = a list
of [x, y] pairs in full-image pixels). If a call is refused, read the reason and change the call; never send the same
call again. Think briefly, then act: a call is better than a long plan.

Tool calls in ONE reply run in parallel: send independent ones together (the looks at different roots, edits to
different canals). Never put two edits to the same canal, or an edit and a call that needs its result, in one reply.

Use the preloaded views first. Keep the evidence for the final reviewer in concise notes.
Use /skills/dental-radiology/SKILL.md and /skills/apical-radiograph/SKILL.md when interpreting the film or apices.
An automated fast-break marker, filter response or probability is a prompt to inspect, not proof of a canal or disease.
Finish with a report: evidence, edits and remaining uncertainty.
Apply the dentist's case-independent lessons from /memories/AGENTS.md."""

PLAN_REQUIREMENTS = """   - Access: where to cut and how to shape it (from the orifice positions and distances in the facts), and what to pass
     through (filling, crown) or check (decay under it);
   - Canals to find: each traced canal with its orifice, Vertucci type, and the hidden or doubtful ones to look for with
     the microscope or ultrasonics (say which and where);
   - Working length: per canal, from the facts, confirmed with an apex locator and a working-length film;
   - Negotiation and shaping: start file size, glide path, and what the curvature (Schneider angle) and any narrow or
     calcified canal ask for (pre-curved files, flexible NiTi, reciprocating or rotary, how far to shape);
   - Irrigation and medication: a protocol that fits the findings (a periapical radiolucency, a retreatment);
   - Obturation and restoration: technique, and the coronal seal needed;
   - Risks to watch: ledge, transportation, perforation, missed canal, over-extension, each with the canal it concerns;
   - Questions for the clinical exam (vitality, percussion, probing, an angled film or CBCT) this film cannot answer.
   Then stop.
"""

PLAN = ["Check the tooth outline at every apex", "Trace every canal and fix wrong, short or missed traces", "Write the operation plan"]


class ReadOnlyBackend(FilesystemBackend):
    """Host folder the agent may read but never change. The Docker `:ro` mount only protects the container; these
    routes live on the host, so without this the agent's write_file / edit_file could rewrite the seed tracer or the
    lessons file for every later patient. feedback.py writes memory/AGENTS.md itself, not through the agent."""
    _NO = "read-only: the agent may not change this folder. Put scratch files in /case or /tmp."

    def write(self, file_path, content):
        return WriteResult(error=self._NO)

    def edit(self, file_path, old_string, new_string, replace_all=False):
        return EditResult(error=self._NO)

    def delete(self, file_path):
        return DeleteResult(error=self._NO)

    def upload_files(self, files):
        return [FileUploadResponse(path=p, error="permission_denied") for p, _ in files]


CV_TOOLS = ("look", "evidence", "lab_candidates", "set_trace", "move_point",
            "extend_trace", "trim_trace", "accept_candidate", "delete_trace", "note")  # no submit_decision, no two-canal verdicts

CV_ENGINEER = """Review the assigned root(s) on one X-ray. Outline review and tracing have already run.
You have four turns. First call look(box) and evidence(box) together on the supplied root coordinates.
Use the supplied measurements, pictures and flags. Do not list files or read scripts. If necessary, use a single
execute command to measure something not already supplied. Python has numpy and cv2, /case/image.png is grayscale.
Correct only clearly supported deviations with the edit tools. Do not force an edit. Return a concise report
with one line per canal, starting with its C number. Include kept, changed or uncertain and specific
image evidence (support, outline, gap or contrast) on that same line. Compare the original film with overlays.
A fast-break marker is a candidate for inspection, not confirmation. The radiographic apex is not the apical
foramen or constriction. Consult /skills/apical-radiograph/SKILL.md for uncertain endpoints.
Do not submit a treatment plan."""


HOST_TOOLS = {"edit_mask", "mask_ok", "extend_root", "retrace", "filter_stack"}


class Delegation(AgentMiddleware):
    """counts the jobs the endodontist sends to the cv-engineer, so submit_decision can insist on at least one per root"""
    def __init__(self, review):
        self.review = review

    def wrap_tool_call(self, request, handler):
        if request.tool_call["name"] == "task":
            from langchain_core.messages import ToolMessage
            if request.tool_call["args"].get("subagent_type") != "cv-engineer":
                return ToolMessage(content="Only cv-engineer is available.", tool_call_id=request.tool_call["id"])
            self.review.delegated += 1
        return handler(request)


def build_agent(sandbox, tools=(), public=False, review=None):
    backend = CompositeBackend(default=sandbox, routes={
        "/skills/": ReadOnlyBackend(SKILLS, virtual_mode=True),
        "/memories/": ReadOnlyBackend(MEMORY, virtual_mode=True)})
    claude = claude_model()
    # limit_images / retry_loops work around small contexts and broken replies of non-Claude models. Claude needs neither, and it
    # rejects a history that was rewritten after it had reasoned over it.
    weak_model_fixes = [] if claude else [limit_images, retry_loops]
    model = claude or nvidia_model(public) or openrouter_model() or chat_model()
    timed = [TimedReview(review)] if review and hasattr(review, "budget") else []
    if timed:
        review.planner = model
    flexible = timed and (review.budget.open_ended or review.budget.run_limit > 300)
    cv = {"name": "cv-engineer", "description": "Review assigned roots using the supplied CV measurements and correct supported canal errors.",
          "system_prompt": CV_ENGINEER,
          "middleware": [TimedReview(review, engineer=True), *([] if flexible else [ModelCallLimitMiddleware(run_limit=5, exit_behavior="end")])] if timed else [], "tools": [t for t in tools if t.name in CV_TOOLS], "skills": ["/skills/"]}
    return create_deep_agent(model=model, system_prompt=SYSTEM, backend=backend, tools=list(tools),
                             subagents=[cv],
                             memory=["/memories/AGENTS.md"], skills=["/skills/"],
                             middleware=[TodoListMiddleware(), *weak_model_fixes, *([Delegation(review)] if review else []),
                                         *timed, *([] if flexible else [ModelCallLimitMiddleware(run_limit=9, exit_behavior="end")])])


def new_case(image_path, mask, roi):
    """Save inputs under cases/<id>/ and return its dir."""
    d = os.path.join(CASES, uuid.uuid4().hex[:10])
    os.makedirs(d)
    Image.open(image_path).convert("L").save(os.path.join(d, "image.png"))
    np.save(os.path.join(d, "mask.npy"), mask.astype(np.uint8))
    json.dump(roi, open(os.path.join(d, "roi.json"), "w"), indent=1)
    return d


def _upload_case(sb, d):
    files = [(f"/case/{f}", open(os.path.join(d, f), "rb").read())
             for f in ("image.png", "roi.json", "mask.npy", "tooth.npy") if os.path.exists(os.path.join(d, f))]
    bad = [r for r in sb.upload_files(files) if r.error]
    assert not bad, bad


def _download_maps(sb, d, n, result):
    """/case/maps/*.png -> <case>/maps/a{n}_{name}.png; -> an "images" event (None when there are none)"""
    names = [f for f in sb.execute("ls /case/maps 2>/dev/null").output.split() if f.endswith(".png")]
    if not names:
        return None
    cid = os.path.basename(d)
    captions = {os.path.basename(i.get("file", "")): i.get("caption", "") for i in (result or {}).get("images", [])}
    os.makedirs(os.path.join(d, "maps"), exist_ok=True)
    images = []
    for f, r in zip(names, sb.download_files([f"/case/maps/{f}" for f in names])):
        if r.content is None:
            continue
        out = f"a{n}_{f}"
        open(os.path.join(d, "maps", out), "wb").write(r.content)
        images.append({"name": f[:-4], "url": f"/api/cases/{cid}/maps/{out}", "caption": captions.get(f) or f[:-4]})
    return {"type": "images", "attempt": n, "images": images}


def _download_layers(sb, d, n, result):
    """/case/layers/*.png (RGBA, image space) -> <case>/layers/a{n}_{name}.png; -> a "layers" event, None if none.
    Only layers listed in result["layers"] with a bbox are sent: without it the UI can't place them on the X-ray."""
    meta = {os.path.basename(x.get("file", "")): x for x in (result or {}).get("layers", []) if x.get("bbox")}
    names = [f for f in sb.execute("ls /case/layers 2>/dev/null").output.split() if f in meta]
    if not names:
        return None
    cid = os.path.basename(d)
    os.makedirs(os.path.join(d, "layers"), exist_ok=True)
    layers = []
    for f, r in zip(names, sb.download_files([f"/case/layers/{f}" for f in names])):
        if r.content is None:
            continue
        out = f"a{n}_{f}"
        open(os.path.join(d, "layers", out), "wb").write(r.content)
        m = meta[f]
        layers.append({"name": m.get("name") or f[:-4], "url": f"/api/cases/{cid}/layers/{out}",
                       "caption": m.get("caption") or f[:-4], "bbox": m["bbox"]})
    order = [x.get("name") for x in result.get("layers", [])]  # keep trace.py's order: probability first
    layers.sort(key=lambda x: order.index(x["name"]) if x["name"] in order else len(order))
    return {"type": "layers", "attempt": n, "layers": layers}


def _attempt_media(sb, d, n, res):
    """the image tabs (straightened maps) and the X-ray overlays of one attempt"""
    for ev in (_download_maps(sb, d, n, res), _download_layers(sb, d, n, res)):
        if ev:
            yield ev


def _download_case(sb, d, names=None):
    for f in sb.execute("ls /case").output.split():
        if f.endswith((".py", ".json", ".png", ".md")) and f not in ("image.png", "roi.json") and (names is None or f.endswith(names)):
            r = sb.download_files([f"/case/{f}"])[0]
            if r.content is not None:
                open(os.path.join(d, f), "wb").write(r.content)


def provisional_review(review):
    """Continue on the original trace with no edit tools or decision submission."""
    from langchain_core.messages import HumanMessage
    from run_budget import background

    budget = review.budget
    audit = review.result["mask_review"]
    labels = ["Evaluate root outlines automatically", "Inspect existing canal traces",
              "Summarize provisional findings"]
    def progress(index):
        return {"type": "todos", "todos": [{"content": label, "status": "completed" if i < index
                else "in_progress" if i == index else "pending"} for i, label in enumerate(labels)]}

    yield progress(1)
    yield {"type": "call", "id": "inspect-original", "tool": "inspect_original", "box": None}
    tips = {r["root"]: r["tip"] for r in audit["roots"] if r.get("tip")}
    lines = ["Outline partly unresolved. Provisional measurements.", audit["message"]]
    for canal in review.result["canals"]:
        root = canal["root"]
        points = canal.get("centreline", [])
        detail = "endpoint unavailable"
        if len(points):
            point = points[-1]
            detail = f"endpoint {tuple(point)}"
            if root in tips:
                gap = np.linalg.norm(np.asarray(point) - tips[root])
                detail += f", {gap:.1f} px from the unverified root tip estimate"
        lines.append(f"- Root {root}, {canal['id']}: {detail}. Provisional path and endpoint.")
    if not review.result["canals"]:
        lines.append("No canal paths could be established.")
    if not budget.stop() and budget.left(EXPLORE) > 5:
        try:
            content = review._seen("Inspect these provisional traces on the current segmentation. "
                "Give short observations by canal ID about continuity, duplicates and unclear regions. "
                "No treatment advice, approval, edits or inferred lengths. " + review.summary())
            for root, box in list(mask_review.root_boxes(review).items())[:4]:
                content += review._seen(f"Root {root}", box)
            message = HumanMessage(content=content)
            end = budget.within(EXPLORE, 32)
            reply = budget.wait(background(lambda: review.planner.invoke([message])), end)
            if reply.text.strip():
                lines.extend(["Provisional image observations", reply.text.strip()[:3000]])
            else:
                lines.append("No image observations returned.")
        except Exception as error:
            lines.append(f"Image observations unavailable ({type(error).__name__}). Measurements only.")
    if budget.stop():
        return
    yield {"type": "result", "id": "inspect-original", "status": "ok", "text": "\n".join(lines),
           "calls": review.calls, "budget": review.BUDGET, "edit": None}
    yield progress(2)
    lines.extend(["Automatic review finished with unresolved image evidence.",
                  "Operation plan pending outline verification."])
    review.result["verification_notes"] = "\n".join(lines)
    yield {"type": "step", "kind": "output", "title": "Verification checklist", "lang": "",
           "body": review.result["verification_notes"]}
    yield progress(3)


def _stamp_decision(d, changes):
    """Put what is actually in result.json, and every edit the AI made, above the model's own words."""
    rp, dp = os.path.join(d, "result.json"), os.path.join(d, "decision.md")
    if not os.path.exists(rp):
        return
    r = json.load(open(rp))
    lines = ["# Canal tracing and operation plan (AI endodontist, not validated)", ""]
    if r.get("verification_notes"):
        lines[0] = "# Provisional canal traces and verification checklist"
    for x in r.get("roots", []):
        lines.append(f"- Root {x['root']} ({x.get('name')}): Vertucci {x.get('vertucci_type') or '-'}, "
                     f"configuration {x.get('configuration')}, canals {', '.join(x.get('canals', [])) or 'none'}")
    for c in r.get("canals", []):
        lines.append(f"  - {c['id']} root {c.get('root')}, length {c.get('length_mm')} mm, confidence "
                     f"{c.get('confidence_pct')}% ({c.get('confidence_basis')})")
    lines += ["", "# Edits the AI made", ""] + ([f"- {x}" for x in changes] or ["- none: the standard result stands"])
    agent_text = open(dp, encoding="utf-8").read() if os.path.exists(dp) else "(the agent wrote no decision)"
    open(dp, "w", encoding="utf-8").write("\n".join(lines) + "\n\n" + facts(d).replace("## ", "# ", 1)
                                          + "\n\n# Endodontist's notes and operation plan\n\n" + agent_text)


def run_case(d, stop=None, ask_outline=None):
    """Standard trace first, then the agent reviews and edits it. Yields events (dicts) for every action, live:
      {"type": "todos", "todos": [...]}                       the agent's plan, whenever it changes
      {"type": "step", "kind": say|write|edit|run|output|read|tool, "title", "body", "lang"}
      {"type": "attempt", "n": k, "result": {...}}            attempt 1 = standard run, later ones = AI edits
      {"type": "images" / "layers", "attempt": k, ...}        its image tabs and its X-ray overlays
    Outputs land in d (result.json, result_standard.json, decision.md, mask_ai.npy, transcript.jsonl)."""
    orchestrator = Orchestrator(stop)
    budget = orchestrator.budget
    classification = background(lambda: classify(d))
    sb = DockerSandbox(deadline=None if budget.open_ended else budget.start + budget.run_limit)
    log = open(os.path.join(d, "transcript.jsonl"), "a", encoding="utf-8")
    try:
        yield {"type": "step", "kind": "output", "title": "Orchestrator budget", "lang": "",
               "body": "Up to 10 minutes, 36 review turns and 24 agent code executions. Repeated or unproductive work is stopped; time remains for a final review."}
        _upload_case(sb, d)
        yield {"type": "step", "kind": "run", "title": "Ran (standard trace, before the AI)", "body": QUICK, "lang": "bash"}
        if sb.execute(QUICK).exit_code != 0:
            raise RuntimeError("Standard tracer failed")
        _download_case(sb, d)
        r = sb.download_files(["/case/result.json"])[0]
        if not r.content:
            yield {"type": "step", "kind": "output", "title": "warning", "lang": "", "body": "The tracer found no tooth to analyse."}
            return
        base = json.loads(r.content)
        shutil.copy(os.path.join(d, "result.json"), os.path.join(d, "result_standard.json"))
        yield {"type": "attempt", "n": 1, "result": base}
        media = list(_attempt_media(sb, d, 1, base))
        yield from media
        # The snap cost consumes the probability PNG, so initialize only after downloading layers.
        review = Reviewer(d, copy.deepcopy(base), sb, QUICK,
                          refresh_layers=lambda revision, result: _download_layers(sb, d, f"review{revision}", result))

        if stop and stop():
            return
        review.budget = budget
        review.code_refinement = True
        review.ask_outline = ask_outline
        try:
            found, why = budget.wait(classification, 22, timeout=22)
        except TimeoutError:
            found, why = None, "optional classification exceeded its time slot"
        except Exception as exc:
            found, why = None, f"classification unavailable ({type(exc).__name__})"
        yield {"type": "step", "kind": "output", "title": f"Gemini classification ({MODEL})", "lang": "",
               "body": json.dumps(found, indent=1) if found else "Skipped: " + why}
        claim = ""
        if found:
            diff = compare(found, base, np.load(os.path.join(d, "mask.npy")), np.load(os.path.join(d, "tooth.npy")).astype(bool))
            claim = (" A second model (Gemini) classified this tooth: " + json.dumps(found) + ". It is a claim, not fact. "
                     + ("Code compared it with the tracer and segmentation and they DISAGREE on: " + "; ".join(diff)
                        + ". Check only those points on the image, and in your report say AGREE or DISAGREE with each and why."
                        if diff else "Code found no disagreement with the tracer or segmentation, so do not spend edits on it."))
        todos = [{"content": c, "status": "in_progress" if i == 0 else "pending"} for i, c in enumerate(PLAN)]
        yield {"type": "todos", "todos": todos}
        public = json.load(open(os.path.join(d, "roi.json"))).get("public", False)
        if stop and stop():
            return
        review.need_delegate = review.mask_open = True
        tools = {tool.name: tool for tool in review.tools()}
        submit = tools.pop("submit_decision")
        reports = {}
        review.planner = None
        seen, n, shown, unclaimed = {}, 1, todos, []
        edit_cursor = snapshot_cursor = 0

        def updates():
            nonlocal edit_cursor, snapshot_cursor, n
            while edit_cursor < len(review.events):
                event = review.events[edit_cursor]
                edit_cursor += 1
                if event.get("status") == "ok":
                    orchestrator.progress()
                unclaimed.append(event)
                yield {"type": "edit", **event}
            while snapshot_cursor < len(review.snapshots):
                snapshot = review.snapshots[snapshot_cursor]
                snapshot_cursor += 1
                n = snapshot["n"]
                yield snapshot
                # Canal-only edits use the same image evidence. Avoid another Docker round trip.
                for layer in media:
                    yield {**layer, "attempt": n}

        try:
            agent = build_agent(sb, [t for t in tools.values() if t.name not in HOST_TOOLS], public, review)
            advice = ""
            supervisor_action = "continue"
            if review.planner is not None:
                decision = orchestrator.supervisor(review.planner, "start", "Baseline trace is available. Decide whether to begin outline review.")
                supervisor_action, advice = decision["action"], decision["reason"]
                yield {"type": "step", "kind": "output", "title": "Supervisor started review", "lang": "", "body": f"{supervisor_action}: {advice}"}
                if supervisor_action == "stop":
                    review.result["mask_review"] = {"status": "unresolved", "roots": [], "message": "Supervisor stopped before outline review. " + advice}
                    review._save()
                else:
                    yield from mask_review.run(review, review.planner)
                if review.revision:
                    n += 1
                    yield {"type": "attempt", "n": n, "result": copy.deepcopy(review.result)}
                    media = list(_attempt_media(sb, d, n, review.result))
                    yield from media
                if review.mask_open and not budget.stop() and supervisor_action != "stop":
                    yield from provisional_review(review)
                if not review.mask_open and not budget.stop():
                    summary = (f"Outline verified. {len(review.result['roots'])} roots, "
                               f"{len(review.result['canals'])} current canals and {len(review.candidates())} candidates. "
                               "Decide whether to continue to independent root review.")
                    decision = orchestrator.supervisor(review.planner, "outline", summary)
                    supervisor_action, advice = decision["action"], decision["reason"]
                    yield {"type": "step", "kind": "output", "title": "Supervisor checkpoint", "lang": "", "body": f"{supervisor_action}: {advice}"}
            if (review.planner is None or not review.mask_open) and supervisor_action != "stop":
                shown = [dict(x, status=("completed", "in_progress", "pending")[i]) for i, x in enumerate(todos)]
                yield {"type": "todos", "todos": shown}
                review.track_attempts(n)
                first = review._seen("Review current traces after segmentation. " + review.summary() +
                                     ". Candidates: " + (", ".join(review.candidates()) or "none") + claim +
                                     " Supervisor suggestion, subject to the image and tool checks: " + advice)
                sheet = review.evidence_picture()
                if sheet:
                    first.append({"type": "image", "base64": sheet, "mime_type": "image/jpeg"})
                # subgraphs=True: the steps of a subagent (several may run in parallel) arrive live, under their own namespace
                for ns, state in agent.stream({"messages": [{"role": "user", "content": first}]},
                                              stream_mode="values", subgraphs=True, config={"recursion_limit": 400}):
                    if stop and stop():  # the dentist pressed Stop: keep what was done so far
                        yield {"type": "step", "kind": "output", "title": "warning", "lang": "",
                               "body": "Stopped by the dentist. The traces so far are kept; there is no final decision."}
                        break
                    who = "cv-engineer" if ns else None
                    if not review.mask_open and not review.pending_mask and shown[0]["status"] != "completed":
                        shown = [dict(x, status=("completed", "in_progress", "pending")[i]) for i, x in enumerate(todos)]
                        yield {"type": "todos", "todos": shown}
                    msgs = state.get("messages", [])
                    halt_reason = None
                    for m in msgs[seen.get(ns, 0):]:
                        log.write(json.dumps({"type": m.type, "content": str(m.content),
                                              "tool_calls": getattr(m, "tool_calls", None)}, default=str) + "\n")
                        if not ns and m.type == "tool" and m.name == "task":
                            if getattr(m, "status", "success") == "success" and findings(m.text, review.result["canals"]):
                                reports[m.tool_call_id] = m.text
                                orchestrator.progress()
                            else:
                                yield {"type": "step", "kind": "output", "title": "warning", "lang": "",
                                       "body": "No usable findings. Retry with one line per canal including ID, verdict and image evidence."}
                        if m.type == "ai":
                            for call in getattr(m, "tool_calls", None) or []:
                                halt_reason = orchestrator.observe(call) or halt_reason
                        yield from describe(m)
                        yield from updates()
                        yield from ({**e, "agent": who} if who else e for e in activity(m, review, unclaimed))
                        if m.type == "tool" and m.name == "execute":  # pictures the code wrote to /case/maps show at once
                            ev = _download_maps(sb, d, n, copy.deepcopy(review.result))
                            if ev:
                                media = [item for item in media if item["type"] != "images"] + [ev]
                                yield ev
                        for e in review.shown:  # a filter stack the model ran: the UI overlays it on the X-ray and shows the sheet
                            yield {"type": "stack", **e}
                        review.shown.clear()
                    seen[ns] = len(msgs)
                    yield from updates()
                    if halt_reason:
                        decision = orchestrator.supervisor(review.planner, "stalled", halt_reason +
                                                           f" Completed reports: {len(reports)}. Calls since progress: {orchestrator.stagnant}.")
                        yield {"type": "step", "kind": "output", "title": "Supervisor stopped repetition", "lang": "",
                               "body": halt_reason + " Saving available findings. " + decision["reason"]}
                        break
                    if not budget.left(EXPLORE) or not plan_blocker(review, reports):
                        break
        except Exception as e:  # loop, full context, model server error: keep what was done, don't lose the run
            yield {"type": "step", "kind": "output", "title": "warning", "lang": "",
                   "body": f"The agent stopped early ({type(e).__name__}: {str(e)[:300]}). Its edits so far are kept."}
        yield from updates()
        outcome = "No decision submitted."
        if review.mask_open and review.result.get("mask_review"):
            outcome = review.result["mask_review"].get("message", "Automatic outline verification incomplete.")
        elif not budget.stop() and review.planner is not None:
            ready = not plan_blocker(review, reports)
            if ready:
                decision = orchestrator.supervisor(review.planner, "plan", f"Review checks passed. {len(reports)} engineer reports available. Decide whether to request a final review.")
                yield {"type": "step", "kind": "output", "title": "Supervisor final checkpoint", "lang": "", "body": f"{decision['action']}: {decision['reason']}"}
                if decision["action"] == "stop":
                    ready = False
                    outcome = "Supervisor stopped before final plan. " + decision["reason"]
            yield {"type": "todos", "todos": [dict(x, status="completed" if ready and i < 2 else
                   "in_progress" if ready and i == 2 else "pending") for i, x in enumerate(todos)]}
            yield {"type": "call", "tool": "submit_decision", "id": "final-plan", "box": None,
                   "canal_id": None, "points": None, "at": None, "reason": None}
            try:
                if ready:
                    outcome = write_plan(review, review.planner, claim, reports, facts(d), submit, PLAN_REQUIREMENTS)
                elif outcome == "No decision submitted.":
                    outcome = plan_blocker(review, reports) or outcome
            except Exception as exc:
                outcome = f"Plan unavailable ({type(exc).__name__}). Check the measured traces manually."
            log.write(json.dumps({"type": "plan", "content": review.decision or outcome}) + "\n")
            yield {"type": "result", "id": "final-plan", "status": "ok" if review.decision else "rejected",
                   "text": review.decision or outcome, "calls": review.calls, "budget": review.BUDGET, "edit": None}
        yield {"type": "step", "kind": "output", "title": "Supervisor finished", "lang": "",
               "body": "Review checks passed and a final plan was recorded." if review.decision else
                       "Review remains incomplete. " + outcome}
        if review.decision:
            yield {"type": "todos", "todos": [{"content": c, "status": "completed"} for c in PLAN]}  # the plan is done when the decision is in
            open(os.path.join(d, "decision.md"), "w", encoding="utf-8").write(review.decision)
        elif review.result.get("verification_notes"):
            with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
                f.write("Verification checklist only. No approved operation plan.\n" + review.result["verification_notes"])
        else:
            yield {"type": "step", "kind": "output", "title": "Incomplete review", "lang": "",
                   "body": outcome}
            with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
                f.write("Incomplete review. No approved operation plan. " + outcome)
        if budget.left(EXPLORE) > 5 and not budget.stop():
            try:
                _download_case(sb, d, (".py",))
            except (TimeoutError, subprocess.TimeoutExpired):
                pass
        review.result["review_status"] = "reviewed" if review.decision else ("pending_retrace" if review.pending_mask else "unreviewed")
        review._save()
        _stamp_decision(d, review.changes)
    finally:
        log.close()
        sb.close()


EDIT_TOOLS = ("set_trace", "move_point", "extend_trace", "trim_trace", "accept_candidate", "delete_trace")
QUICK = "python /skills/canal-trace/trace.py /case --methods all --enhance tvclahe"


def quick_case(d):
    """No LLM: one run of the seed skill with every hidden-canal method. Same events as run_case."""
    sb = DockerSandbox()
    todo = lambda st: {"type": "todos", "todos": [{"content": "trace canals, all methods (no AI)", "status": st}]}  # noqa: E731
    try:
        _upload_case(sb, d)
        yield todo("in_progress")
        yield {"type": "step", "kind": "run", "title": "Ran", "body": QUICK, "lang": "bash"}
        r = sb.execute(QUICK)
        yield {"type": "step", "kind": "output", "title": f"output (exit {r.exit_code})", "body": r.output[-4000:], "lang": ""}
        if r.exit_code != 0:
            raise RuntimeError("Quick tracer failed")
        _download_case(sb, d)
        p = os.path.join(d, "result.json")
        if os.path.exists(p):
            res = json.load(open(p))
            yield {"type": "attempt", "n": 1, "result": res}
            yield from _attempt_media(sb, d, 1, res)
        yield todo("completed")
    finally:
        sb.close()


def describe(m):
    """-> step events showing exactly what the agent did (full code, edit diffs, commands, outputs)."""
    if m.type == "ai":
        out = []
        if isinstance(m.content, str) and m.content.strip():
            out.append({"type": "step", "kind": "say", "title": "", "body": m.content, "lang": ""})
        for c in getattr(m, "tool_calls", None) or []:
            a, name = c.get("args", {}), c["name"]
            if name == "write_file":
                fp = a.get("file_path", "")
                out.append({"type": "step", "kind": "write", "title": f"Wrote {fp}", "body": a.get("content", ""),
                            "lang": "python" if fp.endswith(".py") else ""})
            elif name == "edit_file":
                diff = "\n".join(["- " + ln for ln in a.get("old_string", "").splitlines()] +
                                 ["+ " + ln for ln in a.get("new_string", "").splitlines()])
                out.append({"type": "step", "kind": "edit", "title": f"Edited {a.get('file_path')}", "body": diff,
                            "lang": "diff"})
            elif name == "execute":
                out.append({"type": "step", "kind": "run", "title": "Ran", "body": a.get("command", ""), "lang": "bash"})
            elif name == "task":
                out.append({"type": "step", "kind": "tool", "title": f"Sub-agent: {a.get('subagent_type', '?')}",
                            "body": a.get("description", ""), "lang": ""})
            elif name == "read_file":
                out.append({"type": "step", "kind": "read", "title": f"Looked at {os.path.basename(str(a.get('file_path', '')))}",
                            "body": a.get("file_path", ""), "lang": ""})
            elif name != "write_todos":  # the plan is shown live from its own event
                if name in EDIT_TOOLS:  # the UI draws what the model is about to try, before the tool answers
                    out.append({"type": "proposal", "tool": name, "canal_id": a.get("canal_id"), "points": a.get("points"),
                                "at": [a.get("x"), a.get("y")] if a.get("x") is not None else None})
                out.append({"type": "step", "kind": "read" if name in ("read_file", "ls", "glob", "grep") else "tool",
                            "title": name, "body": json.dumps(a, default=str)[:300], "lang": ""})
        return out
    if m.type == "tool" and m.name not in ("write_todos", "read_file", "ls", "glob", "grep", "filter_stack", "lab_candidates"):  # these two are shown by their "stack" event
        text = m.content if isinstance(m.content, str) else "\n".join(  # pictures are shown on the X-ray, not here
            x.get("text", "") for x in m.content if isinstance(x, dict))
        tail = text if len(text) <= 4000 else "… " + text[-4000:]
        return [{"type": "step", "kind": "output", "title": "Sub-agent report" if m.name == "task" else f"{m.name} output", "body": tail, "lang": ""}]
    return []


def activity(m, review, edits):
    """-> UI-only events: "call" when the model asks for a tool, "result" when that tool answers, paired by the call id.
    edits = edit events not yet claimed by a result (the matching one is removed)."""
    if m.type == "ai":
        out = []
        for c in getattr(m, "tool_calls", None) or []:
            a = c.get("args") or {}
            if c["name"] != "write_todos":
                out.append({"type": "call", "id": c["id"], "tool": c["name"], "box": a.get("box"), "canal_id": a.get("canal_id"),
                            "brief": (a.get("description") or "")[:240] if c["name"] == "task" else None,
                            "code": (a.get("command") if c["name"] == "execute" else a.get("content") if c["name"] == "write_file" else None),
                            "path": a.get("file_path") if c["name"] == "write_file" else None,
                            "points": a.get("points") or a.get("polygon"), "reason": a.get("reason"),
                            "at": [a.get("x"), a.get("y")] if a.get("x") is not None else None})
        return out
    if m.type == "tool" and m.name != "write_todos":
        parts = m.content if isinstance(m.content, list) else [{"text": str(m.content)}]
        text = next((x.get("text", "") for x in parts if isinstance(x, dict) and x.get("text")), "")
        e = next((e for e in edits if e["tool"] == m.name and text.startswith(e["text"])), None)
        if e:
            edits.remove(e)
        bad = e["status"] == "rejected" if e else text.startswith(("Rejected", "Not recorded", "Error"))
        if m.name == "task":
            text = m.text
        if m.name == "task" and (m.status != "success" or not findings(text, review.result["canals"])):
            bad = True
            text = "Incomplete engineering report. " + text
        return [{"type": "result", "id": m.tool_call_id, "status": "rejected" if bad else "ok", "text": text[:8000],
                 "edit": e, "calls": min(review.calls, review.BUDGET), "budget": review.BUDGET}]
    return []


def latest_skill_script(d):
    """The script that produced the case result: the agent's adapted copy, else the seed skill."""
    p = os.path.join(d, "trace.py")  # a copy the agent adapted, if any
    return p if os.path.exists(p) else os.path.join(SKILLS, "canal-trace", "trace.py")


def clear_case(d):
    shutil.rmtree(d, ignore_errors=True)
