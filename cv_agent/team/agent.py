"""Deep agent that writes and runs CV code on one premolar case, inside a Docker sandbox.

Host folders:  cv_agent/skills/ (read by the agent at /skills/, mounted read-only in the sandbox)
               cv_agent/memory/AGENTS.md (lessons from dentist feedback, at /memories/AGENTS.md)
               cv_agent/cases/<id>/ (inputs, outputs, transcript - patient data, git-ignored)
"""
import copy
from metrics import export
from masks import mask_review
from metrics import measure
from team import team
import json
import os
import shutil
import subprocess
import uuid

import numpy as np
from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import DeleteResult, EditResult, FileUploadResponse, WriteResult
from PIL import Image

from team.agent_tools import limit_images, retry_loops
from team.llm import chat_model, claude_model, nvidia_model, openrouter_model
from team.classify import MODEL, classify, compare
from metrics.plan import facts
from tracing.review import Reviewer
from team.run_budget import background, EXPLORE
from tracing.states import Board
from team.orchestrator import Orchestrator
from team.sandbox import DockerSandbox

from paths import CV as HERE
from paths import CASES, MEMORY, SKILLS

PLAN = ["Trace the canals with every method", "Trace the canals, root by root", "Measure and export"]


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


def build_agent(sandbox, review, public=False):
    claude = claude_model()
    # limit_images / retry_loops work around small contexts and broken replies of non-Claude models. Claude needs neither, and it
    # rejects a history that was rewritten after it had reasoned over it.
    weak = [] if claude else [limit_images, retry_loops]
    model = claude or nvidia_model(public) or openrouter_model() or chat_model()
    routes = {"/skills/": ReadOnlyBackend(SKILLS, virtual_mode=True),
              "/memories/": ReadOnlyBackend(MEMORY, virtual_mode=True)}
    return team.build(sandbox, review, model, weak, routes)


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


def _report(d, review, rows, status, blocker, stopped):
    """decision.md, written by code: what to check, the numbers, the edits"""
    lines = ["# Canal traces (AI agent team, not validated)", ""]
    if stopped:
        lines += ["Stopped by the dentist: nothing below was fully reviewed.", ""]
    elif blocker:
        lines += [f"Unfinished: {blocker}.", ""]
    lines += ["## To check", ""]
    flags = [f"- {cid}: {state}. {why}".rstrip() for cid, (state, why) in status.items() if state != "reviewed"]
    flags += [f"- {r['id']}: not reviewed." for r in rows if r["id"] not in status]
    lines += flags or ["- nothing flagged"]
    lines += ["", "## Measurements (estimates from one film)", "",
              "| Canal | Root | Length mm | Working length mm | Curvature | Width px (orifice/middle/apical) | Dark line % |",
              "|---|---|---|---|---|---|---|"]
    dash = lambda v: "-" if v is None else v  # noqa: E731
    for r in rows:
        w = "/".join(str(dash(r["width_px"][k])) for k in ("orifice", "middle", "apical"))
        lines.append(f"| {r['id']} | {r['root']} | {dash(r['length_mm'])} | {dash(r['working_length_est_mm'])} | "
                     f"{r['schneider_deg']} deg {r['curvature']} | {w} | {r['support_pct']} |")
    lines += ["", "## Edits the agents made", ""] + ([f"- {x}" for x in review.changes] or ["- none"])
    with open(os.path.join(d, "decision.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n" + facts(d))


def _finish(d, review, stopped):
    """measure and export whatever there is, also after a stop or a failure"""
    status = {} if stopped else review.board.status()
    blocker = review.board.done_blocker()
    rows = measure.sync(review)
    export.write(review, status)
    for canal in review.result["canals"]:
        state, why = status.get(canal["id"], ("unreviewed", ""))
        canal["review"] = {"status": state, "why": why}
    review.result["review_status"] = ("pending_retrace" if review.pending_mask else
                                      "unreviewed" if stopped or blocker or not review.result["canals"] else
                                      "reviewed" if all(c["review"]["status"] == "reviewed" for c in review.result["canals"]) else
                                      "flagged")
    review._save()
    _report(d, review, rows, status, blocker, stopped)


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

        review.budget = budget
        # tracing only for now; OUTLINE_STAGE=1 brings the outline phase back
        review.board = Board([x["root"] for x in base["roots"]], outline=os.environ.get("OUTLINE_STAGE") == "1")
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
        seen, names, jobs, n, unclaimed, state_was = {}, {}, {}, 1, [], None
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
            if not (stop and stop()):
                agent = build_agent(sb, review, public)
                review.track_attempts(n)
                first = review._seen("Trace this tooth. Roots: " + json.dumps([x["root"] for x in base["roots"]]) + ". " +
                                     review.summary() + "\n" + facts(d) + claim)
                yield {"type": "todos", "todos": [dict(x, status=("completed", "in_progress", "pending")[i])
                                                  for i, x in enumerate(todos)]}
                # subgraphs=True: the steps of a subagent (several may run in parallel) arrive live, under their own namespace
                for ns, state in agent.stream({"messages": [{"role": "user", "content": first}]},
                                              stream_mode="values", subgraphs=True, config={"recursion_limit": 1000}):
                    if stop and stop():  # the dentist pressed Stop: keep what was done so far
                        yield {"type": "step", "kind": "output", "title": "warning", "lang": "",
                               "body": "Stopped by the dentist. The traces so far are kept and exported, unreviewed."}
                        break
                    msgs = state.get("messages", [])
                    if ns and ns not in names and msgs:  # a subagent's first message is the job the orchestrator gave it
                        names[ns] = jobs.get(str(msgs[0].content), "subagent")
                    who = names.get(ns)
                    halt_reason = None
                    for m in msgs[seen.get(ns, 0):]:
                        log.write(json.dumps({"agent": who, "type": m.type, "content": str(m.content),
                                              "tool_calls": getattr(m, "tool_calls", None)}, default=str) + "\n")
                        if m.type == "ai":
                            for call in getattr(m, "tool_calls", None) or []:
                                if call["name"] == "task":
                                    jobs[call["args"].get("description", "")] = call["args"].get("subagent_type")
                                halt_reason = orchestrator.observe(call, who) or halt_reason
                        yield from ({**e, "agent": who or "orchestrator"} for e in describe(m))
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
                    now = (tuple(review.board.state.items()), tuple(review.board.rounds.items()))
                    if now != state_was:  # a hand-in is progress
                        state_was = now
                        orchestrator.progress()
                    if halt_reason:
                        yield {"type": "step", "kind": "output", "title": "Review stopped: repetition", "lang": "",
                               "body": halt_reason + " Saving available findings."}
                        break
        except Exception as e:  # loop, full context, model server error: keep what was done, don't lose the run
            yield {"type": "step", "kind": "output", "title": "warning", "lang": "",
                   "body": f"The agent stopped early ({type(e).__name__}: {str(e)[:300]}). Its edits so far are kept."}
        yield from updates()
        _finish(d, review, bool(stop and stop()))
        blocker = review.board.done_blocker()
        yield {"type": "step", "kind": "output", "title": "Review finished", "lang": "",
               "body": "Unfinished: " + blocker + "." if blocker else
                       "Flagged for the dentist: " + "; ".join(f"{c['id']} {c['review']['why']}".strip() for c in review.result["canals"]
                                                               if c["review"]["status"] != "reviewed") + "."
                       if review.result["review_status"] == "flagged" else "Every root passed review."}
        if not blocker:
            yield {"type": "todos", "todos": [{"content": c, "status": "completed"} for c in PLAN]}
        try:
            _download_case(sb, d, (".py",))
        except (TimeoutError, subprocess.TimeoutExpired):
            pass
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
                            "to": a.get("subagent_type") if c["name"] == "task" else None,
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
        if m.name == "task":
            text = m.text
        bad = e["status"] == "rejected" if e else m.status == "error" or text.startswith(("Rejected", "Not recorded", "Error"))
        return [{"type": "result", "id": m.tool_call_id, "status": "rejected" if bad else "ok", "text": text[:8000],
                 "edit": e, "calls": min(review.calls, review.BUDGET), "budget": review.BUDGET}]
    return []


def latest_skill_script(d):
    """The script that produced the case result: the agent's adapted copy, else the seed skill."""
    p = os.path.join(d, "trace.py")  # a copy the agent adapted, if any
    return p if os.path.exists(p) else os.path.join(SKILLS, "canal-trace", "trace.py")


def clear_case(d):
    shutil.rmtree(d, ignore_errors=True)
