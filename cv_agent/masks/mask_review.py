"""One explicit decision per root. Stage edits together, validate one retrace, then publish."""
import copy
import json
import re
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from openai import APITimeoutError, LengthFinishReasonError
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, ValidationError

from masks import mask_evidence
from masks import mask_flood
from masks import mask_code
from masks import mask_search
from team.run_budget import background
from team.model_output import output_problem

PALETTE = np.array([[0, 0, 0], [200, 200, 200], [40, 140, 40], [230, 60, 230], [80, 220, 230],
                    [60, 60, 230], [250, 220, 40], [230, 50, 50], [140, 60, 170], [255, 140, 0]], np.uint8)


class Check(BaseModel):
    root: int
    action: Literal["keep", "extend", "flood", "refine", "add", "erase", "uncertain"]
    reason: str = Field(min_length=5, max_length=600)
    canal: str | None = None
    tip: tuple[int, int] | None = None
    polygon: list[tuple[int, int]] = Field(default_factory=list, max_length=24)
    label: Literal["tooth", "pulp"] = "tooth"


class Assessment(BaseModel):
    roots: list[Check]


def root_boxes(review):
    h, w = review.gray.shape
    boxes = {}
    for root in review.result["roots"]:
        ends = [c["centreline"][-1] for c in review.result["canals"] if c["root"] == root["root"]]
        points = np.asarray(ends or [review.result["axis"]["apex_xy"]])
        pad = 230
        boxes[root["root"]] = np.r_[np.maximum(0, points.min(0) - pad),
                                    np.minimum([w, h], points.max(0) + pad)].astype(int).tolist()
    return boxes


class Tip(BaseModel):
    root: int
    tip: tuple[int, int] | None
    evidence: str = Field(min_length=5, max_length=450)


class Landmarks(BaseModel):
    roots: list[Tip]


def parse_roots(reply, schema, ids):
    """Accept a single JSON answer. Never log the model's raw image commentary."""
    raw = reply.text.strip()
    if not raw:
        raise ValueError("Empty model response.")
    if getattr(reply, "response_metadata", {}).get("finish_reason") == "length":
        raise ValueError("Model response was cut off.")
    # Ignore reasoning outside the answer, but never salvage individual roots from broken JSON.
    raw = raw.rsplit("</think>", 1)[-1].strip()
    start = re.search(r"[\[{]", raw)
    if not start:
        raise ValueError("No JSON in model response.")
    try:
        data, end = json.JSONDecoder().raw_decode(raw, start.start())
    except json.JSONDecodeError:
        raise ValueError("Malformed JSON in model response.") from None
    if re.search(r"[\[{}\]]", raw[end:]):
        raise ValueError("Ambiguous JSON in model response.")
    if isinstance(data, list):
        data = {"roots": data}
    try:
        items = schema.model_validate(data).roots
    except ValidationError as exc:
        problem = exc.errors(include_input=False)[0]
        field = ".".join(map(str, problem["loc"]))
        raise ValueError(f"Invalid {field} ({problem['type']}).") from None
    if len(items) != len(ids) or {item.root for item in items} != set(ids):
        raise ValueError(f"Expected one entry per root {sorted(ids)}.")
    return items


def request_roots(review, model, content, schema, boxes, landmarks=None):
    """Reserve time for recovery without moving the shared exploration or planning deadlines."""
    locating = schema is Landmarks
    stage = "Root localization" if locating else "Mask comparison"
    deadline = 70 if locating else 125
    budget = review.budget
    roots = [{"root": k, "action": "compare", "reason": v["evidence"], "box": boxes[k], **v}
             for k, v in (landmarks or {}).items()]
    issue = ""
    for attempt in range(2):
        if budget.stop():
            raise TimeoutError(f"{stage} stopped by user.")
        remaining = budget.left(deadline)
        if remaining < 3:
            raise TimeoutError(f"{stage} timed out. {issue}".strip())
        seconds = 100 if budget.open_ended else min(remaining, 26 if not attempt else 32)
        end = budget.within(deadline, seconds)
        label = f"{stage} (attempt {attempt + 1}/2, up to {int(seconds)}s)."
        yield {"type": "mask_review", "review": {"status": "checking", "roots": roots,
               "message": f"{label} {issue}".strip()}}
        if budget.stop():
            raise TimeoutError(f"{stage} stopped by user.")
        options = {}
        # Keep these two short JSON calls separate from the planner's generation settings.
        if getattr(model, "model_name", "") == "deepseek/deepseek-v4.1-flash-1017":
            options = dict(timeout=seconds, max_completion_tokens=None if budget.open_ended else (3000 if locating else 4500),
                           extra_body={"reasoning": {"effort": "medium"}},
                           response_format={"type": "json_object"})
        message = HumanMessage(content=content)
        future = background(lambda m=message, kw=options: model.invoke([m], **kw))
        try:
            reply = budget.wait(future, end, timeout=seconds)
        except LengthFinishReasonError:
            issue = "Response exceeded its length limit. Return only the requested concise JSON."
            content = [*content, {"type": "text", "text": issue}]
            continue
        except (TimeoutError, APITimeoutError):
            if budget.stop():
                raise TimeoutError(f"{stage} stopped by user.") from None
            issue = f"Attempt {attempt + 1} timed out."
            continue
        try:
            problem = output_problem(reply)
            if problem:
                raise ValueError(problem)
            items = parse_roots(reply, schema, boxes)
            if not locating:
                if any(not c.reason.strip() for c in items):
                    raise ValueError("Missing reason for root decision.")
                conflict = [c.root for c in items if landmarks[c.root]["gap"] > 6 and c.action == "keep"]
                if conflict:
                    raise ValueError(f"Root(s) {conflict} have a landmark outside the mask. Correct or mark uncertain.")
            return items
        except ValueError as error:
            issue = str(error)
            content = [*content, {"type": "text", "text": f"Previous reply failed validation. {issue} "
                       f"Return only valid JSON for roots {sorted(boxes)}."}]
    raise ValueError(f"{stage} failed. {issue} The outline remains unverified.")


def locate(review, model, boxes):
    """Collect a film-only landmark before exposing the model to segmentation or canal endpoints."""
    content = [{"type": "text", "text": """Locate the outer tip of each named root using the X-ray only.
Follow both outside margins until they meet. The left half shows contrast enhancement and the right half
shows the same crop with full-image grid coordinates. Do not assume the tip is at the center.
Use the film rather than traces or model overlays. If the root margins are cropped, obscured or do not clearly
converge, return null. The radiographic apex is not proof of the location of the foramen or constriction.
Return only JSON with one item per root: {"roots":[{"root":1,"tip":[x,y],"evidence":"describe both margins"}]}.
Use null for the tip if the margins cannot be followed. Coordinates must use the grid, not crop pixels."""}]
    for root, box in boxes.items():
        content.extend([{"type": "text", "text": f"Root {root}, full-image crop {box}"},
                        {"type": "image", "base64": review.picture(box, blind=True), "mime_type": "image/jpeg"}])
    if not boxes:
        raise ValueError("No roots to assess")
    content.append({"type": "text", "text": f"Include exactly roots {sorted(boxes)}. Use integer pixel "
                    "coordinates and a short sentence of evidence per root. Return JSON only."})
    try:
        tips = yield from request_roots(review, model, content, Landmarks, boxes)
    except (ValueError, TimeoutError):
        if len(boxes) < 2 or review.budget.stop():
            raise
        yield {"type": "step", "kind": "output", "title": "Localizing roots separately", "lang": "",
               "body": "The combined localization did not complete. Retrying each root with its own crop."}
        tips = []
        for root, box in boxes.items():
            if review.budget.stop():
                raise TimeoutError("Root localization stopped by user.")
            one = [{"type": "text", "text": f"Locate root {root}'s outer tip on the film. Return only "
                    '{"roots":[{"root":' + str(root) + ',"tip":[x,y],"evidence":"brief margins"}]}. '
                    "Use full-image integer coordinates or null if unclear."},
                   {"type": "image", "base64": review.picture(box, blind=True), "mime_type": "image/jpeg"}]
            tips.extend((yield from request_roots(review, model, one, Landmarks, {root: box})))
    distance = cv2.distanceTransform((~review.tooth).astype(np.uint8), cv2.DIST_L2, 5)
    findings = {}
    for item in tips:
        l, top, right, bottom = boxes[item.root]
        if not item.tip or not (l <= item.tip[0] < right and top <= item.tip[1] < bottom):
            raise ValueError(f"Root {item.root} tip could not be localized in its crop.")
        x, y = item.tip
        findings[item.root] = {"tip": item.tip, "gap": round(float(distance[y, x]), 1), "evidence": item.evidence}
    return findings


def assess(review, model, boxes, landmarks, sheets, feedback="", focus=None, floods=None, refined=None):
    """Use the current image and labeled crops. Never turn a missing answer into acceptance."""
    ids = set(boxes)
    if not ids:
        raise ValueError("No roots to assess")
    prompt = """Inspect segmentation only. Each picture shows the original on the left and the same area
on the right with the tooth outline in blue, pulp in red, traces and full-image pixel coordinates.
Compare the root boundary to the film beyond every tip. A canal endpoint is not proof of the apex.
Return ONLY JSON with one item per root, e.g. {"roots":[{"root":1,"action":"keep","reason":"visible evidence"}]}.
Actions: keep if outline fits, uncertain if unreadable, extend for a clearly missing tip (include "canal":"C1"
and "tip":[x,y] in full-image pixels), add or erase for a local defect (include "label":"tooth" or "pulp"
and a tight "polygon":[[x,y],...]). For each explain the image evidence and location. Never guess.
Root numbers and measured endpoints: """ + review.summary()
    prompt += ("\nIndependent film-only tip estimates, with distance outside the mask in pixels: " + str({k: (v["tip"], v["gap"]) for k, v in landmarks.items()})
               + ". Verify both margins near each point. If the mask is short, correct the whole missing shape. "
               "Prefer a tight polygon when the missing section is wide or curved. If the estimate conflicts with "
               "the image, choose uncertain. Do not accept an outline just because a canal stops inside it.")
    if feedback:
        prompt += ("\nThe previous batch was rolled back. " + feedback +
                   " Inspect the affected margins again. Do not repeat the failed edit or work around "
                   "the image check. Return all roots. Choose uncertain if the evidence conflicts.")
    if sheets:
        prompt += (" Each evidence sheet uses the same crop as its labeled grid. Compare CLAHE and the root outline filter "
                   "with both original margins. Bright arcs are intensity drops near the existing mask, "
                   "so this filter is mask-guided and cannot independently confirm a tip. Gaps are inconclusive. Cyan is the original outline. Yellow arrows suggest local "
                   "normal displacements to nearby edges, not confirmed anatomy. Canal filters highlight dark "
                   "lines, not outer margins. Use agreement with the original film to refine the tip or polygon. "
                   "Use full-image grid coordinates, never sheet pixels. Explain any disagreement in the reason.")
    if floods:
        prompt += (" Green on each flood preview is a connected extension computed from film intensities. "
                   "Cyan is the original mask. Prefer action flood when the entire green shape matches both "
                   "visible margins and covers the tip. A flood can leak, leave holes or stop short. "
                   "If incomplete, use the original film to propose a better polygon or choose uncertain. "
                   "Never approve a flood solely because it reaches the estimate.")
    if refined:
        prompt += (" An additional automatic candidate is labeled refine. It may come from MedSAM or image processing. Compare it to the original X-ray "
                   "and flood. Choose action refine only if the green addition follows both visible margins "
                   "without leakage. Explain your choice. Neither computed result proves the tip.")
    pictures = [] if focus else review._seen("Overview")
    marks = getattr(review, "outline_marks", [])
    if marks:
        prompt += (" The doctor flagged these full-image points on the original segmentation: "
                   + json.dumps(marks) + ". Missing means suspected missing tooth, excess means suspected "
                   "over-segmentation. Inspect these sites even when the tip is inside. Use the film to "
                   "derive an edit polygon or extension, never paint a point blindly. Address relevant marks "
                   "in your reason. If evidence conflicts, choose uncertain.")
        h, w = review.gray.shape
        centers = []
        for mark in marks:
            x, y = mark["x"], mark["y"]
            if len(centers) >= 4 or any(abs(x-a)<85 and abs(y-b)<85 for a,b in centers):
                continue
            centers.append((x,y))
            pictures += review._seen(f"Doctor flagged {mark['kind']} at ({x},{y})",
                                     [max(0,x-125),max(0,y-125),min(w,x+125),min(h,y+125)])
    if focus:
        prompt += (" Reinspect only roots " + str(sorted(boxes)) +
                   ". First trace each outside margin independently on the magnified unmarked film. "
                   "Then compare their convergence to the labeled crop. Describe both margins and any "
                   "alternative boundary. Propose a correction only if supported. Otherwise say uncertain.")
        for root, crop in focus.items():
            pictures.extend([{"type": "text", "text": f"Root {root} magnified unmarked film {crop}"},
                             {"type": "image", "base64": review.picture(crop, blind=True), "mime_type": "image/jpeg"}])
    for root, box in boxes.items():
        pictures += review._seen(f"Root {root}, crop {box}", box)
        apex = mask_evidence.apex_crop(review, box)
        if apex:
            pictures.extend([{"type":"text","text":f"Root {root} minimum-path filter, same grid as crop. "
                             "Trace dark ridges around the apex and compare their continuity to the raw film. "
                             "Gray padding is unavailable data. A dark ridge alone cannot confirm the boundary."},
                             {"type":"image","base64":apex,"mime_type":"image/jpeg"}])
        if root in sheets:
            pictures.extend([{"type": "text", "text": f"Root {root} original mask and filter evidence"},
                             {"type": "image", "base64": sheets[root], "mime_type": "image/jpeg"}])
        if floods and root in floods:
            pictures.extend([{"type": "text", "text": f"Root {root} flood proposal. " + landmarks[root]["flood"]},
                             {"type": "image", "base64": floods[root][1], "mime_type": "image/jpeg"}])
        if refined and root in refined:
            pictures.extend([{"type": "text", "text": f"Root {root} refine candidate (automatic)"},
                             {"type": "image", "base64": refined[root][1], "mime_type": "image/jpeg"}])
    content = [{"type": "text", "text": prompt}, *pictures]
    return (yield from request_roots(review, model, content, Assessment, boxes, landmarks))


def reconsider(review, model, boxes, landmarks, sheets, checks, floods, refined):
    subset = {c.root: boxes[c.root] for c in checks if c.action == "uncertain"}
    if not subset or review.budget.stop() or review.budget.left(100) < 6:
        return checks
    focus = {}
    h, w = review.gray.shape
    for root in subset:
        x, y = landmarks[root]["tip"]
        pad = min(175, 90 + int(landmarks[root]["gap"]))
        focus[root] = [max(0, x-pad), max(0, y-pad), min(w, x+pad), min(h, y+pad)]
    names = ", ".join(map(str, subset))
    yield {"type": "call", "id": "outline-focus", "tool": "focus_outline",
           "box": next(iter(focus.values())), "reason": f"Magnifying root(s) {names}"}
    status = "ok"
    try:
        revised = yield from assess(review, model, subset, {k: landmarks[k] for k in subset},
                                    sheets, focus=focus, floods=floods, refined=refined)
        by_root = {c.root: c for c in revised}
        checks = [by_root.get(c.root, c) for c in checks]
        text = " ".join(f"Root {c.root}: {c.action}. {c.reason}" for c in revised)
    except Exception as error:
        status = "rejected"
        text = f"Second look unavailable ({type(error).__name__}). Keeping original findings."
    yield {"type": "result", "id": "outline-focus", "status": status,
           "text": text, "calls": review.calls, "budget": review.BUDGET, "edit": None}
    return checks


def outlines(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.approxPolyDP(c, 1.5, True)[:, 0, :].tolist() for c in cs if cv2.contourArea(c) > 5]


def publish(review, original, tooth):
    d = Path(review.d)
    added = (review.tooth & ~tooth) | ((review.mask == 7) & (original != 7))
    removed = (tooth & ~review.tooth) | ((review.mask != 7) & (original == 7))
    delta = np.zeros((*original.shape, 4), np.uint8)
    delta[added] = [42, 232, 166, 215]
    delta[removed] = [255, 90, 105, 215]
    rgba = np.dstack([PALETTE[review.mask], np.where(review.mask > 0, 110, 0).astype(np.uint8)])
    (d / "layers").mkdir(exist_ok=True)
    prefix = f"layers/mask_v{review.revision}"
    for name, pixels in (("mask_ai.png", rgba), (prefix + ".png", rgba), (prefix + "_diff.png", delta)):
        if not cv2.imwrite(str(d / name), cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGRA)):
            raise OSError("Failed to save segmentation layer")
    np.save(d / "mask_ai.npy", review.mask)
    np.save(d / "tooth_ai.npy", review.tooth.astype(np.uint8))
    url = f"/api/cases/{d.name}/{prefix}"
    return {"url": url + ".png", "diff": url + "_diff.png", "added": int(added.sum()), "removed": int(removed.sum()),
            "outlines": outlines(review.tooth), "pulp": outlines((review.mask == 7) & review.tooth)}


class EditRejected(ValueError):
    """A proposed edit failed before retracing or publishing."""


def apply_checks(review, checks, boxes, landmarks, floods=None, refined=None, *, finalize=False):
    # No writes to the working case or training labels. A rejected batch leaves every original pixel intact.
    staged = copy.copy(review)
    staged.mask, staged.tooth = review.mask.copy(), review.tooth.copy()
    staged.changes, staged.result = list(review.changes), copy.deepcopy(review.result)
    staged.staging = True
    entries = []
    for check in checks:
        entry = {"root": check.root, "box": boxes[check.root], "action": check.action, "reason": check.reason}
        entry.update(landmarks[check.root])
        entries.append(entry)
        if check.action == "uncertain":
            continue
        if check.action == "keep":
            staged.changes.append(f"mask: root {check.root} unchanged. {check.reason}")
            continue
        x0, y0, x1, y1 = boxes[check.root]
        before_tooth = staged.tooth[y0:y1,x0:x1].copy()
        if check.action in ("flood", "refine"):
            candidates = refined if check.action == "refine" else floods
            if not candidates or check.root not in candidates:
                raise EditRejected(f"Root {check.root} has no {check.action} proposal.")
            pixels = candidates[check.root][0]
            x, y, right, bottom = boxes[check.root]
            local = staged.tooth[y:bottom, x:right]
            labels = staged.mask[y:bottom, x:right]
            tx, ty = landmarks[check.root]["tip"]
            dist = cv2.distanceTransform((~pixels).astype(np.uint8), cv2.DIST_L2, 5)
            if dist[ty-y, tx-x] > 6 or np.any(pixels & (local | ~np.isin(labels, (0, 2)))):
                raise EditRejected(f"Root {check.root} {check.action} stops short or overlaps another edit.")
            if not (cv2.dilate(local.astype(np.uint8), np.ones((3,3), np.uint8)) & pixels).any():
                raise EditRejected(f"Root {check.root} {check.action} is detached.")
            before = cv2.connectedComponents((~local).astype(np.uint8))[0]
            after = cv2.connectedComponents((~(local | pixels)).astype(np.uint8))[0]
            if after > before:
                raise EditRejected(f"Root {check.root} {check.action} encloses unsupported pixels. Inspect the margins.")
            local[pixels] = True
            labels[pixels] = 1
            staged.pending_mask = True
            outcome = f"{check.action} added {int(pixels.sum())} pixels"
            staged.changes.append(f"Root {check.root}: {outcome}. {check.reason}")
        elif check.action == "extend":
            c = staged._canal(check.canal)
            if not c or c["root"] != check.root or not check.tip:
                raise ValueError(f"Root {check.root} needs its own canal ID and tip")
            outcome = staged.extend_root(check.canal, *check.tip, check.reason)
        else:
            outcome = staged.edit_mask(check.action, check.label, check.polygon, check.reason)
        if outcome.startswith("Rejected"):
            raise EditRejected(f"Root {check.root}. {outcome}")
        try:
            mask_flood.check_shape(before_tooth, staged.tooth[y0:y1,x0:x1] & ~before_tooth)
        except ValueError as exc:
            raise EditRejected(f"Root {check.root}. {exc}") from None
        entry["change"] = outcome.split(". Call")[0]
    uncertain = [c for c in checks if c.action == "uncertain"]
    if uncertain and not (finalize and staged.pending_mask):
        message = " ".join(f"Root {c.root} remains uncertain. {c.reason}" for c in uncertain)
        record = {"status": "unresolved", "message": message, "roots": entries}
        if staged.pending_mask:
            delta = staged.mask != review.mask
            if delta.any() and delta.sum() <= 0.1 * review.tooth.sum():
                preview = cv2.cvtColor(review.gray, cv2.COLOR_GRAY2BGR)
                preview[delta & (staged.mask != 0)] = (120, 230, 45)
                preview[delta & (staged.mask == 0)] = (60, 60, 255)
                path = Path(review.d) / "maps" / "outline_draft.png"
                path.parent.mkdir(exist_ok=True)
                if cv2.imwrite(str(path), preview):
                    record["draft_url"] = f"/api/cases/{path.parent.parent.name}/maps/{path.name}"
        review.mask_open = True
        review.result["mask_review"] = record
        review._save()
        return record
    unresolved = {c.root for c in uncertain}
    if unresolved:
        # Avoid extending into a disputed root when adjacent crops overlap.
        yy, xx = np.nonzero(staged.mask != review.mask)
        def distance(root):
            x, y = landmarks[root]["tip"]
            return np.hypot(xx-x, yy-y)
        edited = [c.root for c in checks if c.action not in ("keep", "uncertain")]
        nearest = np.minimum.reduce([distance(k) for k in edited])
        if any(np.any(distance(k) <= nearest) for k in unresolved):
            raise ValueError("Proposed edit overlaps an uncertain root.")
    remaining = cv2.distanceTransform((~staged.tooth).astype(np.uint8), cv2.DIST_L2, 5)
    for root, landmark in landmarks.items():
        x, y = landmark["tip"]
        if root not in unresolved and remaining[y, x] > 6:
            raise EditRejected(f"Root {root} still misses the independent tip estimate. The outline remains unverified.")
    if staged.pending_mask:
        if np.count_nonzero(staged.mask != review.mask) > 0.1 * review.tooth.sum():
            raise ValueError("Combined changes exceed 10% of the tooth")
        if not np.any(staged.mask != review.mask):
            raise ValueError("The proposed changes cancel out")
        if review.budget.stop():
            raise ValueError("Stopped before retracing")
        status = staged.retrace()
        if not status.startswith("Tracer re-run"):
            raise ValueError(status)
        staged.result["mask_view"] = publish(staged, review.mask, review.tooth)
    staged.staging = staged.mask_open = False
    staged.result["mask_review"] = {"status": "corrected" if staged.revision else "unchanged", "roots": entries}
    if unresolved:
        staged.mask_open = True
        staged.result["mask_review"].update(status="unresolved", partial=True,
            message="Supported corrections applied and retraced. " +
                    " ".join(f"Root {c.root} remains uncertain. {c.reason}" for c in uncertain))
    review.__dict__.update(staged.__dict__)
    review._save()
    return review.result["mask_review"]


def revise_unresolved(review, model, boxes, landmarks, sheets, floods, refined, checks):
    """Give the programmer the visual review, then review only newly generated candidates."""
    pending = [c for c in checks if c.action == "uncertain" and landmarks[c.root]["gap"] > 6]
    if not pending or review.budget.stop() or review.budget.left(106) < 10:
        return checks
    targets = [c.root for c in pending]
    feedback = " ".join(f"Root {c.root}: {c.reason}" for c in pending)
    yield {"type":"call", "id":"mask-revision", "tool":"revise_mask", "box":boxes[targets[0]],
           "reason":feedback}
    changes = {}
    try:
        trial = {k: dict(landmarks[k]) for k in targets}
        proposed = yield from mask_code.propose(review, model, boxes, trial, floods, targets,
                                                feedback=feedback, previous=refined)
        if proposed and not review.budget.stop():
            subset = {k:boxes[k] for k in proposed}
            decisions = yield from assess(review, model, subset, {k:trial[k] for k in subset},
                                          sheets, floods=floods, refined=proposed)
            for c in decisions:
                landmarks[c.root] = trial[c.root]
                refined[c.root] = proposed[c.root]
                changes[c.root] = c
        text = " ".join(f"Root {k}: {c.action}. {c.reason}" for k,c in changes.items())
        text = text or "No new correction passed the checks. Earlier findings retained."
    except Exception as exc:
        text = f"Additional review unavailable ({type(exc).__name__}). Earlier findings retained."
    yield {"type":"result", "id":"mask-revision", "status":"ok", "text":text,
           "calls":review.calls, "budget":review.BUDGET, "edit":None}
    return [changes.get(c.root, c) for c in checks]


def automatic_search(review, model, boxes, landmarks, sheets, floods, refined, checks):
    targets = [c.root for c in checks if c.action == "uncertain" and landmarks[c.root]["gap"] > 6]
    if not targets or review.budget.stop() or review.budget.left(125) < 6:
        return checks
    yield {"type":"call", "id":"mask-search", "tool":"search_mask", "box":boxes[targets[0]]}
    candidates, notes, updates = {}, [], {}
    for k in targets:
        if review.budget.stop() or review.budget.left(125) < 4:
            break
        try:
            candidate, note = mask_search.search(review, k, boxes[k], landmarks[k]["tip"],
                                                 refined[k][0] if k in refined else None)
            notes.append(f"Root {k}. {note}.")
            if candidate:
                pixels, encoded, url = candidate
                candidates[k] = pixels, encoded
                landmarks[k]["automatic_url"] = url
        except (ValueError, OSError, cv2.error) as exc:
            notes.append(f"Root {k} search unavailable ({type(exc).__name__}).")
    if candidates and not review.budget.stop():
        try:
            subset = {k:boxes[k] for k in candidates}
            decisions = yield from assess(review, model, subset, {k:landmarks[k] for k in subset},
                                          sheets, floods=floods, refined=candidates)
            for c in decisions:
                if c.action in ("refine", "flood", "extend", "add", "erase"):
                    updates[c.root] = c
                    if c.action == "refine":
                        refined[c.root] = candidates[c.root]
                notes.append(f"Root {c.root} decision: {c.action}.")
        except Exception as exc:
            notes.append(f"Comparison unavailable ({type(exc).__name__}).")
    yield {"type":"result", "id":"mask-search", "status":"ok", "text":" ".join(notes),
           "calls":review.calls, "budget":review.BUDGET, "edit":None}
    return [updates.get(c.root,c) for c in checks]


def run(review, model):
    boxes = root_boxes(review)
    checks = []
    landmarks = {}
    yield {"type": "call", "id": "outline", "tool": "review_outline", "box": None}
    try:
        if getattr(review, "ask_outline", None):
            reply = yield from review.ask_outline()
            review.outline_marks = (reply or {}).get("marks", [])
            if review.budget.stop():
                raise ValueError("Stopped while waiting for canvas input.")
        landmarks = yield from locate(review, model, boxes)
        sheets, floods = {}, {}
        for root, box in boxes.items():
            if review.budget.stop():
                raise ValueError("Stopped before comparing the mask")
            try:
                url, sheets[root], outline_url = mask_evidence.sheet(review, root, box)
                landmarks[root].update(map_url=url, outline_url=outline_url)
            except (cv2.error, OSError, ValueError, KeyError) as error:
                yield {"type": "step", "kind": "output", "title": "Filter evidence unavailable", "lang": "",
                       "body": f"Root {root} ({type(error).__name__}). Continuing with the original crop."}
            if landmarks[root]["gap"] > 6:
                try:
                    pixels, note = mask_flood.grow(review, root, box, landmarks[root]["tip"])
                    landmarks[root]["flood"] = note
                    if pixels is not None:
                        url, encoded = mask_flood.preview(review, root, box, pixels)
                        landmarks[root]["flood_url"] = url
                        floods[root] = pixels, encoded
                    yield {"type": "step", "kind": "output", "lang": "",
                           "title": f"Root {root} flood fill", "body": note}
                except (cv2.error, OSError, ValueError) as error:
                    landmarks[root]["flood"] = f"Flood unavailable ({type(error).__name__})"
        refined = {}
        targets = [k for k, v in landmarks.items() if v["gap"] > 6]
        # The model supplies candidates only. Existing review and retrace own acceptance.
        from masks import medsam
        if targets and medsam.available() and not review.budget.stop():
            for k in targets:
                try:
                    x, y, r, b = boxes[k]
                    gray = review.gray[y:b, x:r].copy()
                    tooth = review.tooth[y:b, x:r].copy().astype(bool)
                    labels = review.mask[y:b, x:r].copy()
                    yy, xx = np.nonzero(tooth)
                    tip = [landmarks[k]["tip"][0] - x, landmarks[k]["tip"][1] - y]
                    if not len(xx):
                        continue
                    prompt_box = [max(0, min(int(xx.min()), tip[0]) - 10),
                                  max(0, min(int(yy.min()), tip[1]) - 10),
                                  min(r-x, max(int(xx.max()), tip[0]) + 11),
                                  min(b-y, max(int(yy.max()), tip[1]) + 11)]
                    candidate = review.budget.wait(background(lambda g=gray, box=prompt_box:
                                                               medsam.predict(g, box)), 100, timeout=45)
                    pixels = mask_code.validate(gray, tooth, tip, candidate, labels, review.tooth.sum()*0.1)
                    url, encoded = mask_flood.preview(review, k, boxes[k], pixels, prefix="medsam")
                    refined[k] = pixels, encoded
                    landmarks[k].update(refined_url=url, refined_pixels=int(pixels.sum()), refined_source="MedSAM")
                    yield {"type": "step", "kind": "output", "title": "MedSAM candidate", "lang": "",
                           "body": f"Root {k}: candidate passed geometric checks and needs image review."}
                except Exception as exc:
                    if isinstance(exc, ValueError):
                        title = "MedSAM proposal rejected"
                        detail = str(exc)[:220] or "Candidate failed validation."
                    else:
                        title = "MedSAM unavailable"
                        detail = type(exc).__name__
                    yield {"type": "step", "kind": "output", "title": title, "lang": "",
                           "body": f"Root {k}: {detail} Continuing outline review."}
        if targets and getattr(review, "code_refinement", False):
            yield {"type": "call", "tool": "refine_mask", "id": "mask-code", "box": boxes[targets[0]]}
            try:
                refined.update((yield from mask_code.propose(review, model, boxes, landmarks, floods,
                                                             [k for k in targets if k not in refined])))
            except Exception as exc:
                yield {"type": "step", "kind": "output", "title": "Code refinement unavailable", "lang": "",
                       "body": f"{type(exc).__name__}: continuing with the remaining outline checks."}
            yield {"type": "result", "id": "mask-code", "status": "ok",
                   "text": f"Code produced candidates for roots {sorted(refined)}." if refined else
                           "No additional candidate passed the checks. Continuing with image review.",
                   "calls": review.calls, "budget": review.BUDGET, "edit": None}
        try:
            checks = yield from assess(review, model, boxes, landmarks, sheets, floods=floods, refined=refined)
        except (ValueError, TimeoutError) as exc:
            if review.budget.stop():
                raise
            yield {"type": "step", "kind": "output", "title": "Continuing outline review", "lang": "",
                   "body": "The combined assessment failed. Reviewing each root separately."}
            checks = []
            for root in boxes:
                if review.budget.stop():
                    raise TimeoutError("Outline review stopped by user.")
                try:
                    checks.extend((yield from assess(review, model, {root: boxes[root]},
                                                     {root: landmarks[root]}, sheets,
                                                     feedback="Give a concise finding for this root only.",
                                                     floods=floods, refined=refined)))
                except (ValueError, TimeoutError) as root_error:
                    checks.append(Check(root=root, action="uncertain", reason=str(root_error)[:600] or str(exc)[:600]))
        try:
            checks = yield from reconsider(review, model, boxes, landmarks, sheets, checks, floods, refined)
        except (ValueError, TimeoutError) as exc:
            if review.budget.stop():
                raise
            yield {"type": "step", "kind": "output", "title": "Outline recheck unavailable", "lang": "",
                   "body": f"{str(exc)[:240]} Continuing with the existing findings."}
        if review.budget.stop():
            raise ValueError("Stopped before applying corrections")
        if any(c.action not in ("keep", "uncertain") for c in checks):
            yield {"type": "mask_review", "review": {"status": "checking", "roots": [
                {"root": c.root, "action": c.action, "reason": c.reason, "box": boxes[c.root], **landmarks[c.root]} for c in checks]}}
        try:
            record = apply_checks(review, checks, boxes, landmarks, floods, refined)
        except EditRejected as error:
            if review.budget.stop() or review.budget.left(100) < 6:
                raise
            feedback = str(error)
            yield {"type": "mask_review", "review": {"status": "checking", "roots": [],
                   "message": "Rechecking the proposed correction. " + feedback}}
            revised = yield from assess(review, model, boxes, landmarks, sheets, feedback, floods=floods, refined=refined)
            if review.budget.stop():
                raise ValueError("Stopped before applying corrections")
            checks = revised
            # A second failed edit still deserves targeted code feedback. Never retry a retrace failure.
            for _ in range(len(checks) + 1):
                try:
                    record = apply_checks(review, checks, boxes, landmarks, floods, refined)
                    break
                except EditRejected as rejected:
                    match = re.match(r"Root (\d+)\b", str(rejected))
                    if not match or review.budget.stop():
                        raise
                    failed = int(match[1])
                    checks = [Check(root=failed, action="uncertain", reason=str(rejected)[:600])
                              if c.root == failed else c for c in checks]
            else:
                raise ValueError("Review could not isolate the rejected edit.")
        if record["status"] == "unresolved" and not review.budget.stop():
            yield {"type": "step", "kind": "output", "title": "Continuing outline review", "lang": "",
                   "body": "The outline is still uncertain. Trying additional image-based corrections and review."}
            revised = checks
            if getattr(review, "code_refinement", False):
                revised = yield from revise_unresolved(review, model, boxes, landmarks, sheets, floods, refined, checks)
            final_checks = yield from automatic_search(review, model, boxes, landmarks, sheets, floods, refined, revised)
            for _ in range(len(final_checks)+1):
                if review.budget.stop():
                    break
                try:
                    record = apply_checks(review, final_checks, boxes, landmarks, floods, refined, finalize=True)
                    break
                except EditRejected as exc:
                    match = re.match(r"Root (\d+)\b", str(exc))
                    if not match:
                        break
                    failed = int(match[1])
                    final_checks = [Check(root=failed, action="uncertain", reason=str(exc)[:600])
                                    if c.root == failed else c for c in final_checks]
                except ValueError as exc:
                    yield {"type":"step", "kind":"output", "title":"Revision rejected", "lang":"",
                           "body":str(exc)[:300]}
                    break
            # Reinspect unresolved roots using the accumulated evidence and rejection reasons.
            # Preserve accepted roots and let the normal staging and retrace checks decide each retry.
            for attempt in range(2):
                pending = [c for c in final_checks if c.action == "uncertain"]
                if record["status"] != "unresolved" or not pending or review.budget.stop():
                    break
                subset = {c.root: boxes[c.root] for c in pending}
                feedback = " ".join(f"Root {c.root}: {c.reason}" for c in pending)
                yield {"type": "step", "kind": "output", "title": "Reinspecting outline", "lang": "",
                       "body": f"Attempt {attempt + 1}: reviewing the original film and previous findings. {feedback}"}
                try:
                    decisions = yield from assess(review, model, subset, {k: landmarks[k] for k in subset},
                                                  sheets, feedback=feedback, floods=floods, refined=refined)
                    replacement = {c.root: c for c in decisions}
                    final_checks = [replacement.get(c.root, c) if c.root in subset else
                                    Check(root=c.root, action="keep", reason="Previously reviewed and retained.")
                                    for c in final_checks]
                    record = apply_checks(review, final_checks, boxes, landmarks, floods, refined, finalize=True)
                except (ValueError, TimeoutError) as exc:
                    final_checks = [Check(root=c.root, action="uncertain", reason=str(exc)[:600] or "Recheck needed.")
                                    if c.root in subset else c for c in final_checks]
                    yield {"type": "step", "kind": "output", "title": "Outline attempt incomplete", "lang": "",
                           "body": str(exc)[:300]}
        text = record.get("message") or ("Corrected and retraced." if review.revision else "Outline checked and left unchanged.")
    except Exception as error:
        text = str(error)[:400] if isinstance(error, (ValueError, TimeoutError)) else f"Outline check failed ({type(error).__name__})"
        record = {"status": "unresolved", "message": text, "roots": [
            {"root": c.root, "action": "verify", "reason": c.reason, "box": boxes[c.root], **landmarks[c.root]} for c in checks]}
        if not record["roots"]:
            record["roots"] = [{"root": k, "action": "verify", "reason": v["evidence"], "box": boxes[k], **v}
                               for k, v in landmarks.items()]
        review.mask_open = True
        review.result["mask_review"] = record
        review._save()
    yield {"type": "mask_review", "review": record}
    yield {"type": "result", "id": "outline", "status": "rejected" if review.mask_open else "ok",
           "text": text, "calls": review.calls, "budget": review.BUDGET, "edit": None}
