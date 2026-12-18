"""One explicit decision per root. Stage edits together, validate one retrace, then publish."""
import copy
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field, ValidationError

from run_budget import background

PALETTE = np.array([[0, 0, 0], [200, 200, 200], [40, 140, 40], [230, 60, 230], [80, 220, 230],
                    [60, 60, 230], [250, 220, 40], [230, 50, 50], [140, 60, 170], [255, 140, 0]], np.uint8)


class Check(BaseModel):
    root: int
    action: Literal["keep", "extend", "add", "erase", "uncertain"]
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


def locate(review, model, boxes):
    """Collect a film-only landmark before exposing the model to segmentation or canal endpoints."""
    content = [{"type": "text", "text": """Locate the outer tip of each named root using the X-ray only.
Follow both outside margins until they meet. The left half shows contrast enhancement and the right half
shows the same crop with full-image grid coordinates. Do not assume the tip is at the center.
Return only JSON with one item per root: {"roots":[{"root":1,"tip":[x,y],"evidence":"describe both margins"}]}.
Use null for the tip if the margins cannot be followed. Coordinates must use the grid, not crop pixels."""}]
    for root, box in boxes.items():
        content.extend([{"type": "text", "text": f"Root {root}, full-image crop {box}"},
                        {"type": "image", "base64": review.picture(box, blind=True), "mime_type": "image/jpeg"}])
    if review.budget.stop() or review.budget.left(48) < 2:
        raise TimeoutError("No time left for independent root localization")
    reply = review.budget.wait(background(lambda: model.invoke([HumanMessage(content=content)])), 48)
    raw = reply.text.strip()
    try:
        tips = Landmarks.model_validate_json(raw[raw.index("{"):raw.rindex("}") + 1]).roots
    except ValueError:
        raise ValueError("No valid film-only landmarks. Check the outline manually.") from None
    if len(tips) != len(boxes) or {x.root for x in tips} != set(boxes):
        raise ValueError("Missing root landmarks. Check the outline manually.")
    distance = cv2.distanceTransform((~review.tooth).astype(np.uint8), cv2.DIST_L2, 5)
    findings = {}
    for item in tips:
        l, top, right, bottom = boxes[item.root]
        if not item.tip or not (l <= item.tip[0] < right and top <= item.tip[1] < bottom):
            raise ValueError(f"Root {item.root} tip could not be localized in its crop.")
        x, y = item.tip
        findings[item.root] = {"tip": item.tip, "gap": round(float(distance[y, x]), 1), "evidence": item.evidence}
    return findings


def assess(review, model, boxes, landmarks):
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
    prompt += ("\nIndependent film-only tip estimates, with distance outside the mask in pixels: " + str(landmarks)
               + ". Verify both margins near each point. If the mask is short, correct the whole missing shape. "
               "Prefer a tight polygon when the missing section is wide or curved. If the estimate conflicts with "
               "the image, choose uncertain. Do not accept an outline just because a canal stops inside it.")
    pictures = review._seen("Overview")
    for root, box in list(boxes.items())[:4]:
        pictures += review._seen(f"Root {root}, crop {box}", box)
    for attempt in range(2):
        if review.budget.stop() or review.budget.left(74) < 3:
            raise TimeoutError("Outline review timed out")
        message = HumanMessage(content=[{"type": "text", "text": prompt}, *pictures])
        reply = review.budget.wait(background(lambda m=message: model.invoke([m])), 74)
        try:
            raw = reply.text.strip()
            checks = Assessment.model_validate_json(raw[raw.index("{"):raw.rindex("}") + 1]).roots
            if len(checks) != len(ids) or {c.root for c in checks} != ids or any(not c.reason.strip() for c in checks):
                raise ValueError("Expected one decision per root")
            conflict = [c.root for c in checks if landmarks[c.root]["gap"] > 6 and c.action == "keep"]
            if conflict:
                prompt += f"\nRoot(s) {conflict} have a landmark outside the mask. Correct the outline or mark uncertain."
                continue
            return checks
        except (ValueError, ValidationError):
            prompt += "\nReturn valid JSON with exactly these root numbers: " + str(sorted(ids))
    raise ValueError("Conflicting or missing root decisions. Verify the outline manually.")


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


def apply_checks(review, checks, boxes, landmarks):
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
            raise ValueError(f"Root {check.root} needs manual review. {check.reason}")
        if check.action == "keep":
            staged.changes.append(f"mask: root {check.root} unchanged. {check.reason}")
            continue
        if check.action == "extend":
            c = staged._canal(check.canal)
            if not c or c["root"] != check.root or not check.tip:
                raise ValueError(f"Root {check.root} needs its own canal ID and tip")
            outcome = staged.extend_root(check.canal, *check.tip, check.reason)
        else:
            outcome = staged.edit_mask(check.action, check.label, check.polygon, check.reason)
        if outcome.startswith("Rejected"):
            raise ValueError(f"Root {check.root}. {outcome}")
        entry["change"] = outcome.split(". Call")[0]
    remaining = cv2.distanceTransform((~staged.tooth).astype(np.uint8), cv2.DIST_L2, 5)
    for root, landmark in landmarks.items():
        x, y = landmark["tip"]
        if remaining[y, x] > 6:
            raise ValueError(f"Root {root} still misses the independent tip estimate. Verify manually.")
    if staged.pending_mask:
        if np.count_nonzero(staged.mask != review.mask) > 0.1 * review.tooth.sum():
            raise ValueError("Combined changes exceed 10% of the tooth")
        if not np.any(staged.mask != review.mask):
            raise ValueError("The proposed changes cancel out")
        status = staged.retrace()
        if not status.startswith("Tracer re-run"):
            raise ValueError(status)
        staged.result["mask_view"] = publish(staged, review.mask, review.tooth)
    staged.staging = staged.mask_open = False
    staged.result["mask_review"] = {"status": "corrected" if staged.revision else "unchanged", "roots": entries}
    review.__dict__.update(staged.__dict__)
    review._save()
    return review.result["mask_review"]


def run(review, model):
    boxes = root_boxes(review)
    checks = []
    landmarks = {}
    yield {"type": "call", "id": "outline", "tool": "review_outline", "box": None}
    try:
        landmarks = locate(review, model, boxes)
        yield {"type": "mask_review", "review": {"status": "checking", "roots": [
            {"root": k, "action": "compare", "reason": v["evidence"], "box": boxes[k], **v} for k, v in landmarks.items()]}}
        checks = assess(review, model, boxes, landmarks)
        if review.budget.stop():
            raise ValueError("Stopped before applying corrections")
        if any(c.action not in ("keep", "uncertain") for c in checks):
            yield {"type": "mask_review", "review": {"status": "checking", "roots": [
                {"root": c.root, "action": c.action, "reason": c.reason, "box": boxes[c.root]} for c in checks]}}
        record = apply_checks(review, checks, boxes, landmarks)
        text = "Corrected and retraced." if review.revision else "Outline checked and left unchanged."
    except Exception as error:
        text = str(error)[:400] if isinstance(error, (ValueError, TimeoutError)) else f"Outline check failed ({type(error).__name__})"
        record = {"status": "unresolved", "message": text, "roots": [
            {"root": c.root, "action": c.action, "reason": c.reason, "box": boxes[c.root]} for c in checks]}
        if not record["roots"]:
            record["roots"] = [{"root": k, "action": "verify", "reason": v["evidence"], "box": boxes[k], **v}
                               for k, v in landmarks.items()]
        review.mask_open = True
        review.result["mask_review"] = record
        review._save()
    yield {"type": "mask_review", "review": record}
    yield {"type": "result", "id": "outline", "status": "rejected" if review.mask_open else "ok",
           "text": text, "calls": review.calls, "budget": review.BUDGET, "edit": None}
