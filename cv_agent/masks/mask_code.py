"""Generate a local refinement function. Only bounded binary proposals leave Docker."""
import base64
import ast
import re
import time

import cv2
import numpy as np
from langchain_core.messages import HumanMessage
from openai import LengthFinishReasonError

from team.run_budget import background
from team.model_output import output_problem
from team.sandbox import DockerSandbox
from masks import mask_flood
from masks import mask_evidence


def execute(source, inputs, deadline):
    sandbox = DockerSandbox(timeout=6, deadline=deadline)
    try:
        files = [("/case/edit.py", source.encode())]
        spec = []
        for key, (gray, mask, flood, tip) in inputs.items():
            files.append((f"/case/{key}.raw", np.stack([gray, mask, flood]).astype(np.uint8).tobytes()))
            spec.append((key, *gray.shape, tip))
        runner = """import numpy as np, cv2
from edit import refine
for key,h,w,tip in %s:
    gray,mask,flood = np.fromfile(f'{key}.raw', dtype=np.uint8).reshape(3,h,w)
    out = np.asarray(refine(gray,mask.astype(bool),flood.astype(bool),tuple(tip)))
    assert out.shape == gray.shape and np.isfinite(out).all()
    (out != 0).astype(np.uint8).tofile(f'{key}.bin')
""" % repr(spec)
        files.append(("/case/run.py", runner.encode()))
        if any(f.error for f in sandbox.upload_files(files)):
            raise ValueError("Could not load crop inputs")
        result = sandbox.execute("timeout 5 python run.py", timeout=7)
        if result.exit_code != 0:
            lines = [line.strip() for line in result.output.splitlines() if line.strip()]
            detail = lines[-1][:300] if lines else "No error details returned."
            if detail.startswith("cv2.error:") and "error:" in detail[len("cv2.error:"):]:
                detail = "OpenCV error: " + detail.rsplit("error:", 1)[-1].strip()
            if result.exit_code == 124:
                detail = "The five-second sandbox execution limit was reached."
            raise ValueError(f"Sandbox execution failed (exit {result.exit_code}): {detail}")
        outputs = {}
        for key, h, w, _ in spec:
            data = sandbox._exec(f"head -c {h*w+1} {key}.bin", timeout=2).stdout
            if len(data) != h*w:
                raise ValueError(f"Sandbox returned {len(data)} bytes for root {key}; expected {h*w}.")
            outputs[key] = np.frombuffer(data, np.uint8).reshape(h,w) != 0
        return outputs
    finally:
        sandbox.close()


def validate(gray, mask, tip, output, labels, limit):
    added = output & ~mask
    n = int(added.sum())
    protected = int(np.count_nonzero(added & ~np.isin(labels, (0, 2))))
    if protected:
        raise ValueError(f"Candidate overlaps {protected} protected pixels, including pulp or another structure")
    if not 12 <= n <= limit:
        raise ValueError(f"Candidate adds {n} pixels; expected at least 12 and at most {int(limit)}")
    mask_flood.check_shape(mask, added)
    yy, xx = np.nonzero(added)
    distances = np.hypot(xx-tip[0], yy-tip[1])
    if distances.max() > 100:
        raise ValueError(f"Farthest addition {distances.max():.1f} px from tip exceeds 100 px")
    if distances.min() > 6:
        raise ValueError(f"Still {distances.min():.1f} px short of estimated tip")
    if cv2.connectedComponents(added.astype(np.uint8))[0] != 2:
        raise ValueError("Disconnected additions")
    dilated = cv2.dilate(mask.astype(np.uint8), np.ones((3,3), np.uint8))
    if (dilated & added).sum() < 4:
        raise ValueError("Insufficient attachment to original mask")
    if cv2.connectedComponents((~(mask | added)).astype(np.uint8))[0] > cv2.connectedComponents((~mask).astype(np.uint8))[0]:
        raise ValueError("Extension left a hole")
    rim = cv2.dilate(added.astype(np.uint8), np.ones((17,17), np.uint8)).astype(bool) & ~(mask | added)
    if not rim.any() or gray[added].mean() < gray[rim].mean() + 3:
        raise ValueError("Weak contrast against surrounding pixels")
    return added


def propose(review, model, boxes, landmarks, floods, targets, feedback="", previous=None):
    """Try new algorithms only on roots that still lack a usable proposal."""
    budget = review.budget
    revision = bool(feedback)
    phase = 106 if revision else 76
    end = budget.within(phase, 30 if revision else 44)
    if not targets or budget.stop() or budget.left(end) < 8:
        return {}
    inputs, previews = {}, {}
    for k in targets:
        x,y,r,b = boxes[k]
        gray = review.gray[y:b,x:r]
        mask = review.tooth[y:b,x:r].astype(bool)
        tip = [landmarks[k]["tip"][0]-x, landmarks[k]["tip"][1]-y]
        flood = floods[k][0] if k in floods else np.zeros_like(mask)
        inputs[k] = gray,mask,flood,tip
        marks = [(m["kind"],m["x"]-x,m["y"]-y) for m in getattr(review, "outline_marks", [])
                 if x <= m["x"] < r and y <= m["y"] < b]
        previews[k] = [{"type":"text","text":f"Root {k}, local tip {tip}. Doctor hints (kind,x,y): {marks}. " + landmarks[k].get("flood","")},
                       {"type":"image","base64":base64.b64encode(cv2.imencode(".jpg",gray)[1]).decode(),
                        "mime_type":"image/jpeg"}]
        apex = mask_evidence.apex_crop(review, boxes[k])
        if apex:
            previews[k].extend([{"type":"text","text":"Aligned minimum-path ridges for this crop. Gray padding is missing data."},
                                {"type":"image","base64":apex,"mime_type":"image/jpeg"}])
        for label, candidates in [("Flood", floods), ("Previous proposal", previous)]:
            if candidates and k in candidates:
                previews[k].extend([{"type":"text","text":label},
                    {"type":"image","base64":candidates[k][1],"mime_type":"image/jpeg"}])
    prompt = """Write ONLY executable Python under 45 lines. No markdown or commentary.
Define refine(gray, mask, flood, tip). Import numpy as np and cv2. Inputs are a uint8 film crop,
original bool tooth, bool proposed additions, and tentative local (x,y) tip. Return a 2D boolean
array of new pixels only. No file access or prints. Green is a proposal, cyan the current mask.
Use image gradients and continuity of both margins. Try a different image-driven method after failure.
Avoid leaks, hooks and holes. Grow a smooth continuous front directly from the original boundary. One connected addition must touch the mask along at least four pixels,
within 100 px of tip. Never draw to the estimate without image evidence. Return np.zeros_like(mask)
when unsupported. The same function runs on all listed roots. Reviewer coordinates are full-image,
use ONLY the local tip supplied per crop."""
    proposals, seen = {}, set()
    source = ""
    issue = feedback
    stagnant = 0
    best_gap = {}
    while inputs and stagnant < (3 if budget.open_ended else (2 if revision else 3)):
        progress = False
        if budget.stop() or budget.left(end) < 7:
            break
        number = getattr(review, "mask_cycles", 0) + 1
        review.mask_cycles = number
        title = f"Mask cycle {number}"
        roots = ", ".join(map(str, sorted(inputs)))
        yield {"type":"step","kind":"run","title":title,"lang":"",
               "body":f"Developing a correction for roots {roots}."}
        try:
            instruction = prompt
            if issue:
                instruction += "\nFailure to address: " + issue[:1600]
            if source:
                instruction += "\nRevise this code:\n" + source[:6000]
            message = HumanMessage(content=[{"type":"text","text":instruction},
                                            *(block for k in inputs for block in previews[k])])
            options = {}
            if getattr(model,"model_name","") == "deepseek/deepseek-v4.1-flash-1017":
                options = dict(extra_body={"reasoning":{"effort":"medium"}}, max_completion_tokens=None if budget.open_ended else 4000)
            reply = budget.wait(background(lambda m=message, kw=options: model.invoke([m], **kw)),end-4)
            problem = output_problem(reply)
            if problem:
                raise ValueError(problem + " Return a short complete refine function.")
            source = reply.text.strip()
            fenced = re.search(r"```(?:python|py)?\s*(.*?)(?:```|$)", source, re.S)
            if fenced:
                source = fenced[1].strip()
            if getattr(reply, "response_metadata", {}).get("finish_reason") == "length":
                raise ValueError("Code truncated. Shorten the function and include its return statement.")
            if len(source)>9000 or "def refine(" not in source:
                raise ValueError("Expected a short Python function named refine")
            yield {"type":"step","kind":"write","title":title+" code","lang":"python","body":source}
            signature = ast.dump(ast.parse(source))
            if signature in seen:
                raise ValueError("Repeated algorithm. Change the method using image evidence.")
            seen.add(signature)
            if budget.stop() or budget.left(end)<3:
                raise TimeoutError()
            deadline = time.monotonic()+min(30, budget.left(end))
            results = budget.wait(background(lambda s=source, batch=inputs.copy(), d=deadline: execute(s,batch,d)),end)
            errors = []
            for k, output in results.items():
                x,y,r,b = boxes[k]
                gray,mask,_,tip = inputs[k]
                try:
                    pixels = validate(gray,mask,tip,output,review.mask[y:b,x:r],review.tooth.sum()*0.1)
                    if previous and k in previous and np.array_equal(pixels, previous[k][0]):
                        raise ValueError("Same pixels as the disputed proposal. Try a different boundary method")
                    url, encoded = mask_flood.preview(review,k,boxes[k],pixels, prefix=f"refined_{number}")
                    proposals[k] = pixels, encoded
                    landmarks[k].update(refined_url=url, refined_pixels=int(pixels.sum()))
                    del inputs[k]
                    progress = True
                except ValueError as exc:
                    errors.append(f"Root {k} {exc}")
                    if budget.open_ended and str(exc).startswith("Still "):
                        yy, xx = np.nonzero(output & ~mask)
                        gap = float(np.hypot(xx-tip[0], yy-tip[1]).min())
                        if gap + 1 < best_gap.get(k, landmarks[k]["gap"]):
                            best_gap[k] = gap
                            progress = True
                    trial = output & ~mask
                    if trial.any() and trial.sum() <= review.tooth.sum()*0.1:
                        _, encoded = mask_flood.preview(review,k,boxes[k],trial,prefix=f"trial_{number}")
                        previews[k] = previews[k][:4] + [{"type":"text","text":"Failed proposal. " + str(exc)},
                            {"type":"image","base64":encoded,"mime_type":"image/jpeg"}]
            issue = ". ".join(errors)
        except LengthFinishReasonError:
            issue = "Code response was truncated. Return a shorter complete refine function."
        except SyntaxError as exc:
            issue = f"Syntax error at line {exc.lineno}: {exc.msg}"
        except Exception as exc:
            issue = str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__
            if "CV_8UC1" in str(exc):
                issue = "OpenCV distanceTransform requires a single-channel uint8 binary image. Fix the dtype and input, then retry."
        accepted = [f"Root {k}: {int(v[0].sum())} pixels proposed" for k,v in proposals.items()]
        yield {"type":"step","kind":"output","title":title+" result","lang":"",
               "body":". ".join(accepted + ([issue] if issue else []))}
        stagnant = 0 if progress and budget.open_ended else stagnant + 1
        if not inputs or budget.stop():
            break
    return proposals
