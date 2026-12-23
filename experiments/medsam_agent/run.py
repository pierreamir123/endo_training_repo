"""Standalone experiment: can MedSAM driven by a vision LLM improve PRNet's tooth mask?

    python experiments/medsam_agent/run.py --n 20

PUBLIC PRAD test images only (the crops go to the REVIEW_MODEL provider). Changes nothing in the app: it only
imports PRNet (segment), MedSAM (medsam.predict) and the model factory, and writes into out/ next to this file.

Arms per image, on the mask of ALL teeth together (PRAD labels do not separate touching teeth), scored against the label:
  prnet        PRNet tooth mask
  medsam_box   MedSAM with one box around each PRNet piece (no LLM)
  agent        PRNet mask edited by the LLM, up to TURNS boxes: add or remove what MedSAM finds in a box
  oracle_box   the same with boxes of the LABEL pieces (not achievable in real use)
"""
import argparse
import base64
import json
import os
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "cv_agent"))

TOOTH = (1, 3, 4, 6, 7)  # tooth, root filling, crown, filling, pulp
TURNS = 5
SIDE = 1000  # long side of the picture the model sees

PROMPT = """This is a dental periapical X-ray. The cyan line is the current outline of the TEETH (crowns and all
roots, pulp included; bone excluded). Grid lines are labelled in picture pixels. Improve the outline where it is wrong: most often
a root tip is cut short, sometimes bone or a neighbouring tooth is included.
You have a tool: a box-prompted segmenter (MedSAM). Draw a box TIGHTLY around the whole structure you want it to find
inside that area (for example one root, or the root tip with some of the root above it).
Reply with ONLY one JSON object:
{"op": "add", "box": [x0, y0, x1, y1], "why": "..."}     add what the segmenter finds in the box to the outline
{"op": "remove", "box": [x0, y0, x1, y1], "why": "..."}  remove from the outline, inside the box, what the segmenter does not find
{"op": "undo", "why": "..."}                             take back your last change
{"op": "stop", "why": "..."}                             the outline is good"""


def apply(mask, proposal, box, op):
    """change only inside the box; a result that is empty or one box away from nothing is the caller's problem"""
    x0, y0, x1, y1 = box
    inside = np.zeros_like(mask)
    inside[y0:y1, x0:x1] = True
    out = mask | (proposal & inside) if op == "add" else mask & ~(inside & ~proposal)
    return clean(out)


def clean(m, smallest=0.001):
    """drop specks below 0.1% of the image"""
    lab, n = ndimage.label(m)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return (sizes >= max(1, smallest * m.size))[lab]


def per_piece(predict, gray, m):
    """MedSAM with a box around every piece of m, united"""
    lab, n = ndimage.label(clean(m))
    out = np.zeros_like(m)
    for i in range(1, n + 1):
        out |= predict(gray, bbox(lab == i))
    return out


def scores(pred, truth):
    """-> (Dice, HD95 in image pixels)"""
    dice = 2 * (pred & truth).sum() / max(1, pred.sum() + truth.sum())
    if not pred.any():
        return float(dice), float("inf")
    edge = lambda m: m & ~ndimage.binary_erosion(m)  # noqa: E731
    a, b = edge(pred), edge(truth)
    d = np.r_[ndimage.distance_transform_edt(~b)[a], ndimage.distance_transform_edt(~a)[b]]
    return float(dice), float(np.percentile(d, 95))


def picture(gray, mask, scale):
    im = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    im = cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(im), cv2.COLOR_GRAY2BGR)
    big = cv2.resize(mask.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(im, cs, -1, (255, 255, 0), 2)
    for v in range(100, max(im.shape[:2]), 100):
        if v < im.shape[1]:
            cv2.line(im, (v, 0), (v, 8), (0, 255, 255), 2)
            cv2.putText(im, str(v), (v - 14, 22), 0, 0.45, (0, 255, 255), 1)
        if v < im.shape[0]:
            cv2.line(im, (0, v), (8, v), (0, 255, 255), 2)
            cv2.putText(im, str(v), (11, v + 5), 0, 0.45, (0, 255, 255), 1)
    return im


def ask(model, history, im):
    from langchain_core.messages import HumanMessage
    jpg = base64.b64encode(cv2.imencode(".jpg", im)[1]).decode()
    note = PROMPT + ("\nYour earlier steps: " + json.dumps(history) if history else "")
    reply = model.invoke([HumanMessage(content=[{"type": "text", "text": note},
                                               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpg}}])])
    found = re.search(r"\{.*\}", reply.text if isinstance(reply.text, str) else reply.text(), re.S)
    return json.loads(found.group(0))


def agent_edit(model, predict, gray, start):
    mask, previous, history, scale = start.copy(), [], [], SIDE / max(gray.shape)
    for _ in range(TURNS):
        try:
            step = ask(model, history, picture(gray, mask, scale))
            op = step["op"]
            if op == "stop":
                history.append(step)
                break
            if op == "undo":
                mask = previous.pop() if previous else mask
            elif op in ("add", "remove"):
                h, w = gray.shape
                x0, y0, x1, y1 = (np.asarray(step["box"], float) / scale).round().astype(int)
                box = [max(0, x0), max(0, y0), min(w, x1), min(h, y1)]
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    raise ValueError("box too small")
                previous.append(mask)
                mask = apply(mask, predict(gray, box), box, op)
            else:
                raise ValueError("unknown op")
            history.append(step)
        except Exception as e:  # a bad reply costs a turn, the mask stays
            history.append({"error": f"{type(e).__name__}: {e}"[:150]})
    return mask, history


def bbox(m):
    y, x = np.nonzero(m)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    from llm import openrouter_model
    from medsam import predict
    from segment import segment
    model = openrouter_model()
    assert model, "set REVIEW_MODEL to an OpenRouter vision model in .env"
    model = model.bind(extra_body={"reasoning": {"effort": "low"}})
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    splits = open(os.path.join(REPO, "segmentation_model", "splits.txt")).read().split("\n")
    test = [ln.split()[0] for ln in splits if ln.split()[1:] == ["test"]]
    picks = [test[i] for i in np.linspace(0, len(test) - 1, args.n).astype(int)]  # spread over patients
    rows = []
    for stem in picks:
        path = os.path.join(REPO, "dataset", "image", stem + ".jpg")
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        label = np.asarray(Image.open(os.path.join(REPO, "dataset", "label", stem + ".png")))
        g, s, t = gray, np.isin(segment(path), TOOTH), np.isin(label, TOOTH)
        began = time.time()
        final, history = agent_edit(model, predict, g, s)
        secs = time.time() - began
        arms = {"prnet": s, "medsam_box": per_piece(predict, g, s), "agent": final, "oracle_box": per_piece(predict, g, t)}
        row = {"stem": stem, "agent_seconds": round(secs), "steps": history, **{k: scores(v, t) for k, v in arms.items()}}
        rows.append(row)
        json.dump(rows, open(os.path.join(out, "results.json"), "w"), indent=1)
        im = picture(g, s, SIDE / max(g.shape))
        for m, color in ((final, (0, 0, 255)), (t, (0, 255, 0))):
            big = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(im, cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, color, 2)
        cv2.imwrite(os.path.join(out, stem + ".png"), im)  # cyan PRNet, red agent, green label
        print(stem, " ".join(f"{k} {row[k][0]:.3f}/{row[k][1]:.0f}" for k in arms),
              "ops", [h.get("op", "error") for h in history], f"{secs:.0f}s", flush=True)
    print(f"\nimages {len(rows)}   (mean Dice | median HD95 px | images better / worse than prnet by >0.005 Dice)")
    for k in ("prnet", "medsam_box", "agent", "oracle_box"):
        d = np.array([r[k][0] for r in rows])
        base = np.array([r["prnet"][0] for r in rows])
        print(f"{k:<11} {d.mean():.4f} | {np.median([r[k][1] for r in rows]):6.1f} | {(d - base > .005).sum()} / {(base - d > .005).sum()}")


if __name__ == "__main__":
    a = np.zeros((20, 20), bool)
    a[5:10, 5:10] = True
    p = np.zeros_like(a)
    p[8:14, 5:10] = True
    assert apply(a, p, [0, 0, 20, 20], "add").sum() == 45 and clean(a).sum() == 25 and apply(a, p, [0, 0, 20, 20], "remove").sum() == 10
    assert scores(a, a) == (1.0, 0.0)
    main()
