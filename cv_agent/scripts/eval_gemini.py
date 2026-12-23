"""Can Gemini Decision 1 spot apical periodontitis? Scored against PRAD labels (class 9), test split only.

    python cv_agent/scripts/eval_gemini.py [--n 100] [--dry-run]

PUBLIC DATASET IMAGES ONLY. The free tier lets Google use what is sent: never point this at patient X-rays.
Needs GEMINI_API_KEY in .env. Re-running resumes from the saved results.
"""
import argparse
import base64
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team.llm import REPO, load_env

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
OUT = os.path.join(REPO, "cv_agent", "cases", "gemini_eval.jsonl")
QUESTION = ("This is a periapical dental radiograph. Is there apical periodontitis, meaning a periapical "
            "radiolucency around the apex of any tooth root?")


def sample(n):
    """-> [(stem, has_ap)], half with AP and half without, same list every run."""
    pos, neg = [], []
    for ln in open(os.path.join(REPO, "segmentation_model", "splits.txt")):
        stem, split = ln.split()
        if split == "test":
            mask = np.array(Image.open(os.path.join(REPO, "dataset", "label", stem + ".png")))
            (pos if (mask == 9).any() else neg).append(stem)
    k = min(n // 2, len(pos), len(neg))
    rng = random.Random(0)
    return [(s, True) for s in rng.sample(pos, k)] + [(s, False) for s in rng.sample(neg, k)]


def jpeg(stem):
    """5% cut from every edge: the dataset has numbers and dates burnt into the borders."""
    img = Image.open(os.path.join(REPO, "dataset", "image", stem + ".jpg")).convert("L")
    w, h = img.size
    buf = io.BytesIO()
    img.crop((w // 20, h // 20, w - w // 20, h - h // 20)).save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def ask(stem, key):
    """-> probability of yes"""
    body = {"model": "gemini-decision-1",
            "input": [{"type": "image", "data": jpeg(stem), "mime_type": "image/jpeg", "resolution": "high"}],
            "questions": {"ap": {"type": "noul", "instructions": QUESTION}}}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"x-goog-api-key": key, "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["answers"]["ap"]["noul"]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or attempt == 5:
                raise SystemExit(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
            time.sleep(20)  # free tier: 50k tokens a minute


def scores(rows):
    """rows of (truth, p) -> sensitivity, specificity at 0.5, and AUC"""
    pos, neg = [p for t, p in rows if t], [p for t, p in rows if not t]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
    return {"sensitivity": sum(p >= 0.5 for p in pos) / len(pos),
            "specificity": sum(p < 0.5 for p in neg) / len(neg), "auc": auc}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true", help="check the sample and scoring, send nothing")
    args = ap.parse_args()
    assert scores([(True, 0.9), (True, 0.4), (False, 0.1), (False, 0.6)]) == {
        "sensitivity": 0.5, "specificity": 0.5, "auc": 0.75}
    cases = sample(args.n)
    print(f"{len(cases)} test images, {sum(t for _, t in cases)} with apical periodontitis")
    if args.dry_run:
        print(f"first image would send {len(jpeg(cases[0][0])) // 1024} kB")
        raise SystemExit
    load_env()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Add GEMINI_API_KEY=... to .env (create one at https://aistudio.google.com/apikey)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = {}
    if os.path.exists(OUT):
        done = {r["stem"]: r["p"] for r in map(json.loads, open(OUT))}
    with open(OUT, "a") as f:
        for i, (stem, _) in enumerate(cases, 1):
            if stem not in done:
                done[stem] = ask(stem, key)
                f.write(json.dumps({"stem": stem, "p": done[stem]}) + "\n")
                f.flush()
            print(f"{i}/{len(cases)} {stem} p={done[stem]}", flush=True)
    for k, v in scores([(t, done[s]) for s, t in cases]).items():
        print(f"{k}: {v:.2f}")
