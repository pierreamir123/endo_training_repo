"""Stage 1: Gemini classifies the selected tooth. Stage 2 (agent.py): the reviewer model checks that against the image.

Sent only for a PUBLIC dataset image (roi.json "public": an exact dataset file) or when the dentist ticked the consent
box for THIS run (roi.json "gemini_consent"). Google's free tier may use and have people read what is sent, and its terms
forbid clinical use, so nothing else is ever sent, and only a crop of the selected tooth.

    python cv_agent/classify.py     # offline self-check
"""
import base64
import io
import json
import os
import time
import urllib.request

import numpy as np
from PIL import Image

from team.llm import load_env

MODEL = "gemini-3.8-flash"
URL = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent"
PROMPT = ("This is a crop of a periapical dental radiograph centred on one tooth. Classify that tooth only. "
          "Say 'unsure' rather than guess.")
MAX_SIDE = 768
TIMEOUT, BUDGET = 18, 20  # optional classifier overlaps the standard trace
_choice = lambda *v: {"type": "STRING", "enum": list(v)}  # noqa: E731
SCHEMA = {"type": "OBJECT", "properties": {
    "tooth_type": _choice("incisor", "canine", "premolar", "molar", "unsure"),
    "roots": {"type": "INTEGER"}, "canals_expected": {"type": "INTEGER"},
    "root_filling": _choice("yes", "no", "unsure"), "crown_or_large_filling": _choice("yes", "no", "unsure"),
    "periapical_lesion": _choice("yes", "no", "unsure"), "canal_calcification": _choice("yes", "no", "unsure"),
    "comment": {"type": "STRING"}}}
SCHEMA["required"] = list(SCHEMA["properties"])


def crop(d):
    """the selected tooth plus a margin (never the whole film: its borders can carry burnt-in text) -> base64 JPEG"""
    img = Image.open(os.path.join(d, "image.png")).convert("L")
    ys, xs = np.nonzero(np.load(os.path.join(d, "tooth.npy")))
    m = int(0.1 * max(np.ptp(xs), np.ptp(ys)))
    buf = io.BytesIO()
    out = img.crop((max(0, xs.min() - m), max(0, ys.min() - m), min(img.width, xs.max() + m), min(img.height, ys.max() + m)))
    out.thumbnail((MAX_SIDE, MAX_SIDE))  # a 1600 px crop is 340 KB for no gain: Gemini resizes it anyway
    out.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def classify(d):
    """-> (dict, "") or (None, why not). Writes d/classify.json."""
    roi = json.load(open(os.path.join(d, "roi.json")))
    if not (roi.get("public") or roi.get("gemini_consent")):
        return None, "not a public dataset image and no consent given for this case, so it was not sent to Gemini"
    load_env()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None, "no GEMINI_API_KEY in .env"
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": crop(d)}}, {"text": PROMPT}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA,
                                 # a fixed-schema classification needs no reasoning: with thinking on, Gemini spent ~1,400
                                 # thought tokens before ~130 of answer, and one call took 56 s (limit was 60 s)
                                 "thinkingConfig": {"thinkingBudget": 0}}}
    req = urllib.request.Request(URL % MODEL, json.dumps(body).encode(),
                                 {"x-goog-api-key": key, "Content-Type": "application/json"})
    start = time.time()
    for attempt in range(3):  # Google answers 503 or hangs when busy (retry only those, not a bad key or request)
        try:
            with urllib.request.urlopen(req, timeout=max(5, min(TIMEOUT, BUDGET - (time.time() - start)))) as r:
                out = json.loads(json.load(r)["candidates"][0]["content"]["parts"][-1]["text"])
            break
        except Exception as e:  # classification is an extra: the review still runs without it
            busy = isinstance(e, TimeoutError) or getattr(e, "code", None) in (500, 503)  # 429 = quota: retrying in 5 s cannot help
            if not busy or attempt == 2 or time.time() - start > BUDGET - 10:
                return None, f"Gemini failed: {type(e).__name__}: {str(e)[:200]}" + (
                    " (quota or rate limit: try again in a few minutes)" if getattr(e, "code", None) == 429 else "")
            time.sleep(5 * (attempt + 1))  # 5 s, then 10 s
    json.dump(out | {"model": MODEL, "sent_because": "public dataset image" if roi.get("public") else "dentist consent"}, open(os.path.join(d, "classify.json"), "w"), indent=1)
    return out, ""


def compare(found, result, mask, tooth):
    """Gemini's claim against what the tracer and the segmentation already say -> list of disagreements (strings).
    Done in code so the reviewer gets the few points to look at, not free text to weigh against the picture by eye."""
    out = []
    area = max(1, int(tooth.sum()))
    share = lambda *c: float(np.isin(mask[tooth], c).sum()) / area  # noqa: E731 - share of the tooth in these classes
    n_roots, n_canals = result.get("root_count"), result.get("canal_count")
    if found.get("roots") and n_roots and found["roots"] != n_roots:
        out.append(f"roots: Gemini {found['roots']}, tracer {n_roots}")
    if found.get("canals_expected") and n_canals and found["canals_expected"] != n_canals:
        out.append(f"canals: Gemini expects {found['canals_expected']}, tracer has {n_canals}")
    for key, classes, what in (("root_filling", (3,), "root filling"), ("crown_or_large_filling", (4, 6), "crown/filling")):
        seen = share(*classes) > 0.01  # >1% of the tooth is that class in the segmentation
        if found.get(key) in ("yes", "no") and (found[key] == "yes") != seen:
            out.append(f"{what}: Gemini says {found[key]}, segmentation {'shows' if seen else 'shows none'}")
    return out


def demo():
    import tempfile
    d = tempfile.mkdtemp()
    Image.new("L", (300, 400), 128).save(os.path.join(d, "image.png"))
    tooth = np.zeros((400, 300), np.uint8)
    tooth[100:300, 100:200] = 1
    np.save(os.path.join(d, "tooth.npy"), tooth)
    json.dump({}, open(os.path.join(d, "roi.json"), "w"))
    assert classify(d)[0] is None and "not a public" in classify(d)[1], "patient image must never be sent"
    json.dump({"gemini_consent": False}, open(os.path.join(d, "roi.json"), "w"))
    assert classify(d)[0] is None, "consent false must not send"
    os.environ["GEMINI_API_KEY"] = ""  # with consent the gate is passed: the next refusal is the missing key, not the gate
    json.dump({"gemini_consent": True}, open(os.path.join(d, "roi.json"), "w"))
    assert "no GEMINI_API_KEY" in classify(d)[1], "consent should pass the gate"
    assert Image.open(io.BytesIO(base64.b64decode(crop(d)))).size == (137, 237)
    mask = np.zeros((400, 300), np.uint8)
    mask[100:300, 100:200] = 1
    mask[150:250, 120:180] = 3  # a root filling over ~30% of the tooth
    got = compare({"roots": 2, "canals_expected": 3, "root_filling": "no", "crown_or_large_filling": "no"},
                  {"root_count": 1, "canal_count": 3}, mask, tooth.astype(bool))
    assert len(got) == 2 and "roots" in got[0] and "root filling" in got[1], got  # canals agree, crown/filling agree
    assert compare({"roots": 1, "canals_expected": 3, "root_filling": "yes", "crown_or_large_filling": "unsure"},
                   {"root_count": 1, "canal_count": 3}, mask, tooth.astype(bool)) == []
    print("classify guard ok")


if __name__ == "__main__":
    demo()
