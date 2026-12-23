"""Dentist feedback -> self-improvement (no retraining).

approve: if the agent adapted the script for this case, it becomes a new skill the agent can pick next time.
correct: the correction becomes a lesson line in memory/AGENTS.md, read before every analysis.
Every verdict is also logged to cases/feedback.jsonl, and the case is saved to training_data/<id>/. Its mask is a
prediction (pseudo_mask.png), never a label; only the dentist's doctor.json traces and doctor_mask.png (their
segmentation corrections) count as ground truth.
"""
import datetime
import json
import os
import shutil

import numpy as np
from PIL import Image

from team.agent import CASES, HERE, MEMORY, SKILLS

REPO = os.path.dirname(HERE)
TRAINING = os.path.join(HERE, "training_data")


def save_training(d, row, res):
    """every reviewed case -> training_data/<id>/: gray image, the mask that was on screen, the selected tooth and
    the dentist's verdict. Patient data: git-ignored.
    The mask is a PREDICTION (PRNet + GMM refine, or the AI reviewer's edit), saved as pseudo_mask.png and NOT a
    label: "approve" only says the canal count looked right, and "correct" says something was wrong. Training PRNet
    on it would teach it its own errors. Ground truth = the dentist's traces in doctor.json (save_doctor)."""
    out = os.path.join(TRAINING, row["case"])
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(d, "image.png"), os.path.join(out, "image.png"))
    ai = os.path.join(d, "mask_ai.npy")  # the AI-corrected mask, when it made one, is what was on screen
    lbl = Image.fromarray(np.load(ai if os.path.exists(ai) else os.path.join(d, "mask.npy")).astype(np.uint8), mode="P")
    lbl.putpalette(_palette())
    lbl.save(os.path.join(out, "pseudo_mask.png"))
    if os.path.exists(os.path.join(d, "tooth.npy")):
        Image.fromarray(np.load(os.path.join(d, "tooth.npy")).astype(np.uint8) * 255).save(os.path.join(out, "tooth.png"))
    json.dump({"date": row["time"], "fdi": row["fdi"], "verdict": row["verdict"], "corrections": row["corrections"],
               "comment": row["comment"], "mm_per_px": res.get("mm_per_px"), "agent": row["agent"],
               "mask_source": "model prediction (not ground truth)" if not os.path.exists(ai) else "AI-edited prediction (not ground truth)",
               "ground_truth": os.path.exists(os.path.join(out, "doctor.json"))},
              open(os.path.join(out, "meta.json"), "w"), indent=1)


def save_doctor(d, record):
    """doctor.json with the case, and image + doctor.json in training_data/<id>/ (patient data: git-ignored)"""
    out = os.path.join(TRAINING, os.path.basename(d))
    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(d, "image.png"), os.path.join(out, "image.png"))
    for p in (d, out):
        json.dump(record, open(os.path.join(p, "doctor.json"), "w"), indent=1)
    if record.get("mask_edits"):  # the dentist corrected the segmentation: that mask IS a label (PRAD palette)
        pm = Image.fromarray(np.load(os.path.join(d, "mask.npy")).astype(np.uint8), "P")
        pm.putpalette(_palette())
        pm.save(os.path.join(out, "doctor_mask.png"))


def clear_doctor(d):
    """the dentist deleted everything: an empty record must not count as ground truth. -> was there a record?"""
    found = [p for p in (os.path.join(d, "doctor.json"), os.path.join(TRAINING, os.path.basename(d), "doctor.json")) if os.path.exists(p)]
    for p in found:
        os.remove(p)
    return bool(found)


def _palette():
    """the dataset's own label palette when available, so these masks look and load exactly like PRAD's"""
    import glob
    ref = next(iter(glob.glob(os.path.join(REPO, "dataset", "label", "*.png"))), None)
    pal = Image.open(ref).getpalette() if ref else None
    return pal or [v for i in range(256) for v in ((i * 37) % 256, (i * 91) % 256, (i * 151) % 256)]


def record(d, verdict, corrections=None, comment=""):
    """verdict: 'approve' | 'correct'. corrections: {"canal_count": 2, "vertucci_type": "IV", ...}."""
    case_id = os.path.basename(d)
    res = json.load(open(os.path.join(d, "result.json")))
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "case": case_id, "verdict": verdict,
           "fdi": res.get("fdi"), "agent": {k: res.get(k) for k in
                                            ("canal_count", "configuration", "vertucci_type", "root_count")},
           "corrections": corrections or {}, "comment": comment, "method": res.get("method", [])}
    with open(os.path.join(CASES, "feedback.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    save_training(d, row, res)

    if verdict == "approve" and os.path.exists(os.path.join(d, "trace.py")):
        name = f"canal-trace-{case_id}"
        sk = os.path.join(SKILLS, name)
        os.makedirs(sk, exist_ok=True)
        shutil.copy(os.path.join(d, "trace.py"), os.path.join(sk, "trace.py"))
        why = "; ".join(res.get("method", [])) or "adapted canal-trace"
        tooth = res.get("tooth") or "premolar"
        open(os.path.join(sk, "SKILL.md"), "w", encoding="utf-8").write(
            f"---\nname: {name}\ndescription: Dentist-approved canal-trace variant for a {tooth} "
            f"({res.get('projection')} view, {res.get('configuration')}). Changes: {why}"[:1000].replace("\n", " ")
            + "\n---\n\nApproved on case "
            f"{case_id}. Same inputs/outputs as canal-trace.\n\n```\npython /skills/{name}/trace.py /case\n```\n")
        return f"saved as skill {name}"

    if verdict == "correct":
        fixed = ", ".join(f"{k}: agent {row['agent'].get(k, res.get(k))!r} -> dentist {v!r}"
                          for k, v in (corrections or {}).items())
        lesson = (f"- [{row['time'][:10]} case {case_id}, {res.get('tooth') or res.get('fdi') or 'tooth ?'}, "
                  f"{res.get('projection')} view] {fixed}. {comment}".rstrip(". ") + ".\n")
        # ponytail: memory grows one line per correction; summarise it by hand when it passes ~100 lines
        with open(os.path.join(MEMORY, "AGENTS.md"), "a", encoding="utf-8") as f:
            f.write(lesson)
        return "lesson added to memory"
    return "logged"
