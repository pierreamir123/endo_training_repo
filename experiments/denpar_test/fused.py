"""PRAD test split: tooth and pulp Dice, PRNet+GMM (old) vs fused (new). Nothing is tuned here."""
import importlib.util, sys
import cv2, numpy as np
from PIL import Image
import run
sys.path.insert(0, str(run.REPO / "cv_agent"))
from masks import denpar
from masks.fuse import fuse
from masks.refine import refine
from masks.segment import segment_probs
spec = importlib.util.spec_from_file_location("canal_trace", run.REPO / "cv_agent/skills/canal-trace/trace.py")
ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)
rows = []
for line in (run.REPO / "segmentation_model/splits.txt").read_text().splitlines():
    if line.split()[-1:] != ["test"]:
        continue
    stem = line.split()[0]
    gray = cv2.imread(str(run.REPO / f"dataset/image/{stem}.jpg"), 0)
    gold = np.array(Image.open(run.REPO / f"dataset/label/{stem}.png"))
    old, _ = refine(gray, segment_probs(str(run.REPO / f"dataset/image/{stem}.jpg"))[1])
    new = fuse(old, denpar.teeth(gray), ct.tooth_instances)[0]
    rows.append([run.dice(np.isin(m, run.TOOTH_CLASSES), np.isin(gold, run.TOOTH_CLASSES)) for m in (old, new)]
                + [run.dice(m == 7, gold == 7) for m in (old, new)])
a = np.array(rows).mean(0)
print(f"images {len(rows)} | tooth old {a[0]:.3f} new {a[1]:.3f} | pulp old {a[2]:.3f} new {a[3]:.3f}")
