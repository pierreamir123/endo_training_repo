"""Evaluate one local test image. Outputs aggregate counts, never patient images."""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from masks import mask_code
from masks import medsam
from masks.segment import REPO, segment

root = Path(REPO)
stem = next(line.split()[0] for line in (root / "segmentation_model/splits.txt").read_text().splitlines()
            if line.split()[1:] == ["test"])
image = root / "dataset/image" / (stem + ".jpg")
truth_path = root / "dataset/label" / (stem + ".png")
gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
truth = np.asarray(Image.open(truth_path))
mask = segment(str(image))
spec = importlib.util.spec_from_file_location("trace", root / "cv_agent/skills/canal-trace/trace.py")
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)
instances = trace.tooth_instances(mask)
ys, xs = np.nonzero(mask == 7)
instance = instances[ys[len(ys)//2], xs[len(xs)//2]]
if not instance:
    raise RuntimeError("No selected tooth at the pulp point")
tooth = instances == instance
_, labels = cv2.connectedComponents(np.isin(truth, (1, 7)).astype(np.uint8))
overlap = np.bincount(labels[tooth].ravel())
overlap[0] = 0
if overlap.max() == 0:
    raise RuntimeError("Selected predicted tooth has no labeled tooth overlap")
target = labels == overlap.argmax()
y, x = np.nonzero(tooth)
x0, y0, x1, y1 = max(0, x.min()-40), max(0, y.min()-40), min(gray.shape[1], x.max()+41), min(gray.shape[0], y.max()+41)
crop = gray[y0:y1, x0:x1]
local_tooth, local_target = tooth[y0:y1, x0:x1], target[y0:y1, x0:x1]
box = [int(x.min()-x0), int(y.min()-y0), int(x.max()-x0+1), int(y.max()-y0+1)]
proposal = medsam.predict(crop, box)
eligible = proposal & ~local_tooth & np.isin(mask[y0:y1, x0:x1], (0, 2))
corrected = local_tooth | eligible
def dice(a, b):
    return 2 * np.count_nonzero(a & b) / max(1, a.sum() + b.sum())
print(f"Tooth Dice before {dice(local_tooth, local_target):.4f}, candidate additions {dice(corrected, local_target):.4f}")
print(f"Added pixels {eligible.sum()}, pulp pixels overwritten {np.count_nonzero(eligible & (mask[y0:y1, x0:x1] == 7))}")
# A labeled tip is used only to exercise validation, not presented as an independent clinical estimate.
ty, tx = np.nonzero(local_target & ~local_tooth)
if len(tx):
    tip = (int(tx[-1]), int(ty[-1]))
    try:
        mask_code.validate(crop, local_tooth, tip, proposal, mask[y0:y1, x0:x1], tooth.sum()*0.1)
        print("Existing outline candidate validation accepted")
    except ValueError as exc:
        print(f"Existing outline candidate validation rejected: {exc}")
