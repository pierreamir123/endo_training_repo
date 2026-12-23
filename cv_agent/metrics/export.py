"""What one run delivers: masks, traces and measurements in <run>/export/. Originals are never touched."""
import csv
import json
import os

import cv2
import numpy as np
from PIL import Image

from metrics import measure

COLOURS = [0, 0, 0, 255, 80, 80, 80, 220, 255, 255, 210, 60, 130, 255, 130, 220, 130, 255, 255, 150, 60]


def _flat(row):
    out = {}
    for k, v in row.items():
        out.update({f"{k}_{a}": b for a, b in v.items()} if isinstance(v, dict) else {k: v})
    return out


def write(review, status):
    """status {canal id: (reviewed | flagged | unreviewed, why)} -> names of the files written"""
    out = os.path.join(review.d, "export")
    os.makedirs(out, exist_ok=True)
    rows = measure.tooth(review)
    canals = np.zeros(review.tooth.shape, np.uint8)
    traces = []
    for i, (c, row) in enumerate(zip(review.result["canals"], rows), 1):
        widths = [w for w in row["width_px"].values() if w]
        line, _ = measure.resample(c["centreline"])
        cv2.polylines(canals, [np.int32(line.round())], False, i, int(round(np.median(widths))) if widths else 5)
        state, why = status.get(c["id"], ("unreviewed", ""))
        traces.append({"id": c["id"], "root": c["root"], "index": i, "status": state, "why": why,
                       "points": c["centreline"]})
    Image.fromarray(review.tooth.astype(np.uint8) * 255).save(os.path.join(out, "tooth_mask.png"))
    Image.fromarray(((review.mask == 7) & review.tooth).astype(np.uint8) * 255).save(os.path.join(out, "pulp_mask.png"))
    im = Image.fromarray(canals, mode="P")
    im.putpalette(COLOURS)
    im.save(os.path.join(out, "canal_mask.png"))
    for name, data in (("traces.json", traces), ("measurements.json", rows)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    flat = [_flat(r) for r in rows]
    with open(os.path.join(out, "measurements.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]) if flat else ["id"])
        w.writeheader()
        w.writerows(flat)
    return ["tooth_mask.png", "pulp_mask.png", "canal_mask.png", "traces.json", "measurements.json", "measurements.csv"]
