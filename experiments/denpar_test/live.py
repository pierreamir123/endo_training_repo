"""Masks for cv_agent/live_test/*.dcm, prepared like an app upload. -> out/live/<name>.jpg + sheets."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi_lut

import run

sys.path.insert(0, str(run.REPO / "cv_agent"))
from masks.mask_review import PALETTE  # noqa: E402
from refine import refine  # noqa: E402
from segment import segment_probs  # noqa: E402

NAMES = ["tooth", "bone", "root filling", "crown", "implant", "filling", "pulp", "ortho", "apical periodontitis"]


def gray_of(path):  # same steps as server.create_case
    ds = pydicom.dcmread(path)
    px = apply_modality_lut(ds.pixel_array, ds)
    if "VOILUTSequence" in ds or "WindowCenter" in ds:
        px = apply_voi_lut(px, ds)
    px = px.astype(np.float32)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        px = px.max() - px
    lo, hi = np.percentile(px, (0.5, 99.5))
    if hi > lo:
        px = np.clip(px, lo, hi)
    return ((px - px.min()) / max(float(px.max() - px.min()), 1e-6) * 255).astype(np.uint8)


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


out = run.HERE / "out" / "live"
out.mkdir(parents=True, exist_ok=True)
src = run.REPO / "cv_agent" / "live_test"
seg, pose = run.session("tooth_seg"), run.session("surf_pose")
TOOTH_COLOURS = [(0, 200, 0), (0, 165, 255), (255, 100, 100), (200, 0, 200), (0, 220, 220), (255, 200, 0)]
strips = []
for path in sorted(src.rglob("*.dcm"), key=lambda p: (p.parent.name, len(p.stem), p.stem)):
    name = path.relative_to(src).with_suffix("").as_posix().replace("/", "_")
    gray = gray_of(path)
    png = out / f"{name}.png"
    cv2.imwrite(str(png), gray)
    mask, _ = refine(gray, segment_probs(str(png))[1])
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    ours = base.copy()
    colour = PALETTE[mask][..., ::-1]
    hit = mask > 0
    ours[hit] = (0.6 * base[hit] + 0.4 * colour[hit]).astype(np.uint8)
    theirs = base.copy()
    thick = max(2, max(gray.shape) // 400)
    for i, m in enumerate(run.teeth(seg, gray)):
        c = np.array(TOOTH_COLOURS[i % len(TOOTH_COLOURS)])
        theirs[m] = (0.6 * theirs[m] + 0.4 * c).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(theirs, cs, -1, TOOTH_COLOURS[i % len(TOOTH_COLOURS)], thick)
    for s in run.surfaces(pose, gray):
        if s[2][2] >= 0.3:  # apex
            cv2.drawMarker(theirs, (int(s[2][0]), int(s[2][1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, thick * 10, thick * 2)
    size = (round(gray.shape[1] * 520 / max(gray.shape)), round(gray.shape[0] * 520 / max(gray.shape)))
    cells = []
    for img, text in ((base, name), (ours, "PRNet (app)"), (theirs, "DenPAR teeth + apex")):
        cell = np.zeros((544, 520, 3), np.uint8)
        cell[24:24 + size[1], :size[0]] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        cells.append(label(cell, text))
    strip = np.hstack(cells)
    cv2.imwrite(str(out / f"{name}.jpg"), strip)
    strips.append(strip)
    print(name, gray.shape, "classes:", [NAMES[c - 1] for c in np.unique(mask) if c])

legend = np.zeros((34, 1560, 3), np.uint8)
x = 8
for i, n in enumerate(NAMES, 1):
    cv2.rectangle(legend, (x, 9), (x + 16, 25), [int(v) for v in PALETTE[i][::-1]], -1)
    cv2.putText(legend, n, (x + 21, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    x += 32 + 9 * len(n)
for i in range(0, len(strips), 5):
    cv2.imwrite(str(out / f"sheet{i // 5 + 1}.jpg"), np.vstack([legend] + strips[i:i + 5]))
