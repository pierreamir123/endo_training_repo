"""Try the third-party DenPAR ONNX models (rummanadib023/denpar-bone-loss-v2, AGPL-3.0, no licence on the repo).
  python run.py films   -> overlays of every unique case image in out/films + contact sheets
  python run.py prad    -> tooth-union Dice on the PRAD test split, DenPAR vs our PRNet, same images
Everything stays local."""
import glob
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIZE = 768
TOOTH_CLASSES = (1, 3, 4, 6, 7)  # tooth, root filling, crown, filling, pulp


def session(name):
    return ort.InferenceSession(str(HERE / "models" / f"{name}.onnx"), providers=["CPUExecutionProvider"])


def predict(sess, gray):
    """letterbox -> run -> NMS; -> (rows kept, extra outputs, scale, pad_x, pad_y)"""
    h, w = gray.shape
    s = SIZE / max(h, w)
    nw, nh = round(w * s), round(h * s)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(gray, (nw, nh))
    x = np.repeat(canvas[None, None].astype(np.float32) / 255, 3, axis=1)
    out = sess.run(None, {"images": x})
    p = out[0][0].T
    p = p[p[:, 4] >= 0.25]
    boxes = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)] for cx, cy, bw, bh in p[:, :4]]
    keep = np.array(cv2.dnn.NMSBoxes(boxes, p[:, 4].tolist(), 0.25, 0.5), int).reshape(-1)
    return p[keep], out[1:], s, px, py


def teeth(sess, gray):
    """-> list of bool masks at original size, one per tooth"""
    rows, (protos,), s, px, py = predict(sess, gray)
    protos = protos[0].reshape(32, -1)
    h, w = gray.shape
    masks = []
    for r in rows:
        m = 1 / (1 + np.exp(-(r[5:37] @ protos))).reshape(192, 192)
        m = cv2.resize(m.astype(np.float32), (SIZE, SIZE))
        cx, cy, bw, bh = r[:4]
        crop = np.zeros_like(m)
        x0, y0 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
        x1, y1 = int(cx + bw / 2) + 1, int(cy + bh / 2) + 1
        crop[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        crop = crop[py:py + round(h * s), px:px + round(w * s)]
        masks.append(cv2.resize(crop, (w, h)) > 0.5)
    return masks


def surfaces(sess, gray):
    """-> list of [(x, y, conf)] * 3 : CEJ, bone crest, apex"""
    rows, _, s, px, py = predict(sess, gray)
    return [[((r[5 + 3 * k] - px) / s, (r[6 + 3 * k] - py) / s, r[7 + 3 * k]) for k in range(3)] for r in rows]


def union(masks, shape):
    out = np.zeros(shape, bool)
    for m in masks:
        out |= m
    return out


def dice(a, b):
    n = a.sum() + b.sum()
    return 2 * (a & b).sum() / n if n else 1.0


def films():
    seg, pose = session("tooth_seg"), session("surf_pose")
    out = HERE / "out" / "films"
    out.mkdir(parents=True, exist_ok=True)
    seen, rows, thumbs = set(), [], []
    for d in sorted((REPO / "cv_agent" / "cases").iterdir()):
        img, pr = d / "image.png", d / "mask_model.npy"
        pr = pr if pr.exists() else d / "mask.npy"
        if not img.exists() or not pr.exists():
            continue
        key = hashlib.md5(img.read_bytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        ms = teeth(seg, gray)
        ours = np.isin(np.load(pr), TOOTH_CLASSES)
        theirs = union(ms, gray.shape)
        sur = surfaces(pose, gray)
        apex = [s[2] for s in sur if s[2][2] >= 0.3]
        t = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        thick = max(2, max(gray.shape) // 500)
        for mask, colour in ((ours, (255, 160, 0)), *((m, (0, 220, 0)) for m in ms)):  # ours blue, DenPAR green
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, cs, -1, colour, thick)
        for x, y, _ in apex:
            cv2.drawMarker(t, (int(x), int(y)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, thick * 12, thick * 2)
        cv2.imwrite(str(out / f"{d.name}.jpg"), t)
        rows.append({"case": d.name, "teeth": len(ms), "apex_points": len(apex), "dice_vs_prnet": round(float(dice(theirs, ours)), 3)})
        k = 360 / max(gray.shape)
        small = cv2.resize(t, (round(gray.shape[1] * k), round(gray.shape[0] * k)))
        cell = np.zeros((380, 360, 3), np.uint8)
        cell[20:20 + small.shape[0], :small.shape[1]] = small
        cv2.putText(cell, d.name, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        thumbs.append(cell)
    for i in range(0, len(thumbs), 12):
        block = thumbs[i:i + 12] + [np.zeros((380, 360, 3), np.uint8)] * (12 - len(thumbs[i:i + 12]))
        cv2.imwrite(str(HERE / "out" / f"sheet{i // 12 + 1}.jpg"), np.vstack([np.hstack(block[j:j + 4]) for j in (0, 4, 8)]))
    (HERE / "out" / "films.json").write_text(json.dumps(rows, indent=1))
    d = np.array([r["dice_vs_prnet"] for r in rows])
    print(f"unique films {len(rows)} | no tooth found {sum(r['teeth'] == 0 for r in rows)} | "
          f"agreement with PRNet: median Dice {np.median(d):.3f}, below 0.8 on {(d < 0.8).sum()}")


def prad():
    sys.path.insert(0, str(REPO / "cv_agent"))
    from PIL import Image
    from segment import segment_probs
    seg = session("tooth_seg")
    stems = [line.split()[0] for line in (REPO / "segmentation_model" / "splits.txt").read_text().splitlines()
             if line.split()[-1:] == ["test"]]
    scores = []
    for stem in stems:
        img = REPO / "dataset" / "image" / f"{stem}.jpg"
        gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
        gold = np.isin(np.array(Image.open(REPO / "dataset" / "label" / f"{stem}.png")), TOOTH_CLASSES)
        ours, _ = segment_probs(str(img))
        scores.append((dice(union(teeth(seg, gray), gray.shape), gold), dice(np.isin(ours, TOOTH_CLASSES), gold)))
    s = np.array(scores)
    result = {"images": len(s), "denpar_mean": round(float(s[:, 0].mean()), 4), "prnet_mean": round(float(s[:, 1].mean()), 4),
              "denpar_median": round(float(np.median(s[:, 0])), 4), "prnet_median": round(float(np.median(s[:, 1])), 4),
              "denpar_better_on": int((s[:, 0] > s[:, 1]).sum())}
    (HERE / "out" / "prad.json").write_text(json.dumps(result, indent=1))
    print(result)


def trim():
    """PRNet tooth union cut to (DenPAR dilated by r px). r is chosen on the val split, then scored once on test.
    A PRNet piece that DenPAR barely touches (< min_cover) is kept whole, so a tooth DenPAR misses is not lost."""
    sys.path.insert(0, str(REPO / "cv_agent"))
    from PIL import Image
    from segment import segment_probs
    seg = session("tooth_seg")
    lines = (REPO / "segmentation_model" / "splits.txt").read_text().splitlines()
    settings = [(r, c) for r in (0, 10, 25, 50) for c in (0.0, 0.3)]

    def score(split):
        rows = []
        for stem in [s.split()[0] for s in lines if s.split()[-1:] == [split]]:
            img = REPO / "dataset" / "image" / f"{stem}.jpg"
            gray = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
            gold = np.isin(np.array(Image.open(REPO / "dataset" / "label" / f"{stem}.png")), TOOTH_CLASSES)
            ours = np.isin(segment_probs(str(img))[0], TOOTH_CLASSES)
            theirs = union(teeth(seg, gray), gray.shape).astype(np.uint8)
            n, lab = cv2.connectedComponents(ours.astype(np.uint8))
            row = [dice(ours, gold)]
            for r, min_cover in settings:
                wide = cv2.dilate(theirs, np.ones((2 * r + 1,) * 2, np.uint8)) > 0 if r else theirs > 0
                out = ours & wide
                if min_cover:
                    size = np.bincount(lab.ravel(), minlength=n)
                    cover = np.bincount(lab[theirs > 0], minlength=n) / np.maximum(size, 1)
                    out |= ours & (cover[lab] < min_cover)
                row.append(dice(out, gold))
            rows.append(row)
        return np.array(rows)

    val = score("val")
    best = int(np.argmax(val[:, 1:].mean(0)))
    test = score("test")
    base, new = test[:, 0], test[:, 1 + best]
    result = {"r_px": settings[best][0], "min_cover": settings[best][1], "val_images": len(val),
              "val_prnet": round(float(val[:, 0].mean()), 4), "val_trimmed": round(float(val[:, 1 + best].mean()), 4),
              "test_images": len(test), "test_prnet": round(float(base.mean()), 4), "test_trimmed": round(float(new.mean()), 4),
              "better": int((new > base + 0.005).sum()), "worse": int((new < base - 0.005).sum()),
              "worst_drop": round(float((new - base).min()), 3), "best_gain": round(float((new - base).max()), 3)}
    (HERE / "out" / "trim.json").write_text(json.dumps(result, indent=1))
    print(result)


if __name__ == "__main__":
    {"films": films, "prad": prad, "trim": trim}[sys.argv[1]]()
