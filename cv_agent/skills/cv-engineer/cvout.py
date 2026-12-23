"""Helper for the cv-engineer's code runs: print results the app can draw and click, and save an annotated picture.

In your script (the sandbox mounts /skills read-only):
    import sys; sys.path.insert(0, "/skills/cv-engineer")
    import cvout
    gray, tooth, result = cvout.load()
    ... measure something ...
    cvout.emit("apex search, mesial root", lines={"C2 profile": [[x, y], ...]}, points={"tip?": [x, y]}, note="what it means")

    cvout.filters()            # ALL filters of the filter lab at once: {name: 0..1 map, full image}
    cvout.insights([x0, y0, x1, y1])   # run them all on a box: per-filter strength, where >= half of them agree, a contact sheet

`emit` prints one `PLOT: {...}` line (the UI turns each line / point into a chip you can click to light it up on the X-ray)
and writes /case/maps/cv_<n>.png (the X-ray with your lines and points drawn, shown in the image tabs).
"""
import glob
import json
import os

import cv2
import numpy as np


def load(case="/case"):
    gray = cv2.imread(os.path.join(case, "image.png"), cv2.IMREAD_GRAYSCALE)
    tooth = np.load(os.path.join(case, "tooth.npy")).astype(bool)
    result = json.load(open(os.path.join(case, "result.json")))
    return gray, tooth, result


def emit(title, lines=None, points=None, note="", case="/case", crop=None, image=None):
    """lines: {label: [[x, y], ...]}, points: {label: [x, y]} in full-image pixels. crop: [x0, y0, x1, y1] to save only that part.
    image: YOUR picture (numpy array, gray or BGR, or a file path) - e.g. an enhanced crop or a filter map - saved as the tab as it is.
    Nothing to draw and no image = no picture (a bare copy of the X-ray shows nothing new)."""
    lines, points = lines or {}, points or {}
    if image is not None:
        pic = cv2.imread(image, cv2.IMREAD_UNCHANGED) if isinstance(image, str) else np.asarray(image)
        if pic.dtype != np.uint8:  # a float map: stretch to 0..255
            pic = cv2.normalize(pic.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _save(case, pic)
    elif lines or points:
        _save(case, _drawn(case, lines, points, crop))
    else:
        print("cvout.emit: nothing drawn and no image= given, so no picture was saved.")
    print("PLOT: " + json.dumps({"title": title, "lines": {k: [[round(float(a), 1), round(float(b), 1)] for a, b in v] for k, v in lines.items()},
                                 "points": {k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in points.items()}, "note": note}))


def _save(case, img):
    os.makedirs(os.path.join(case, "maps"), exist_ok=True)
    n = len(glob.glob(os.path.join(case, "maps", "cv_*.png"))) + 1
    cv2.imwrite(os.path.join(case, "maps", f"cv_{n}.png"), img)


def _drawn(case, lines, points, crop):
    """the X-ray with the lines and points drawn, cropped around them"""
    gray = cv2.imread(os.path.join(case, "image.png"), cv2.IMREAD_GRAYSCALE)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    t = max(2, img.shape[1] // 400)
    for i, (name, pts) in enumerate(lines.items()):
        col = [(0, 176, 255), (80, 220, 100), (255, 120, 255), (255, 220, 80)][i % 4]
        p = np.asarray(pts, np.float32).round().astype(np.int32)
        cv2.polylines(img, [p], False, col, t)
        cv2.putText(img, str(name), tuple(int(v) for v in p[0]), 0, 0.6 * t / 2, col, max(1, t - 1))
    for name, xy in points.items():
        c = tuple(int(round(v)) for v in xy)
        cv2.circle(img, c, 3 * t, (0, 0, 255), -1)
        cv2.putText(img, str(name), (c[0] + 5 * t, c[1]), 0, 0.6 * t / 2, (0, 0, 255), max(1, t - 1))
    if crop is None:
        xs = [q[0] for v in lines.values() for q in v] + [v[0] for v in points.values()]
        ys = [q[1] for v in lines.values() for q in v] + [v[1] for v in points.values()]
        pad = 60
        crop = [max(0, min(xs) - pad), max(0, min(ys) - pad), min(img.shape[1], max(xs) + pad), min(img.shape[0], max(ys) + pad)]
    if crop is not None:
        x0, y0, x1, y1 = (int(v) for v in crop)
        img = img[y0:y1, x0:x1]
    return img


# ---- every filter of the filter lab, in one call ----------------------------------------------------------------------
def filters(case="/case", names=None):
    """-> {name: float32 map, 0..1, full-image size}: ALL filters of skills/trace-lab/lab.py (sato, frangi, meijering, tophat, lcr, gabor,
    objectness ...), or only `names`. Big = a thin dark line. Zero outside the tooth crop."""
    import sys
    sys.path.insert(0, "/skills/trace-lab")
    import lab
    ctx = lab.load(case)
    names = list(names or lab.FILTERS)
    out = {}
    for n, m in zip(names, lab.maps(ctx, names)):
        f = np.zeros(ctx.gray.shape, np.float32)
        f[ctx.y0:ctx.y1, ctx.x0:ctx.x1] = m
        out[n] = f
    return out


def insights(box, case="/case", names=None, top_pct=92, show=True):
    """Run ALL filters on `box` [x0, y0, x1, y1] and report what they say: per filter its mean response, its strongest point, and the
    places where at least half of the filters agree there is a dark line (the points that are worth a trace). Saves a contact sheet of
    every filter (maps/cv_<n>.png) and, with show=True, prints a PLOT line with the agreement points. Returns the agreement points."""
    fs = filters(case, names)
    x0, y0, x1, y1 = (int(v) for v in box)
    votes = np.zeros((y1 - y0, x1 - x0), np.float32)
    tiles, rows = [], []
    for n, f in fs.items():
        c = f[y0:y1, x0:x1]
        if not c.size or c.max() <= 0:
            continue
        hot = c >= np.percentile(c[c > 0], top_pct) if (c > 0).any() else np.zeros_like(c, bool)
        votes += hot
        py, px = np.unravel_index(int(c.argmax()), c.shape)
        rows.append((n, float(c.mean()), (int(px + x0), int(py + y0))))
        t = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.putText(t, n, (4, 16), 0, 0.5, (255, 255, 255), 1)
        tiles.append(t)
    need = max(2, len(rows) // 2)
    ys, xs = np.nonzero(votes >= need)
    pts = [[float(x + x0), float(y + y0)] for x, y in zip(xs[::16], ys[::16])][:30]  # thinned: one point in 16
    if tiles:
        cols = min(4, len(tiles))
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        os.makedirs(os.path.join(case, "maps"), exist_ok=True)
        k = len(glob.glob(os.path.join(case, "maps", "cv_*.png"))) + 1
        cv2.imwrite(os.path.join(case, "maps", f"cv_{k}.png"), sheet)
    for n, m, p in rows:
        print(f"{n:11s} mean {m:.2f} strongest at {p}")
    print(f"{len(rows)} filters; {len(pts)} points where >= {need} of them agree")
    if show and pts:
        print("PLOT: " + json.dumps({"title": f"{need}+ filters agree", "lines": {}, "points": {f"a{i}": p for i, p in enumerate(pts)}, "note": f"filters: {', '.join(n for n, _, _ in rows)}"}))
    return pts
