"""Filter lab: dark-line filters (scikit-image, OpenCV, SimpleITK), stacking, k-means / GMM on the stack, candidate lines.

Used by the reviewer's filter_stack tool AND importable by the agent's own code in the sandbox:
    import sys; sys.path.insert(0, "/skills/trace-lab"); import lab
    ctx = lab.load("/case")                        # gray, tooth, inner (tooth minus the root wall), axis, crop box
    maps = lab.maps(ctx, ["sato", "objectness", "lcr"])     # one normalised 0..1 map per filter (crop size)
    st = lab.stack(ctx, maps, "gmm", k=3)          # "mean" | "min" | "kmeans" | "gmm": one 0..1 canal map
    lines = lab.lines(ctx, st, top_pct=92)         # {"S1": {"centreline": [[x, y]...], "stack": 0.6}} in image px
    lab.save(ctx, st, lines, "gmm of sato+objectness+lcr")  # /case/lab.json + /case/maps/lab.png; then call lab_candidates
Add your own filter: FILTERS["mine"] = lambda g: <float image, big on thin dark lines>. Pure numpy/scipy (no sklearn).
"""
import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.cluster.vq import kmeans2
from skimage.filters import frangi, meijering, sato
from skimage.graph import route_through_array
from skimage.morphology import disk, skeletonize

try:
    import SimpleITK as sitk
except ImportError:  # the host env has it too; only a stripped sandbox would not
    sitk = None


def _objectness(g):
    """SimpleITK multi-scale line detector (object dimension 1, DARK objects), strongest of two scales"""
    gs = sitk.GetImageFromArray(g.astype(np.float32))
    return np.max([sitk.GetArrayFromImage(sitk.ObjectnessMeasure(sitk.DiscreteGaussian(gs, s * s), 0.5, 2.0, 1.0, False, 1, False))
                   for s in (1.5, 2.5)], axis=0)


def _gabor(g):
    k = lambda t: cv2.getGaborKernel((41, 41), 6, t, 14, 0.5, 0)  # noqa: E731
    return np.max([np.maximum(-cv2.filter2D(g - g.mean(), -1, k(t)), 0) for t in np.deg2rad(np.arange(0, 180, 22.5))], axis=0)


FILTERS = {
    "sato": lambda g: sato(g, sigmas=(2, 3, 4), black_ridges=True),
    "frangi": lambda g: frangi(g, sigmas=(2, 3, 4), black_ridges=True),
    "meijering": lambda g: meijering(g, sigmas=(2, 3), black_ridges=True),
    "tophat": lambda g: cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, disk(10).astype(np.uint8)),
    "lcr": lambda g: np.maximum(cv2.GaussianBlur(g, (0, 0), 12) - cv2.GaussianBlur(g, (0, 0), 2), 0),
    "gabor": _gabor,
    "negative": lambda g: 255 - g,  # the film's negative: a canal is bright
    "dog": lambda g: np.maximum(cv2.GaussianBlur(g, (0, 0), 6) - cv2.GaussianBlur(g, (0, 0), 1.5), 0),
}
if sitk:
    FILTERS["objectness"] = _objectness


def context(gray, tooth, axis, g=None):
    """the crop the filters run on: tooth bbox + 20 px, smoothed CLAHE gray, 'inner' = tooth away from the root wall"""
    h, w = gray.shape
    ys, xs = np.nonzero(tooth)
    x0, y0, x1, y1 = max(0, xs.min() - 20), max(0, ys.min() - 20), min(w, xs.max() + 21), min(h, ys.max() + 21)
    g = (cv2.GaussianBlur(cv2.createCLAHE(2.0, (8, 8)).apply(gray), (0, 0), 1.5) if g is None else g).astype(np.float32)[y0:y1, x0:x1]
    t = tooth[y0:y1, x0:x1].astype(bool)
    inner = t & (cv2.distanceTransform(t.astype(np.uint8), cv2.DIST_L2, 5) >= 12)
    a = np.asarray(axis["apex_xy"], float) - np.asarray(axis["crown_xy"], float)
    return SimpleNamespace(gray=gray, g=g, tooth=t, inner=inner, x0=x0, y0=y0, x1=x1, y1=y1, axis=axis,
                           L=float(np.linalg.norm(a)), a=a / (np.linalg.norm(a) + 1e-9))


def load(case="/case"):
    gray = cv2.imread(os.path.join(case, "image.png"), cv2.IMREAD_GRAYSCALE)
    ctx = context(gray, np.load(os.path.join(case, "tooth.npy")).astype(bool), json.load(open(os.path.join(case, "result.json")))["axis"])
    ctx.case = case
    ctx.canals = [c["centreline"] for c in json.load(open(os.path.join(case, "result.json")))["canals"]]
    return ctx


def maps(ctx, names):
    """one filter response per name, each scaled to 0..1 by its own 50th..99.5th percentile inside the tooth"""
    out = []
    for n in names:
        r = FILTERS[n](ctx.g.astype(np.float32)).astype(np.float32)
        lo, hi = np.percentile(r[ctx.inner], [50, 99.5])
        out.append(np.clip((r - lo) / (hi - lo + 1e-6), 0, 1))
    return out


def _gmm(X, mu, iters=25):
    """diagonal-covariance EM started at k-means centres -> responsibilities (N, k)"""
    k = len(mu)
    var, w = np.tile(X.var(0) + 1e-4, (k, 1)), np.full(k, 1 / k)
    for _ in range(iters):
        ll = np.stack([np.log(w[j]) - 0.5 * (np.log(2 * np.pi * var[j]) + (X - mu[j]) ** 2 / var[j]).sum(1) for j in range(k)], 1)
        r = np.exp(ll - ll.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-9
        w, mu = nk / len(X), (r.T @ X) / nk[:, None]
        var = np.stack([(r[:, j:j + 1] * (X - mu[j]) ** 2).sum(0) / nk[j] for j in range(k)]) + 1e-4
    return r, mu, var, w


def stack(ctx, ms, mode="mean", weights=None, k=3):
    """combine the maps into ONE 0..1 canal map (zero outside 'inner'). mean/min of the filters, or cluster the
    per-pixel feature vectors with k-means / a Gaussian mixture and return the canal cluster (the one with the
    strongest mean response): its membership / posterior."""
    ms = np.asarray(ms)
    if mode in ("mean", "min"):
        wt = np.asarray(weights or [1.0] * len(ms), float)
        st = ms.min(0) if mode == "min" else np.tensordot(wt / wt.sum(), ms, axes=1)
    else:
        X = ms[:, ctx.inner].T.astype(np.float64)  # (pixels, filters)
        fit = X[np.random.default_rng(0).choice(len(X), min(len(X), 60000), replace=False)]
        mu, _ = kmeans2(fit, k, minit="++", seed=0)
        if mode == "gmm":
            _, mu, var, w = _gmm(fit, mu)
            ll = np.stack([np.log(w[j]) - 0.5 * (np.log(2 * np.pi * var[j]) + (X - mu[j]) ** 2 / var[j]).sum(1) for j in range(len(mu))], 1)
            p = np.exp(ll - ll.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
        else:
            p = np.eye(len(mu))[np.argmin(((X[:, None] - mu[None]) ** 2).sum(2), 1)]
        st = np.zeros(ctx.inner.shape, np.float32)
        st[ctx.inner] = p[:, int(np.argmax(mu.mean(1)))]
    return np.where(ctx.inner, st, 0).astype(np.float32)


def lines(ctx, st, top_pct=92.0, existing=None):
    """long thin lines of the stack along the root -> {"S1": {"centreline": [[x, y]...], "stack": mean value}} (image px).
    Lines lying on a canal in `existing` (default: ctx.canals) are skipped and counted in lines.skipped."""
    existing = getattr(ctx, "canals", []) if existing is None else existing
    sk = skeletonize(st >= np.percentile(st[ctx.inner], top_pct)) & (st > 0)
    n, lab = cv2.connectedComponents(sk.astype(np.uint8), connectivity=8)
    out, skipped = {}, 0
    near = lambda p: any(len(c) and (np.linalg.norm(np.asarray(c, float)[None] - p[:, None], axis=2).min(1) < 12).mean() > 0.5 for c in existing)  # noqa: E731
    for i in range(1, n):
        py, px = np.nonzero(lab == i)
        t = (px + ctx.x0 - ctx.axis["crown_xy"][0]) * ctx.a[0] + (py + ctx.y0 - ctx.axis["crown_xy"][1]) * ctx.a[1]
        if t.max() - t.min() < 0.25 * ctx.L:  # a canal runs along the root: short bits and cross lines are noise
            continue
        a_, b_ = (py[t.argmin()], px[t.argmin()]), (py[t.argmax()], px[t.argmax()])
        leg, _ = route_through_array(1.0 - st + 0.02, a_, b_, geometric=True)
        path = np.array([(x + ctx.x0, y + ctx.y0) for y, x in leg], float)
        if near(path):
            skipped += 1
            continue
        keep = np.vstack([path[:: max(1, len(path) // 30)], path[-1:]]).round(1)
        out[f"S{len(out) + 1}"] = {"centreline": keep.tolist(),
                                   "stack": round(float(st[(path[:, 1] - ctx.y0).astype(int), (path[:, 0] - ctx.x0).astype(int)].mean()), 2)}
    lines.skipped = skipped
    return out


def sheet(ctx, st, found, title):
    """tooth | stack heat map | candidate lines, as one BGR image"""
    plain = cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(ctx.gray)[ctx.y0:ctx.y1, ctx.x0:ctx.x1], cv2.COLOR_GRAY2BGR)
    heat, over = cv2.applyColorMap((st * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), plain.copy()
    for name, c in found.items():
        p = (np.asarray(c["centreline"]) - (ctx.x0, ctx.y0)).astype(np.int32)
        cv2.polylines(over, [p], False, (0, 255, 255), 2)
        cv2.putText(over, name, tuple(int(v) for v in p[len(p) // 2] + (6, 0)), 0, 0.8, (0, 255, 255), 2)
    k = min(330 / plain.shape[1], 520 / plain.shape[0])
    tiles = [cv2.resize(t, (int(plain.shape[1] * k), int(plain.shape[0] * k))) for t in (plain, heat, over)]
    for t, name in zip(tiles, ("tooth", title[:40], "candidates")):
        cv2.putText(t, name, (6, 18), 0, 0.5, (255, 255, 255), 2)
    return np.hstack(tiles)


def save(ctx, st, found, title, case=None):
    """what the agent's code hands to the reviewer: /case/lab.json (lines) + /case/maps/lab.png (the sheet)"""
    case = case or ctx.case
    os.makedirs(os.path.join(case, "maps"), exist_ok=True)
    cv2.imwrite(os.path.join(case, "maps", "lab.png"), sheet(ctx, st, found, title))
    json.dump({"title": title, "lines": found}, open(os.path.join(case, "lab.json"), "w"))
    return f"{len(found)} line(s) saved: call the lab_candidates tool"


if __name__ == "__main__":  # self-check: two dark lines in a synthetic tooth, every stack mode must find both
    img = np.full((400, 300), 160, np.uint8)
    cv2.polylines(img, [np.array([[150, 60], [170, 180], [150, 340]], np.int32)], False, 90, 7)
    cv2.line(img, (190, 60), (190, 340), 90, 5)
    tooth = np.zeros(img.shape, bool)
    tooth[30:370, 80:230] = True
    c = context(img, tooth, {"crown_xy": [150, 30], "apex_xy": [150, 370]})
    ms = maps(c, ["sato", "objectness", "lcr"])
    for mode in ("mean", "min", "kmeans", "gmm"):
        found = lines(c, stack(c, ms, mode, k=3), 90, existing=[])
        xs = sorted(round(np.mean([q[0] for q in v["centreline"]])) for v in found.values())
        assert len(xs) == 2 and abs(xs[0] - 160) < 12 and abs(xs[1] - 190) < 8, (mode, xs)
    print("lab ok")
