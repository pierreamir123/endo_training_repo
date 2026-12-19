"""Trace root canals of one tooth on a periapical X-ray + its PRNet mask.

    python /skills/canal-trace/trace.py [/case] [--methods profile,ridge,tophat,minpath] [--min-agree 2]
                                        [--enhance none|tvclahe] [--prom 0.06] [--hidden-len 0.25]

Hidden-canal methods (each proposes tracks on its own; a hidden canal needs --min-agree technique families to agree (a single family, e.g. profile alone, confirms nothing);
--methods all = every method below, plus frangi, gabor, lcr, gmm, kmeans - see SKILL.md):
  profile  dark valleys in the cross-section intensity profile (default; the original method)
  ridge    multi-scale Hessian dark-ridge filter (Sato), sigmas from the expected canal width
  tophat   horizontal black top-hat: dark gaps narrower than ~3 canal widths
  minpath  minimal-cost path orifice -> apex through the ridge map, avoiding the visible canal corridor
--enhance tvclahe: total-variation denoise + CLAHE before the search (93-98% canal detection vs CBCT in
  PMC12347500). Fast breaks (visible canal fading / ending early = probable split) are always reported.

Reads  <case>/image.png (gray), <case>/mask.npy (0 bg, 1 Tooth, 2 Bone, 3 RCF, 4 Crown, 6 Filling, 7 Pulp),
       <case>/roi.json {"tooth_xy": [x, y], "mm_per_px": float|null, "projection": "straight|mesial|distal"}
Writes <case>/result.json and <case>/overlay.png, and prints the result JSON.

Method: tooth = mask component under the click; long axis by PCA, apex = end with more bone; sample
cross-sections every STEP px from crown to apex. Per section: canal-mask runs = visible canals; dark
valleys in the image profile inside the root (not near its walls) away from visible ones = hidden-canal
candidates. Detections are linked level to level into tracks; the per-level canal count, compressed,
gives the configuration (1-2-1 ...) -> Vertucci type. Lengths are measured along each track.
"""
import argparse
import os
import json

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.segmentation import watershed

_p = argparse.ArgumentParser()
_p.add_argument("case", nargs="?", default="/case")
_p.add_argument("--methods", default="profile", type=lambda x: [m.strip() for m in x.split(",") if m.strip()])
_p.add_argument("--min-agree", type=int, default=2,
                help="technique FAMILIES (filters / clustering / profile) that must agree on a hidden canal")
_p.add_argument("--enhance", default="none", choices=["none", "tvclahe"])
_p.add_argument("--prom", type=float, default=None)
_p.add_argument("--hidden-len", type=float, default=None)
_p.add_argument("--gmm-k", type=int, default=0, help="number of GMM clusters; 0 = choose 2 or 3 by BIC")
ARGS = _p.parse_args(None if __name__ == "__main__" else [])  # importable (server, app) with defaults
ALL_METHODS = ["profile", "ridge", "frangi", "tophat", "gabor", "lcr", "gmm", "kmeans", "minpath"]
if "all" in ARGS.methods:
    ARGS.methods = ALL_METHODS
CASE = ARGS.case
CANAL_MM = 0.3    # expected canal width (mm) -> ridge sigmas / top-hat size
# Crown (4) left out of the tooth: the model often fires it on soft tissue, which inflates length.
# ponytail: so a crowned tooth measures from the crown margin; add 4 back per case if needed.
TOOTH_SET, CANAL_SET, CROWN_SET = (1, 3, 4, 6, 7), (3, 7), (4, 6)  # tooth = dentin + RCF + crown + fillings + pulp
STEP = 2          # px between cross-sections
MARGIN = 0.18     # fraction of root width ignored at each wall (dark PDL space would read as a canal)
JUMP, GAP = 6, 12  # px: max lateral move / max missing run when linking detections into a track
ALONG = 20        # px of root length the intensity profile is averaged over before the valley search
PROM = ARGS.prom or 0.06            # min valley depth, as a fraction of the tooth's intensity range
HIDDEN_LEN = ARGS.hidden_len or 0.25  # a hidden candidate must run >= this fraction of the tooth, at >= 1.5x threshold
# Priors: FDI -> (name, share of teeth with >= k canals, k, usual anatomy). Premolars after Vertucci 1984;
# molars approximate (literature varies by population). Used only to WARN when fewer canals are found than
# the tooth usually has - never to add canals.
_P = {
    4: ("maxillary 1st premolar", 0.90, 2, "IV ~62%, II ~18%; 2 roots in ~54% (micro-CT, Sci Rep 2025)"),
    5: ("maxillary 2nd premolar", 0.52, 2, "I ~48%, II ~22%, V ~11%"),
    6: ("maxillary 1st molar", 0.95, 3, "3 roots (MB, DB, P); 2nd MB canal (MB2) ~60%"),
    7: ("maxillary 2nd molar", 0.90, 3, "3 roots, often fused; MB2 ~35%"),
}
_M = {
    4: ("mandibular 1st premolar", 0.30, 2, "I ~70%, V ~24%; IX (1 canal -> 3) seen in grooved roots, 16/105 in one micro-CT study"),
    5: ("mandibular 2nd premolar", 0.03, 2, "I ~97%"),
    6: ("mandibular 1st molar", 0.95, 3, "2 roots (M, D); 3 canals ~65%, 4 (2nd distal) ~30%"),
    7: ("mandibular 2nd molar", 0.85, 3, "2 roots, C-shaped ~10%; 3 canals ~75%"),
}
PRIORS = {q * 10 + t: (_P if q in (1, 2) else _M)[t] for q in (1, 2, 3, 4) for t in (4, 5, 6, 7)}
# Root-count priors: FDI -> (share of teeth with >= k roots, k, source). Warning only, never adds a root.
ROOT_PRIORS = {14: (0.54, 2, "micro-CT, 151 teeth, Sci Rep 2025"), 24: (0.54, 2, "micro-CT, 151 teeth, Sci Rep 2025")}
# Canal-COUNT prevalence per tooth type (approximate; populations vary a lot). (upper?, tooth digit) -> {count: share}
#   upper 1st molar: MB2 ~70% (global CBCT meta-analysis, Martins 2019); MB3 / 2 palatal canals rare
#   upper 2nd molar: MB2 ~39% (same review); fused 2-canal forms occasional
#   lower 1st molar: 2nd distal canal ~30%; middle mesial canal ~4-5% (CBCT meta-analyses 2023/2024)
#   lower 2nd molar: C-shaped / 2-canal ~10%; middle mesial ~1%
#   premolars: Vertucci 1984 + CBCT studies (3 canals: 0.5-6% upper 1st, 0.2-5% lower 1st)
COUNT_PRIORS = {
    (True, 4): {1: 0.10, 2: 0.87, 3: 0.03}, (True, 5): {1: 0.48, 2: 0.51, 3: 0.01},
    (True, 6): {3: 0.30, 4: 0.66, 5: 0.04}, (True, 7): {2: 0.03, 3: 0.58, 4: 0.39},
    (False, 4): {1: 0.70, 2: 0.29, 3: 0.01}, (False, 5): {1: 0.97, 2: 0.025, 3: 0.005},
    (False, 6): {3: 0.62, 4: 0.33, 5: 0.05}, (False, 7): {2: 0.10, 3: 0.78, 4: 0.11, 5: 0.01},
}
MISS = 0.35  # chance one real canal shows NO candidate on a single 2-D view (overlapping buccal/lingual canals)
VERTUCCI = {(1,): "I", (2, 1): "II", (1, 2, 1): "III", (2,): "IV", (1, 2): "V", (2, 1, 2): "VI",
            (1, 2, 1, 2): "VII", (3,): "VIII", (1, 3): "IX"}  # IX = Sert & Bayirli: one canal splitting into three


def runs(b):
    """bool 1-D -> [(start, end_exclusive)]"""
    d = np.diff(np.r_[0, b.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def tooth_component(mask, x, y, core=0.4):
    """Tooth under the click. Neighbours touching at contact points are split by a distance-transform
    watershed: one seed per thick body (EDT > core * max), so the narrow contact becomes the cut.
    ponytail: a very thin tooth next to a thick one can lose its seed - lower `core` for that case."""
    t = cv2.morphologyEx(np.isin(mask, TOOTH_SET).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(t, cv2.DIST_L2, 5)
    seeds = cv2.connectedComponents((dist > core * dist.max()).astype(np.uint8))[1]
    lab = watershed(-dist, seeds, mask=t > 0)
    k = lab[y, x]
    if k == 0:  # click just outside: take the nearest tooth pixel
        iy, ix = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
        k = lab[iy[y, x], ix[y, x]]
    return lab == k


def teeth_axis(mask):
    """unit (x, y) direction the teeth point: area-weighted mean orientation of the canal (pulp/RCF) blobs,
    averaged on doubled angles so up and down count the same. No canals -> the image's long side."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(np.isin(mask, CANAL_SET).astype(np.uint8))
    acc = np.zeros(2)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < 300:
            continue
        P = np.argwhere(lab == k)[:, ::-1].astype(float)
        vx, vy = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
        a = 2 * np.arctan2(vy, vx)
        acc += st[k, cv2.CC_STAT_AREA] * np.array([np.cos(a), np.sin(a)])
    if not acc.any():
        return np.array([0.0, 1.0]) if mask.shape[0] >= mask.shape[1] else np.array([1.0, 0.0])
    a = np.arctan2(acc[1], acc[0]) / 2
    return np.array([np.cos(a), np.sin(a)])


def tooth_instances(mask, min_area=0.01):
    """-> int32 label map, one id per tooth (0 = not tooth).
    Touching teeth are one blob in the segmentation. Distance-transform peaks seed a watershed that cuts the blob
    at its narrow places - into side-by-side teeth, but also crown/root pieces of one tooth. Teeth on a periapical
    stand roughly parallel, along the canals: pieces stacked ALONG that axis are one tooth and are merged; pieces
    side by side ACROSS it are neighbours and stay apart.
    ponytail: one global axis; strongly tilted neighbours can mis-merge - shift+click / re-select covers that."""
    from skimage.feature import peak_local_max
    h, w = mask.shape
    t = cv2.morphologyEx(np.isin(mask, TOOTH_SET).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    dist = cv2.distanceTransform(t, cv2.DIST_L2, 5)
    comp = cv2.connectedComponents(t)[1]
    pk = peak_local_max(dist, min_distance=max(20, int(0.06 * min(h, w))), labels=comp,
                        threshold_abs=0.25 * float(dist.max()), exclude_border=False)
    seeds = np.zeros(t.shape, np.int32)
    seeds[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-dist, seeds, mask=t > 0).astype(np.int32)
    lab[(t > 0) & (lab == 0)] = comp[(t > 0) & (lab == 0)] + len(pk)  # blobs too thin for a peak: their own tooth
    axis = teeth_axis(mask)
    ids = [i for i in np.unique(lab) if i]
    cen = {i: np.argwhere(lab == i).mean(0)[::-1] for i in ids}  # (x, y)
    width = {i: 2 * float(dist[lab == i].max()) for i in ids}
    parent = {i: i for i in ids}
    root = lambda i: i if parent[i] == i else root(parent[i])  # noqa: E731
    for i in ids:
        ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (lab != i) & (lab > 0)
        for j, border in zip(*np.unique(lab[ring], return_counts=True)):
            v = cen[j] - cen[i]
            along = abs(v @ axis) / (np.linalg.norm(v) + 1e-6)
            # a root straight under its crown, joined across its whole width, is one tooth even when a single slanted
            # canal has tilted the estimated axis (side-by-side neighbours are never mostly vertical like this)
            root_below = abs(v[1]) > 0.9 * np.linalg.norm(v) and border > 0.8 * min(width[i], width[j])
            # unless the teeth clearly lie on their side, two pieces next to each other horizontally are neighbours
            beside = abs(v[1]) < 0.5 * np.linalg.norm(v) and abs(axis[0]) < 0.9
            if root_below or not beside and along > 0.8 and border > 0.3 * min(width[i], width[j]):
                parent[root(j)] = root(i)
    out = np.zeros_like(lab)
    k = 0
    for r in sorted({root(i) for i in ids}):
        m = np.isin(lab, [i for i in ids if root(i) == r])
        if m.sum() >= min_area * h * w:
            k += 1
            out[m] = k
    return out


def tooth_in_box(mask, box):
    """Tooth pixels inside the box [x0, y0, x1, y1]; keeps the component at the box centre (else the largest),
    so slivers of the neighbours that the box clips are dropped."""
    h, w = mask.shape
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
    y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    t = np.zeros(mask.shape, np.uint8)
    t[y0:y1, x0:x1] = np.isin(mask[y0:y1, x0:x1], TOOTH_SET)
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(t)
    if n < 2:
        raise SystemExit("no tooth segmented inside the box")
    k = lab[(y0 + y1) // 2, (x0 + x1) // 2]
    if k == 0 or stats[k, cv2.CC_STAT_AREA] < 0.3 * stats[1:, cv2.CC_STAT_AREA].max():
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


def frame(tooth, mask):
    """-> centre c, unit axis d (crown -> apex), normal n, s-range [s0, s1], half-width W"""
    ys, xs = np.nonzero(tooth)
    P = np.c_[xs, ys].astype(float)
    c = P.mean(0)
    d = np.linalg.svd(P - c, full_matrices=False)[2][0]
    n = np.array([-d[1], d[0]])
    t, u = (P - c) @ d, (P - c) @ n
    W = np.abs(u).max() + 4

    def near_end(cls, sign):  # class pixels around one end, within the tooth's lateral extent
        by, bx = np.nonzero(np.isin(mask, cls))
        Q = np.c_[bx, by] - c
        tq, uq = Q @ d, Q @ n
        lim = t.max() if sign > 0 else -t.min()
        return int(((sign * tq > 0.6 * lim) & (sign * tq < lim + 40) & (np.abs(uq) < W)).sum())

    score = lambda s: near_end((2,), s) - near_end(CROWN_SET, s)  # noqa: E731
    if score(-1) > score(1):
        d, n, t = -d, -n, -t
    return c, d, n, t.min(), t.max(), W


def sample(arr, c, d, n, s, u, order):
    S, U = np.meshgrid(s, u, indexing="ij")
    X, Y = c[0] + S * d[0] + U * n[0], c[1] + S * d[1] + U * n[1]
    return ndi.map_coordinates(arr, [Y, X], order=order, mode="constant")


def xy(c, d, n, pts):
    pts = np.asarray(pts, float)
    return c + pts[:, :1] * d + pts[:, 1:] * n


def enhance(gray, how):
    """-> float32 image 0..255. tvclahe = total-variation denoise, then CLAHE (TV-CLAHE, PMC12347500)."""
    g = gray.astype(np.float32)
    if how == "tvclahe":
        from skimage.exposure import equalize_adapthist
        from skimage.restoration import denoise_tv_chambolle
        g = equalize_adapthist(denoise_tv_chambolle(g / 255.0, weight=0.05), clip_limit=0.01) * 255.0
    return g.astype(np.float32)


def link(dets):
    """detections (sorted by level) -> tracks: each det joins the nearest track that ended just above it"""
    tracks = []
    for det in dets:
        i, v = det[0], det[1]
        best = min((t for t in tracks if 0 < i - t[-1][0] <= GAP // STEP and abs(t[-1][1] - v) <= JUMP),
                   key=lambda t: abs(t[-1][1] - v), default=None)
        if best is not None:
            best.append(det)
        else:
            tracks.append([det])
    return tracks


def rejoin(tracks, nlev):
    """one canal broken by a faint stretch: the next piece starts soon after, at about the same u"""
    joined = []
    for t in sorted(tracks, key=lambda t: t[0][0]):
        prev = next((p for p in joined if -0.03 * nlev < t[0][0] - p[-1][0] <= 0.08 * nlev
                     and abs(t[0][1] - p[-1][1]) <= 2 * JUMP), None)
        if prev is not None:
            prev.extend(t)
        else:
            joined.append(t)
    return joined


PROB_METHODS = ("gmm", "kmeans")  # maps are probabilities: fixed threshold instead of a robust one
PROB_THR = 0.5


def gmm_em(X, k, iters=80, seed=0):
    """Diagonal Gaussian mixture by EM (no sklearn in the sandbox). X: (n, f). -> means, vars, weights, BIC"""
    rng = np.random.default_rng(seed)
    n, f = X.shape
    mu = X[rng.choice(n, k, replace=False)]
    mu = mu[np.argsort(mu.sum(1))]
    var = np.tile(X.var(0) + 1e-6, (k, 1))
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        lp = (np.log(w)[None] - 0.5 * (((X[:, None] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(2))
        mx = lp.max(1, keepdims=True)
        ll = mx[:, 0] + np.log(np.exp(lp - mx).sum(1))
        r = np.exp(lp - ll[:, None])
        nk = r.sum(0) + 1e-9
        w, mu = nk / n, (r.T @ X) / nk[:, None]
        var = (r.T @ (X ** 2)) / nk[:, None] - mu ** 2 + 1e-6
    bic = -2 * ll.sum() + (k * 2 * f + k - 1) * np.log(n)
    return mu, var, w, bic


def gmm_post(X, mu, var, w, comp):
    lp = (np.log(w)[None] - 0.5 * (((X[:, None] - mu[None]) ** 2) / var[None] + np.log(2 * np.pi * var[None])).sum(2))
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp)
    return p[:, comp] / p.sum(1)


def get_map(meth, I0, wpx, cache):
    """strength map over the straightened root (rows = levels, cols = across the root); high = canal-like.
    cache["_A"] (root-interior mask) must be set by the caller for gmm / kmeans."""
    if meth in cache:
        return cache[meth]
    al = max(1, ALONG // STEP)
    along = lambda x: ndi.uniform_filter1d(x.astype(np.float32), al, axis=0)  # noqa: E731 - canals run along
    hw = max(7, int(3 * wpx)) | 1
    if meth == "ridge":  # Hessian dark-ridge filter over a few scales around the canal width (Sato)
        from skimage.filters import sato
        m = along(sato(I0, sigmas=[max(1.0, wpx / 4), max(1.5, wpx / 3), max(2.0, wpx / 2)], black_ridges=True))
    elif meth == "frangi":  # Frangi vesselness: tubularity from Hessian eigenvalue ratios, dark tubes
        from skimage.filters import frangi
        m = along(frangi(I0, sigmas=[max(1.0, wpx / 4), max(1.5, wpx / 3), max(2.0, wpx / 2)], black_ridges=True))
    elif meth == "tophat":  # dark gaps narrower than ~3 canal widths, across the root only
        m = along(ndi.grey_closing(I0, size=(1, hw)) - I0)
    elif meth == "gabor":  # even Gabor tuned to a dark band of canal width running along the root (vertical)
        from skimage.filters import gabor
        zm = I0 - ndi.uniform_filter(I0, (1, hw))  # the kernel isn't zero-mean: remove the local level first
        re, _ = gabor(zm, frequency=1.0 / max(4.0, 2.5 * wpx), theta=0, sigma_x=max(2.0, wpx / 2), sigma_y=max(4.0, 2 * wpx))
        m = along(-re)  # signed: clipping at 0 would zero the median and spread, collapsing the threshold
    elif meth == "lcr":  # local contrast ratio: centre darker than both sides 1.2 canal widths away, / local std
        sh = max(2, int(round(1.2 * wpx)))
        side = np.minimum(np.roll(I0, sh, 1), np.roll(I0, -sh, 1))  # both sides must be brighter
        sd = np.sqrt(np.clip(ndi.uniform_filter(I0 ** 2, hw) - ndi.uniform_filter(I0, hw) ** 2, 0, None)) + 1.0
        m = along(np.clip(side - I0, 0, None) / sd)
    elif meth in PROB_METHODS:
        A = cache["_Ah"]  # root interior minus the visible canal's corridor: the class we want is a SECOND canal
        Ia = along(I0)
        # radiolucency relative to its own cross-section (root thickness changes the raw level along the root);
        # deliberately NOT a neighbourhood residual, which would duplicate tophat and fake agreement
        med = np.array([np.median(Ia[i][A[i]]) if A[i].any() else 0.0 for i in range(len(Ia))], np.float32)
        dark = med[:, None] - Ia
        if meth == "gmm":
            F = dark[..., None]
        else:
            resid = ndi.grey_closing(Ia, size=(1, hw)) - Ia      # darker than its across-root neighbourhood
            F = np.stack([dark, resid, get_map("ridge", I0, wpx, cache), get_map("lcr", I0, wpx, cache)], -1)
        X = F[A]
        mu_f, sd_f = X.mean(0), X.std(0) + 1e-6
        Z = (F - mu_f) / sd_f
        X = Z[A]
        sub = X[np.random.default_rng(0).choice(len(X), min(len(X), 20000), replace=False)]
        m = np.zeros(I0.shape, np.float32)
        # a canal is a thin structure: its class must be a small minority, clearly apart from dentin. Otherwise the
        # mixture is just splitting dentin noise in two, and the method reports nothing (map stays 0).
        if meth == "gmm":  # canal = the most radiolucent component; 2 vs 3 components by BIC
            fits = [gmm_em(sub, k) for k in ([ARGS.gmm_k] if ARGS.gmm_k else (2, 3))]
            mu, var, w, _ = min(fits, key=lambda f: f[3])
            comp = int(np.argmax(mu.sum(1)))
            rest = [j for j in range(len(w)) if j != comp]
            gap = (mu[comp, 0] - max(mu[j, 0] for j in rest)) / np.sqrt(max(var[j, 0] for j in rest))
            # measured: real canal-free roots give gap 2.1-2.6 (dentin texture), the synthetic faint canal 7.6
            # darker than the canal class mean is at least as canal-like: without the clip a very dark lumen falls
            # in the Gaussian's tail, goes to a wider class and shows as a black slit inside the canal
            post = gmm_post(np.minimum(X, mu[comp]), mu, var, w, comp)
            view = np.zeros(I0.shape, np.float32)
            view[A] = post
            cache["_gmm_view"] = view  # shown to the dentist even when gated, so the tab is never a black square
            cache["_gmm_note"] = f"{len(w)} classes, darkest {w[comp]:.0%} of the root, {gap:.1f} SD from dentin"
            if w[comp] < 0.2 and gap > 3.0:
                m[A] = post
            else:
                cache["_gmm_note"] += " - not a separate canal class, method reports nothing"
            cache["_gmm_k"] = len(w)
        else:  # k-means on [darkness, residual, ridge, lcr]; canal cluster = highest summed centroid
            from scipy.cluster.vq import kmeans2
            cent, lab_s = kmeans2(sub, 3, minit="++", seed=0)
            comp = int(np.argmax(cent.sum(1)))
            share = float((lab_s == comp).mean())
            d2 = ((X[:, None] - cent[None]) ** 2).sum(2)
            lab = np.full(I0.shape, -1, np.int16)
            lab[A] = np.argmin(d2, 1)
            cache["_kmeans_labels"], cache["_kmeans_canal"] = lab, comp
            others = [j for j in range(3) if j != comp]
            apart = min(np.linalg.norm(cent[comp] - cent[j]) for j in others)
            e = np.exp(-(d2 - d2.min(1, keepdims=True)))
            view = np.zeros(I0.shape, np.float32)
            view[A] = e[:, comp] / e.sum(1)                     # soft membership of the canal cluster
            cache["_kmeans_view"] = along(view)  # shown as an overlay even when gated, like _gmm_view
            if share < 0.25 and apart > 1.5:
                m[A] = view[A]
        m = along(m)
    else:
        raise SystemExit(f"unknown method {meth}")
    cache[meth] = m.astype(np.float32)
    return cache[meth]


def robust_thr(vals, k=4.0):
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    return med + k * max(mad, 1e-6 + 0.05 * abs(med))


def interior_vals(M, interior):
    v = [M[i, lo:hi] for i, (spans, _) in interior.items() for lo, hi, _ in spans]
    return np.concatenate(v) if v else np.zeros(1)


def hidden_dets(meth, I, I0, interior, prom, wpx, cache):
    """hidden-canal detections of one method, away from the visible canal; score = strength / threshold"""
    keep = max(4.0, 0.5 * wpx)
    dets = []
    if meth == "profile":
        for i, (spans, vis) in interior.items():
            for lo, hi, w in spans:
                pk, pr = find_peaks(-I[i, lo:hi], prominence=prom, width=(1, 0.4 * w))
                dets += [(i, float(p), False, float(q) / prom, meth) for p, q in zip(pk + lo, pr["prominences"])
                         if all(abs(p - v) > keep for v in vis)]
        return dets
    M = get_map(meth, I0, wpx, cache)
    thr = PROB_THR if meth in PROB_METHODS else robust_thr(interior_vals(M, interior))
    for i, (spans, vis) in interior.items():
        for lo, hi, _ in spans:
            pk, _ = find_peaks(M[i, lo:hi], height=thr, distance=max(1, int(wpx)))
            dets += [(i, float(p), False, float(M[i, p]) / thr, meth) for p in pk + lo
                     if all(abs(p - v) > keep for v in vis)]
    return dets


def minpath(I0, interior, k_start, wpx, nlev, cache):
    """cheapest path orifice -> apex through the ridge map, forbidden: outside the root and the visible-canal
    corridor. Returns [track] when the path stays on real ridge, else []."""
    from skimage.graph import route_through_array
    R = get_map("ridge", I0, wpx, cache)
    A = np.zeros(R.shape, bool)
    corridor = max(4, int(0.6 * wpx))
    for i, (spans, vis) in interior.items():
        for lo, hi, _ in spans:
            A[i, lo:hi] = True
        for v in vis:
            A[i, max(0, int(v) - corridor):int(v) + corridor + 1] = False
    rows = np.flatnonzero(A.any(1))
    if len(rows) < HIDDEN_LEN * nlev:
        return []
    thr = robust_thr(R[A])
    vis_u = [v for _, vis in interior.values() for v in vis]
    mid = float(np.median(vis_u)) if vis_u else None
    cols = np.arange(R.shape[1])
    out = []
    # the visible canal's corridor splits the root in two: search each side on its own
    for side in ([cols < mid, cols > mid] if mid is not None else [cols >= 0]):
        As = A & side[None, :]
        rows = np.flatnonzero(As.any(1))
        if len(rows) < HIDDEN_LEN * nlev:
            continue
        cost = np.where(As, 1.0 / (0.05 + np.clip(R / thr, 0, 5)), 1e3)
        # endpoints on the strongest ridge in the top / bottom quarter of this side
        q = max(1, len(rows) // 4)
        Rm = np.where(As, R, -np.inf)
        p0 = np.unravel_index(np.argmax(Rm[rows[:q]]), (q, R.shape[1]))
        p1 = np.unravel_index(np.argmax(Rm[rows[-q:]]), (q, R.shape[1]))
        path = np.array(route_through_array(cost, (rows[p0[0]], p0[1]), (rows[-q:][p1[0]], p1[1]),
                                            fully_connected=True, geometric=True)[0])
        if (~As[path[:, 0], path[:, 1]]).mean() > 0.1:  # had to cut through forbidden ground: no real path
            continue
        per_row = {}
        for r, cc in path:
            per_row.setdefault(int(r), []).append(cc)
        t = [(r, float(np.mean(cs)), False, float(R[r, int(np.mean(cs))]) / thr, "minpath")
             for r, cs in sorted(per_row.items())]
        # the canal is the longest stretch of the path that sits on real ridge
        on = ndi.uniform_filter1d(np.array([x[3] for x in t]), 9) >= 1.0
        best = max(runs(on), key=lambda r: r[1] - r[0], default=None)
        if best is None:
            continue
        t = t[best[0]:best[1]]
        if t[-1][0] - t[0][0] >= HIDDEN_LEN * nlev and np.mean([x[3] for x in t]) >= 1.5:
            out.append(t)
    return out


def supported(methods, minimum):
    """Correlated filters and bookkeeping tags cannot cast independent votes."""
    return len({FAMILY[m] for m in methods if m in FAMILY}) >= minimum


def consensus(cands, min_agree):
    """group candidate tracks that run together (same place, >= half their common length); a group is a hidden
    canal when it holds tracks from >= min_agree distinct technique FAMILIES (see FAMILY). ridge, frangi, tophat,
    gabor and lcr are all dark-ridge filters on the same pixels: together they are ONE vote, not five. If fewer
    families were run than min_agree, nothing can be confirmed and every candidate is rejected (the bar is never
    lowered to fit what ran). -> accepted [(track, methods)], rejected [same]"""
    need = min_agree

    def agree(a, b):
        ua, ub = {q[0]: q[1] for q in a}, {q[0]: q[1] for q in b}
        common = set(ua) & set(ub)
        return len(common) >= 0.5 * min(len(ua), len(ub)) and np.mean([abs(ua[k] - ub[k]) for k in common]) <= JUMP

    groups = []
    for t in sorted(cands, key=len, reverse=True):
        g = next((g for g in groups if agree(g[0], t)), None)
        g.append(t) if g is not None else groups.append([t])
    out = [(g[0], sorted({q[4] for t in g for q in t})) for g in groups]
    enough = lambda x: supported(x[1], need)  # noqa: E731
    return [x for x in out if enough(x)], [x for x in out if not enough(x)]


def fast_break(visible, I, nlev, wpx):
    """visible canal suddenly fading (abrupt narrowing) or ending well before the apex = probable split.
    Searched only in the middle + apical thirds of the canal: the coronal taper out of the pulp chamber is
    normal anatomy, and splits sit mid-root or apically."""
    out = []
    a, b = max(2, int(0.8 * wpx)), max(4, int(1.8 * wpx))  # background sampled just beyond the canal walls
    for t in visible:
        lv = np.array([q[0] for q in t])
        depth = []
        for i, v in zip(lv, (q[1] for q in t)):
            c = int(round(v))
            side = np.r_[I[i, max(0, c - b):max(0, c - a)], I[i, c + a:c + b]]
            depth.append(float(side.mean() - I[i, c]) if side.size else 0.0)
        depth = ndi.uniform_filter1d(np.array(depth), 7)
        for k in range(max(15, len(t) // 3), len(t) - 10):
            ref = np.median(depth[k - 15:k])
            if ref > 0 and depth[k] < 0.5 * ref and depth[k:k + 10].mean() < 0.5 * ref:
                out.append({"level": int(lv[k]), "track_start": int(lv[0]), "kind": "abrupt narrowing"})
                break
        if lv[-1] < 0.85 * nlev:
            out.append({"level": int(lv[-1]), "track_start": int(lv[0]), "kind": "canal ends before the apex"})
    return out


CAPTIONS = {
    "strip": "straightened root (crown at top, apex at bottom), the image every method searches",
    "overlay": "straightened root: green = visible canal, orange = accepted hidden canal, yellow = rejected candidate",
    "profile": "intensity averaged along the root: canals are the darker vertical bands",
    "ridge": "Sato Hessian dark-ridge response (bright = thin dark line at canal width)",
    "frangi": "Frangi vesselness (bright = dark tube-shaped structure)",
    "tophat": "black top-hat: dark gaps narrower than ~3 canal widths",
    "gabor": "Gabor filter tuned to a canal-width dark band running along the root",
    "lcr": "local contrast ratio: darker than both sides, relative to local noise",
    "gmm": "Gaussian-mixture posterior of the most radiolucent intensity class (canal likelihood)",
    "kmeans": "k-means clusters of [darkness, residual, ridge, contrast]; red = canal cluster",
    "minpath": "ridge map used as the minimal-path cost (dark = cheap path)",
}


def write_maps(I0, I, cache, A, visible, accepted, rejected, T):
    """every map of this run as a PNG in <case>/maps (cleared first), rows doubled to undo the 2-px level step.
    -> [{"name", "file", "caption"}] for result["images"]"""
    import shutil
    out_dir = f"{CASE}/maps"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    sizer = lambda im: cv2.resize(im, (im.shape[1], im.shape[0] * STEP), interpolation=cv2.INTER_NEAREST)  # noqa: E731

    def norm(m):
        v = m[A] if A.any() else m.ravel()
        lo, hi = np.percentile(v, [1, 99.5])
        return np.clip((m - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

    imgs = {"strip": cv2.cvtColor(norm(I0), cv2.COLOR_GRAY2BGR), "profile": cv2.cvtColor(norm(I), cv2.COLOR_GRAY2BGR)}
    for k in ("ridge", "frangi", "tophat", "gabor", "lcr"):
        if k in cache:
            imgs[k] = cv2.applyColorMap(norm(cache[k]), cv2.COLORMAP_INFERNO)
    if "_gmm_view" in cache:
        g = (ndi.uniform_filter1d(cache["_gmm_view"], max(1, ALONG // STEP), axis=0) * 255).astype(np.uint8)
        imgs["gmm"] = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)
    if "_kmeans_labels" in cache:
        lab, canal = cache["_kmeans_labels"], cache["_kmeans_canal"]
        pal = np.array([[90, 90, 90], [160, 160, 160], [220, 220, 220]], np.uint8)
        pal[canal] = (40, 40, 230)
        k = np.zeros(lab.shape + (3,), np.uint8)
        k[lab >= 0] = pal[lab[lab >= 0]]
        imgs["kmeans"] = k
    if "minpath" in ARGS.methods and "ridge" in cache:
        imgs["minpath"] = cv2.applyColorMap(255 - norm(cache["ridge"]), cv2.COLORMAP_BONE)
    ov = cv2.cvtColor(norm(I0), cv2.COLOR_GRAY2BGR)
    ov[~T] = (ov[~T] * 0.35).astype(np.uint8)
    for tracks, col, wdt in (([t for t, _ in rejected], (0, 230, 255), 1), ([t for t, _ in accepted], (0, 140, 255), 2),
                             (visible, (0, 220, 0), 2)):
        for t in tracks:
            pts = np.array([[q[1], q[0]] for q in t], np.int32)
            cv2.polylines(ov, [pts], False, col, wdt)
    imgs["overlay"] = ov
    out = []
    for name, im in imgs.items():
        cv2.imwrite(f"{out_dir}/{name}.png", sizer(im))
        cap = CAPTIONS[name] + (f" ({cache['_gmm_note']})" if name == "gmm" and "_gmm_note" in cache else "")
        out.append({"name": name, "file": f"maps/{name}.png", "caption": cap})
    return out


MAP_METHODS = ("profile", "ridge", "frangi", "tophat", "gabor", "lcr", "gmm", "kmeans")  # minpath has no map


def prob_maps(I, I0, interior, prom, wpx, cache, A):
    """-> {method: per-pixel canal probability 0..1 on the strip} + "probability" = their mean.
    Filter-type maps: p = sigmoid(4 * (M / thr - 1)), thr = the method's own detection threshold, so p = 0.5 exactly
    where the method would start detecting. gmm / kmeans: their posterior / membership (0 when gated off).
    Zero outside the root interior (walls excluded, as in the detection)."""
    sig = lambda x: 1.0 / (1.0 + np.exp(-4.0 * (x - 1.0)))  # noqa: E731
    out = {}
    for meth in (m for m in ARGS.methods if m in MAP_METHODS):
        if meth == "profile":  # the profile method's valley depth as a map: darker than its across-root neighbourhood
            M = ndi.grey_closing(I, size=(1, max(7, int(3 * wpx)) | 1)) - I
            p = sig(M / prom)
        elif meth in PROB_METHODS:
            p = get_map(meth, I0, wpx, cache)
        else:
            M = get_map(meth, I0, wpx, cache)
            p = sig(M / robust_thr(interior_vals(M, interior)))
        out[meth] = np.where(A, np.clip(p, 0, 1), 0).astype(np.float32)
    out["probability"] = (np.mean(list(out.values()), 0) if out else np.zeros(A.shape)).astype(np.float32)
    return out


def write_layers(pmaps, tooth, c, d, n, s, u, views=None):
    """each strip map -> RGBA PNG in ORIGINAL image space, cropped to the straightened band's bounding box.
    Pixel p maps back to level (p-c).d and offset (p-c).n, bilinear-sampled from the strip.
    -> [{"name", "file", "caption", "bbox": [x0, y0, x1, y1]}], "probability" first."""
    import shutil
    out_dir = f"{CASE}/layers"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    h, w = tooth.shape
    corners = xy(c, d, n, [[s[0], u[0]], [s[0], u[-1]], [s[-1], u[0]], [s[-1], u[-1]]])
    x0, y0 = np.floor(corners.min(0)).astype(int).clip(0, [w, h])
    x1, y1 = (np.ceil(corners.max(0)).astype(int) + 1).clip(0, [w, h])
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    S, U = (xx - c[0]) * d[0] + (yy - c[1]) * d[1], (xx - c[0]) * n[0] + (yy - c[1]) * n[1]
    coords = [(S - s[0]) / STEP, U - u[0]]
    inside = tooth[y0:y1, x0:x1]
    out = []
    for name in ["probability"] + [k for k in pmaps if k != "probability"]:
        # gmm / kmeans layers show the ungated class probability (P itself keeps the gated value)
        v = ndi.map_coordinates((views or {}).get(name, pmaps[name]), coords, order=1, mode="constant", cval=0.0)
        v = np.where(inside, np.clip(v, 0, 1), 0)
        bgr = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        alpha = np.where(v < 0.05, 0, v * 200).astype(np.uint8)
        cv2.imwrite(f"{out_dir}/{name}.png", np.dstack([bgr, alpha]))
        cap = (f"canal probability: mean of {len(pmaps) - 1} methods ({', '.join(k for k in pmaps if k != 'probability')})"
               if name == "probability" else f"{name}: per-pixel canal probability (0.5 = this method's detection threshold)")
        out.append({"name": name, "file": f"layers/{name}.png", "caption": cap,
                    "bbox": [int(x0), int(y0), int(x1), int(y1)]})
    # Map the uncensored ridge display back to film coordinates, including beyond the current mask.
    if "minpath" in ARGS.methods:
        strip = cv2.imread(f"{CASE}/maps/minpath.png")
        if strip is not None:
            mx = coords[1].astype(np.float32)
            my = (coords[0]*STEP + (STEP-1)/2).astype(np.float32)
            mapped = cv2.remap(strip, mx, my, cv2.INTER_LINEAR)
            valid = (mx >= 0) & (mx <= strip.shape[1]-1) & (my >= 0) & (my <= strip.shape[0]-1)
            cv2.imwrite(f"{out_dir}/apex.png", np.dstack([mapped, valid.astype(np.uint8)*255]))
            out.append({"name":"apex", "file":"layers/apex.png", "caption":"Minimum-path ridge filter in X-ray coordinates",
                        "bbox":[int(x0),int(y0),int(x1),int(y1)]})
    return out


FAMILY = {"ridge": "filters", "frangi": "filters", "tophat": "filters", "gabor": "filters", "lcr": "filters",
          "gmm": "clustering", "kmeans": "clustering", "profile": "profile", "minpath": "profile"}


def confidence_pct(t, kind, vis_frac, meths, prob):
    """-> (0-100, basis). A CONFIDENCE score from what was measured, not a validated accuracy.
    visible: 70% segmentation support (share of the trace on the Pulp/RCF mask) + 30% continuity, scaled to max 95 -
             agreeing with the segmentation model is not proof (the model itself is imperfect).
    hidden:  40% technique-family agreement (of 3 families) + 40% canal probability + 20% continuity,
             capped at 85 - a canal the segmentation never saw is never near-certain on one 2-D view."""
    levels = {q[0] for q in t}
    cont = len(levels) / max(1, t[-1][0] - t[0][0] + 1)
    if kind == "visible":
        return int(round(95 * (0.7 * vis_frac + 0.3 * cont))), f"segmentation {vis_frac:.0%}, continuity {cont:.0%}"
    fams = {FAMILY[m] for m in meths if m in FAMILY}  # tags like root-completion are not a technique family
    pct = min(85, int(round(100 * (0.4 * len(fams) / 3 + 0.4 * prob + 0.2 * cont))))
    return pct, f"{len(fams)}/3 families ({', '.join(sorted(fams))}), probability {prob:.2f}, continuity {cont:.0%}"


def dilaceration(P, mmpp, min_bend=30.0):
    """sharp bend along a canal: max turn between consecutive ~1 mm chords. -> None or {deg, at_mm}"""
    step = max(2, int(round((1.0 / mmpp) if mmpp else 50) / STEP))
    Q = P[::step]
    if len(Q) < 3:
        return None
    a, b = np.diff(Q[:-1], axis=0), np.diff(Q[1:], axis=0)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    k = int(np.argmax(ang))
    if ang[k] < min_bend:
        return None
    at = float(np.linalg.norm(np.diff(Q[:k + 2], axis=0), axis=1).sum())
    return {"deg": round(float(ang[k]), 1), "at_mm": round(at * mmpp, 2) if mmpp else None}


def classify_roots(root_seqs, canals, rr, T, wide, k_start, n, fdi, proj):
    """per root: Vertucci type, form (single / where the roots split), name by position, curvature class, apex shape"""
    nlev = T.shape[0]
    # where the outline splits into >= 2 roots (sustained 5 levels) -> coronal / middle / apical third of the root part
    split = next((i for i in range(k_start, nlev - 5) if all(len(wide(j)) >= 2 for j in range(i, i + 5))), None)
    if len(rr) < 2 or split is None:
        form = "single root"
    else:
        f = (split - k_start) / max(1, nlev - k_start)
        form = ("separate roots (split in the coronal third)" if f < 1 / 3 else
                "bifurcated in the middle third" if f < 2 / 3 else "bifurcated in the apical third")
    names = root_names(len(rr), n, fdi, proj)
    out = []
    for j, q in enumerate(root_seqs):
        mine = [ca for ca in canals if ca["root"] == j + 1]
        sch = max((ca["schneider_deg"] for ca in mine), default=0.0)
        out.append({
            "root": j + 1, "name": names[j], "configuration": "-".join(map(str, q)), "vertucci_type": VERTUCCI.get(q),
            "form": form + (", 2+ canals in one root" if len(rr) == 1 and max(q) >= 2 else ""),
            "curvature": "straight" if sch <= 5 else "moderate" if sch <= 20 else "severe", "max_schneider_deg": sch,
            "dilaceration": next((ca["dilaceration"] for ca in mine if ca.get("dilaceration")), None),
            **apex_shape(T, wide, rr[j], k_start),
            "canals": [ca["id"] for ca in mine]})
    return out


def apex_shape(T, wide, run, k_start):
    """taper of one root: its width at 90% vs 50% of the root length, following that root's piece of the outline"""
    nlev = T.shape[0]
    centre, widths = (run[0] + run[1]) / 2, {}
    for i in range(k_start, nlev):
        pieces = wide(i) or [r for r in runs(T[i]) if r[1] > r[0]]
        if not pieces:
            continue
        a, b = min(pieces, key=lambda r: abs((r[0] + r[1]) / 2 - centre))
        if abs((a + b) / 2 - centre) > (run[1] - run[0]):  # lost this root (it ended or merged elsewhere)
            continue
        centre, widths[i] = (a + b) / 2, b - a
    if len(widths) < 10:
        return {"shape": "unknown", "taper_ratio": None}
    lv = sorted(widths)
    w50 = widths[lv[int(0.5 * (len(lv) - 1))]]
    w90 = widths[lv[int(0.9 * (len(lv) - 1))]]
    r = w90 / max(w50, 1)
    shape = "conical" if r < 0.45 else "tapered" if r < 0.75 else "blunt (wide apex)"
    return {"shape": shape, "taper_ratio": round(float(r), 2)}


def root_names(k, n, fdi, proj):
    """names by position across the tooth. Mesial/distal assume standard labial mounting (patient's right on the
    viewer's left): for quadrants 1/4 mesial is towards image +x, for 2/3 towards -x. Buccal/lingual roots of
    premolars overlap on a straight view and are left unnamed."""
    if k == 1:
        return ["single root"]
    if not fdi:
        return [f"root {i + 1}" for i in range(k)]
    q, t = fdi // 10, fdi % 10
    mesial_is_plus_x = q in (1, 4)
    order = list(range(k))  # root runs are ordered along +u; +u points along n
    if (n[0] > 0) == mesial_is_plus_x:  # runs ascend in u; reverse when ascending u runs towards mesial
        order = order[::-1]  # order[0] = the most mesial root
    names = [""] * k
    if t in (6, 7) and q in (3, 4):  # lower molar
        labels = ["mesial", "distal"] + [f"extra root {i}" for i in range(1, k - 1)]
    elif t in (6, 7):  # upper molar: palatal sits between / behind the buccal roots on the film
        labels = ["mesiobuccal", "distobuccal"] if k == 2 else ["mesiobuccal", "palatal", "distobuccal"] + \
            [f"extra root {i}" for i in range(1, k - 2)]
    else:  # premolars: the two roots are buccal + lingual/palatal, overlapping in a straight view
        note = " (SLOB: the one that moved with the tube shift is lingual)" if proj != "straight" else \
            " - buccal/lingual not distinguishable on a straight view"
        return [f"root {i + 1}{note}" for i in range(k)]
    for rank, idx in enumerate(order):
        names[idx] = labels[rank] if rank < len(labels) else f"root {idx + 1}"
    return names


def canal_count_probability(fdi, n_visible, cand_probs):
    """P(tooth has n canals) ~ prevalence(n) x evidence(n). Evidence: visible canals are near-certain; each hidden
    candidate is real with its own probability (Poisson-binomial over candidates); every extra canal beyond those
    detected costs a MISS factor (it would have to be invisible on this view). Fewer than visible is ~impossible.
    -> {"distribution": {n: pct}, "most_likely", "prior": {n: pct}, "basis"} or None without an FDI prior."""
    if not fdi:
        return None
    prior = COUNT_PRIORS.get((fdi // 10 in (1, 2), fdi % 10))
    if not prior:
        return None
    pb = np.array([1.0])  # Poisson-binomial: P(exactly j candidates are real)
    for p in cand_probs:
        pb = np.convolve(pb, [1 - p, p])
    support = sorted(set(prior) | set(range(n_visible, n_visible + len(cand_probs) + 1)))
    post = {}
    for n in support:
        k = n - n_visible  # canals beyond the visible ones
        if k < 0:
            like = 0.02 ** (-k)
        else:
            like = sum(pb[j] * MISS ** (k - j) for j in range(min(k, len(pb) - 1) + 1))
        post[n] = prior.get(n, 0.005) * like
    z = sum(post.values()) or 1.0
    dist = {n: round(100 * v / z, 1) for n, v in post.items() if 100 * v / z >= 0.5}
    return {"distribution": dist, "most_likely": max(dist, key=dist.get),
            "prior": {n: round(100 * v, 1) for n, v in prior.items()},
            "basis": f"{n_visible} visible canal(s), {len(cand_probs)} hidden candidate(s); prevalence for this tooth type"}


def canal_ratios(t, K, T, root_len, length_px):
    """width / length ratios of one canal: canal width (mask run at each level) vs root width (tooth run there),
    overall and in the apical third; canal length vs root length (orifice -> apex). Hidden canals have no mask
    width -> width ratios None."""
    cw, rw = [], []
    for i, v, *_ in t:
        c = next(((a, b) for a, b in runs(K[i]) if a - 1 <= v <= b), None)
        r = next(((a, b) for a, b in runs(T[i]) if a <= v < b), None)
        if c and r:
            cw.append(c[1] - c[0]); rw.append(r[1] - r[0])
    out = {"length_ratio": round(length_px / max(root_len, 1), 2) if root_len else None,
           "width_ratio": None, "width_ratio_apical": None, "narrow": None}
    if len(cw) >= 5:
        ratio = np.array(cw) / np.maximum(np.array(rw), 1)
        apical = ratio[int(2 * len(ratio) / 3):]
        out.update(width_ratio=round(float(ratio.mean()), 3), width_ratio_apical=round(float(apical.mean()), 3),
                   narrow=bool(ratio.mean() < 0.08))  # canal under ~8% of root width: possible calcification
    return out


def root_paths(run, ref, T, K, pmaps, k_start, wpx, n_canals=2):
    """Anchored canal paths through ONE root (strip coords). The root's column range is followed level by level
    from the reference level down to its apex and up to the pulp chamber floor (k_start); above the split the
    outline is the whole tooth, so the range stays within 1.5 root half-widths of this root's centre line.
    -> [(track, methods, families, mean probability)] for up to n_canals paths, best first."""
    from skimage.graph import route_through_array
    a, b = run
    half = (b - a) / 2
    allowed = np.zeros(T.shape, bool)
    for direction in (range(ref, T.shape[0]), range(ref - 1, k_start - 1, -1)):
        centre = (a + b) / 2
        for i in direction:
            pieces = [r for r in runs(T[i]) if r[1] - r[0] >= 5]
            if not pieces:
                continue
            lo, hi = min(pieces, key=lambda r: abs((r[0] + r[1]) / 2 - centre))
            if abs((lo + hi) / 2 - centre) > 2 * half and hi - lo < 3 * half:
                continue  # lost this root (it ended); a whole-tooth piece above the split is kept and clamped below
            lo, hi = max(lo, int(centre - 1.5 * half)), min(hi, int(centre + 1.5 * half))
            m = int(MARGIN * (hi - lo))
            if hi - m - (lo + m) < 3:
                continue
            allowed[i, lo + m:hi - m] = True
            centre = (lo + hi) / 2
    rows = np.flatnonzero(allowed.any(1))
    if len(rows) < 10:
        return []
    Pj = np.where(K, 1.0, pmaps["probability"])
    # start where the pulp starts above THIS root: the strip is tilted, so the tooth-wide orifice level can sit
    # high in the crown on one side
    pulp = np.flatnonzero((K & allowed.any(0)).any(1))
    r0 = max(rows[0], pulp[0]) if len(pulp) else rows[0]
    r1 = rows[-1] - max(1, int(0.03 * len(rows)))  # just short of the apex
    block = np.zeros_like(allowed)
    corr = max(4, int(wpx))
    out = []
    for _ in range(n_canals):
        ok = allowed & ~block
        if not ok[r0].any() or not ok[r1].any():
            break
        cs, ce = int(np.where(ok[r0], Pj[r0], -1).argmax()), int(np.where(ok[r1], Pj[r1], -1).argmax())
        path = np.array(route_through_array(np.where(ok, 1.0 / (0.05 + Pj), 1e3), (r0, cs), (r1, ce),
                                            fully_connected=True, geometric=True)[0])
        if (~ok[path[:, 0], path[:, 1]]).mean() > 0.1:
            break  # no route left inside the root
        per_row = {}
        for r, cc in path:
            per_row.setdefault(int(r), []).append(cc)
        t = [(r, float(np.mean(cc)), bool(K[r, int(round(np.mean(cc)))]), float(Pj[r, int(round(np.mean(cc)))]),
              "root-path") for r, cc in sorted(per_row.items())]
        lv, uu = np.array([q[0] for q in t]), np.array([int(round(q[1])) for q in t])
        sup = [mth for mth in pmaps if mth != "probability" and np.median(pmaps[mth][lv, uu]) >= 0.5]
        out.append((t, sup + ["root-completion"], {FAMILY.get(mth, mth) for mth in sup}, float(np.mean(Pj[lv, uu]))))
        for r, cc in zip(lv, uu):
            if 0.1 < (r - r0) / max(1, r1 - r0) < 0.7:  # two canals may share an orifice and join before the apex
                block[r, max(0, cc - corr):cc + corr + 1] = True
    return out


def write_views(gray, ov, tooth, layers, max_side=900):
    """Small JPEG previews for the agent's eyes (read_file refuses binaries over 512 kB): the tooth cropped from
    the trace overlay, and the combined canal probability blended onto the X-ray. -> <case>/view/*.jpg"""
    os.makedirs(f"{CASE}/view", exist_ok=True)
    ys, xs = np.nonzero(tooth)
    if not len(ys):
        return
    pad = 30
    y0, y1 = max(0, ys.min() - pad), min(tooth.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(tooth.shape[1], xs.max() + pad)
    s = max_side / max(y1 - y0, x1 - x0)
    fit = lambda im: cv2.resize(im[y0:y1, x0:x1], None, fx=min(1.0, s), fy=min(1.0, s), interpolation=cv2.INTER_AREA)  # noqa: E731
    cv2.imwrite(f"{CASE}/view/overlay.jpg", fit(ov), [cv2.IMWRITE_JPEG_QUALITY, 85])
    prob = next((ly for ly in layers if ly["name"] == "probability"), None)
    rgba = cv2.imread(f"{CASE}/{prob['file']}", cv2.IMREAD_UNCHANGED) if prob else None
    if rgba is not None:
        bx0, by0, bx1, by1 = prob["bbox"]
        base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
        a = rgba[..., 3:4].astype(np.float32) / 255
        base[by0:by1, bx0:bx1] = base[by0:by1, bx0:bx1] * (1 - a) + rgba[..., :3].astype(np.float32) * a
        cv2.imwrite(f"{CASE}/view/probability.jpg", fit(base.astype(np.uint8)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def schneider(P):
    """Angle (deg) between the coronal-third canal axis and the line from where the canal leaves
    that axis to the apical end (Schneider 1971)."""
    k = max(3, len(P) // 3)
    a = P[k - 1] - P[0]
    if np.linalg.norm(a) < 1:
        return 0.0
    a /= np.linalg.norm(a)
    off = np.abs((P - P[0]) @ np.array([-a[1], a[0]]))
    dev = np.flatnonzero(off > 3)
    if not len(dev):
        return 0.0
    b = P[-1] - P[dev[0]]
    if np.linalg.norm(b) < 1:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(b), -1, 1))))


def paired_check(gray, P, tooth, wpx):
    """Two canals pressed together (or one behind the other, slightly offset) project as ONE dark band about twice a
    canal's width, often with a faint lighter strip inside - and hugs_visible throws the second canal away as an edge.
    Measures the dark band's width (at half depth) on cross-sections along the traced canal P (x, y), below the chamber
    flare and above the apex. -> None, or {"edges": [[[x, y]...], [...]], "width_px", "share"} when the band stays wide for
    a long stretch AND shows two dark lines inside (width alone fired on 40% of real canals). A suspicion only: one oval or C-shaped canal looks the same.
    ponytail: thresholds set on one dentist-flagged molar + synthetic roots; re-fit when there are labelled cases."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return None
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if arc[-1] < 8 * wpx:
        return None
    a = np.arange(0, arc[-1], 2.0)
    Q = np.c_[np.interp(a, arc, P[:, 0]), np.interp(a, arc, P[:, 1])]
    Q = ndi.uniform_filter1d(Q, max(3, int(wpx)), axis=0, mode="nearest")
    t = np.gradient(Q, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    nrm = np.c_[-t[:, 1], t[:, 0]]
    R = int(3 * wpx)
    off = np.arange(-R, R + 1)
    X, Y = Q[:, :1] + off * nrm[:, :1], Q[:, 1:] + off * nrm[:, 1:]
    S = ndi.map_coordinates(ndi.gaussian_filter(gray.astype(np.float32), 1.5), [Y, X], order=1, mode="nearest")
    S = ndi.uniform_filter1d(S, max(3, int(wpx)), axis=0, mode="nearest")
    inside = ndi.map_coordinates(tooth.astype(np.float32), [Y, X], order=0, mode="constant") > 0.5
    N = len(a)
    lo, hi = int(0.25 * N), int(0.8 * N)
    edge = np.zeros((N, 2), int)
    wide, two = np.zeros(N, bool), np.zeros(N, bool)
    for i in range(lo, hi):
        row = S[i]
        k = int(np.argmin(np.where(np.abs(off) <= wpx, row, np.inf)))
        flank = np.percentile(row, 90)
        below = row < (flank + row[k]) / 2
        l = r = k
        while l > 0 and below[l - 1]:
            l -= 1
        while r < len(row) - 1 and below[r + 1]:
            r += 1
        edge[i] = l, r
        # a band running out of the tooth has merged with the ligament space or bone: not a wide canal
        wide[i] = flank - row[k] >= 8 and 1.4 * wpx <= r - l <= 3.5 * wpx and inside[i, l:r + 1].all()
        pk, _ = find_peaks(-row[l:r + 1], prominence=1.0, distance=max(3, int(0.4 * wpx)))
        two[i] = wide[i] and len(pk) >= 2
    ok = ndi.binary_closing(wide, np.ones(7)) & (edge[:, 1] > 0)
    best = max(runs(ok), key=lambda x: x[1] - x[0], default=None)
    if best is None or best[1] - best[0] < 0.25 * N:
        return None
    i = np.arange(*best)
    i = i[wide[i]]
    if two[i].mean() < 0.2:
        return None
    e = ndi.median_filter(edge[i], size=(9, 1), mode="nearest")
    step = max(1, len(i) // 25)
    return {"edges": [(Q[i] + off[e[:, j], None] * nrm[i])[::step].round(1).tolist() for j in (0, 1)],
            "width_px": int(np.median(edge[i, 1] - edge[i, 0])), "share": round(float((best[1] - best[0]) / N), 2)}


def main():
    gray = cv2.imread(f"{CASE}/image.png", cv2.IMREAD_GRAYSCALE)
    mask = np.load(f"{CASE}/mask.npy")
    roi = json.load(open(f"{CASE}/roi.json"))
    mmpp, proj = roi.get("mm_per_px"), roi.get("projection", "straight")
    fdi = roi.get("fdi")
    if roi.get("crown_xy") and roi.get("apex_xy"):  # dentist marked crown tip + apex: trust them
        A, B = np.array(roi["crown_xy"], float), np.array(roi["apex_xy"], float)
        c, d = (A + B) / 2, (B - A) / np.linalg.norm(B - A)
        n, s1 = np.array([-d[1], d[0]]), np.linalg.norm(B - A) / 2
        s0, W = -s1, 0.18 * 2 * s1  # premolar width ~ 1/3 of its length; the band keeps neighbours out
        yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
        Q = np.stack([xx - c[0], yy - c[1]], -1)
        tooth = np.isin(mask, TOOTH_SET) & (np.abs(Q @ n) < W) & (np.abs(Q @ d) <= s1)
        _, lab, st, _ = cv2.connectedComponentsWithStats(tooth.astype(np.uint8))
        tooth = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))  # drop neighbour slivers inside the band
    elif roi.get("tooth_mask"):  # dentist clicked a tooth: its pixels, as split by tooth_instances (+ shift-clicks)
        tooth = np.load(f"{CASE}/{roi['tooth_mask']}") > 0
        c, d, n, s0, s1, W = frame(tooth, mask)
    elif roi.get("box"):  # dentist drew a box around the tooth: tooth = segmented tooth inside it
        tooth = tooth_in_box(mask, roi["box"])
        c, d, n, s0, s1, W = frame(tooth, mask)
    else:
        tooth = tooth_component(mask, *map(int, roi["tooth_xy"]))
        c, d, n, s0, s1, W = frame(tooth, mask)

    s = np.arange(s0, s1, STEP)
    u = np.arange(-W, W + 1)
    T = sample(tooth.astype(np.float32), c, d, n, s, u, 0) > 0.5
    K = (sample(np.isin(mask, CANAL_SET).astype(np.float32), c, d, n, s, u, 0) > 0.5) & T
    src = enhance(gray, ARGS.enhance)
    I0 = sample(ndi.gaussian_filter(src, 1.5), c, d, n, s, u, 1)
    # canals run along the root, bone texture doesn't: average profiles over ALONG px of root length
    I = ndi.uniform_filter1d(I0, max(1, ALONG // STEP), axis=0)
    prom = max(3.0, PROM * np.ptp(gray[tooth]))
    has_k = np.flatnonzero(K.any(1))
    if not roi.get("apex_xy") and len(has_k):
        # the model often calls bone below the apex "tooth", so the outline runs on past the root tip. The tip
        # is where the root is narrowest after the canal ends: cut there when it really narrows.
        width = ndi.uniform_filter1d(T.sum(1).astype(float), 5)
        stop = max(has_k[-1] + 1, int(0.95 * len(s)))  # the box edge clips the outline: never cut right there
        j = has_k[-1] + int(np.argmin(width[has_k[-1]:stop]))
        if width[j] < 0.4 * width.max() and width[j:].max() > 1.15 * width[j]:  # narrows, then widens again
            s, T, K, I, I0, s1 = s[:j + 1], T[:j + 1], K[:j + 1], I[:j + 1], I0[:j + 1], float(s[j])
            tooth &= ((np.indices(tooth.shape)[::-1].transpose(1, 2, 0) - c) @ d) <= s1  # outline, lesion check
    k_start = has_k[0] if len(has_k) else int(0.3 * len(s))  # canal orifice / pulp chamber

    # --- visible canals: Pulp/RCF mask runs; interior of each root run kept for the hidden search ---
    vis_dets, interior = [], {}  # dets: (level, u, visible, score, method); score = strength / method threshold
    for i in range(k_start, len(s)):
        vis = [(a + b - 1) / 2 for a, b in runs(K[i])]
        vis_dets += [(i, v, True, 0.0, "mask") for v in vis]
        spans = []
        for a, b in (r for r in runs(T[i]) if r[1] - r[0] >= 5):
            m = int(MARGIN * (b - a))
            if b - m - (a + m) >= 4:
                spans.append((a + m, b - m, b - a))
        interior[i] = (spans, vis)
    min_len = max(10, 0.15 * len(s))
    visible = [t for t in rejoin(link(vis_dets), len(s)) if t[-1][0] - t[0][0] >= min_len]

    # --- hidden canals: each method proposes tracks on its own; consensus across methods decides ---
    wpx = CANAL_MM / (mmpp or 0.02)  # expected canal width in px
    candidates, cache = [], {}
    A = np.zeros(I0.shape, bool)  # root interior (walls excluded) - where the clustering methods learn
    for i, (spans, _) in interior.items():
        for lo, hi, _ in spans:
            A[i, lo:hi] = True
    cache["_A"] = A
    Ah = A.copy()  # hidden-search area for the clustering methods: minus the visible canal's corridor
    cor = max(4, int(0.6 * wpx))
    for i, (_, vis) in interior.items():
        for v in vis:
            Ah[i, max(0, int(v) - cor):int(v) + cor + 1] = False
    cache["_Ah"] = Ah if Ah.sum() > 200 else A
    for meth in ARGS.methods:
        if meth == "minpath":
            continue  # needs the ridge map; run after the map methods
        dets = hidden_dets(meth, I, I0, interior, prom, wpx, cache)
        candidates += [t for t in link(dets) if t[-1][0] - t[0][0] >= HIDDEN_LEN * len(s)
                       and np.mean([q[3] for q in t]) >= 1.5]
    if "minpath" in ARGS.methods:
        candidates += minpath(I0, interior, k_start, wpx, len(s), cache)
    accepted, rejected = consensus(candidates, ARGS.min_agree)
    methods_of = {id(t): m for t, m in accepted}
    # a "hidden" track hugging a visible canal is that canal's own edge (the dark band is wider than its mask):
    # median gap under 1.5 canal widths over their common levels -> same canal, rejected
    def hugs_visible(t):
        ut = {q[0]: q[1] for q in t}
        for v in visible:
            uv = {q[0]: q[1] for q in v}
            common = set(ut) & set(uv)
            if len(common) >= 0.3 * len(ut) and np.median([abs(ut[k] - uv[k]) for k in common]) < 1.5 * wpx:
                return True
        return False
    rejected += [(t, m + ["edge of visible canal"]) for t, m in accepted if hugs_visible(t)]
    accepted = [(t, m) for t, m in accepted if not hugs_visible(t)]
    methods_of = {id(t): m for t, m in accepted}
    tracks = visible + [t for t, _ in accepted]
    fast_breaks = fast_break(visible, I, len(s), wpx)
    pmaps = prob_maps(I, I0, interior, prom, wpx, cache, A)

    def prob_fields(lv, uu):
        """~40 [x, y, p] points along a track (strip levels lv, strip columns uu) + its mean probability"""
        pv = ndi.map_coordinates(pmaps["probability"], [lv, uu], order=1, mode="nearest")
        pts = xy(c, d, n, np.c_[s[0] + lv * STEP, u[0] + uu])
        k = np.linspace(0, len(lv) - 1, min(40, len(lv))).round().astype(int)
        return {"prob_trace": [[round(float(pts[i, 0]), 1), round(float(pts[i, 1]), 1), round(float(pv[i]), 3)] for i in k],
                "probability": round(float(pv.mean()), 2)}

    def configuration(trs):
        """per-level canal count -> e.g. (1, 2, 1), ignoring blips shorter than ~8% of the tooth"""
        alive = np.zeros(len(s), int)
        for t in trs:
            alive[t[0][0]:t[-1][0] + 1] += 1
        seq, minrun, run_v, run_n = [], max(5, int(0.08 * len(s))), None, 0
        for v in [int(a) for a in alive if a > 0] + [None]:
            if v == run_v:
                run_n += 1
                continue
            if run_v is not None and run_n >= minrun and (not seq or seq[-1] != min(run_v, 3)):
                seq.append(min(run_v, 3))
            run_v, run_n = v, 1
        return tuple(seq) or (0,)

    # roots = separate pieces of the tooth outline across the mid-to-apical root (45-85% of the length);
    # each canal belongs to the root piece it runs through there. Vertucci is then typed per root.
    maxw = T.sum(1).max()
    wide = lambda i: [r for r in runs(T[i]) if r[1] - r[0] >= 0.12 * maxw]  # noqa: E731
    band = range(int(0.45 * len(s)), max(int(0.45 * len(s)) + 1, int(0.85 * len(s))))
    root_count = max(1, int(np.median([len(wide(i)) for i in band])))
    ref = min((i for i in band if len(wide(i)) == root_count), key=lambda i: abs(i - 0.7 * len(s)), default=None)
    rr = wide(ref) if ref is not None else [(0, len(u))]
    def assign(trs):
        own = {}
        for k, t in enumerate(trs):
            v = min(t, key=lambda q: abs(q[0] - (ref or 0)))[1]
            own[k] = min(range(len(rr)), key=lambda j: 0 if rr[j][0] <= v < rr[j][1] else
                         min(abs(v - rr[j][0]), abs(v - rr[j][1])))
        return own
    owner = assign(tracks)

    # Every root holds at least one canal. A root left empty is traced the way a clinician reads it: from the pulp
    # chamber floor down to that root's apex along the most canal-like path (combined probability of all methods;
    # pulp-mask pixels count as certain; walls excluded), then a SECOND path kept out of the first one's corridor
    # (two-canal roots, e.g. the mesial root of a lower molar). The anatomy guarantees a canal here, so the bar is
    # lower than for a hidden canal next to a visible one - and the confidence score shows the weaker evidence:
    # Every new path must meet the same independent-family threshold as ordinary candidates.
    completed = []
    for j in range(len(rr) if len(rr) > 1 else 0):
        if any(owner[k] == j for k in owner):
            continue
        main_p = None
        for idx, (t, m, fams, pm) in enumerate(root_paths(rr[j], ref, T, K, pmaps, k_start, wpx)):
            ok = supported(m, ARGS.min_agree) and pm >= 0.3 and not hugs_visible(t)
            if idx == 0:
                main_p = pm if ok else None
            else:
                ok = ok and main_p is not None and pm >= 0.5 * main_p
            (completed if ok else rejected).append((t, m))
    # A root showing ONE canal can still hold two (the mask often sees only a stub of one): trace both anchored
    # paths. The first replaces the existing track if it is the same canal but longer; the second needs independent support.
    for j in range(len(rr) if len(rr) > 1 else 0):
        own = [t for k, t in enumerate(tracks) if owner[k] == j and not any(t is c for c, _ in completed)]
        if len(own) != 1:
            continue
        paths = root_paths(rr[j], ref, T, K, pmaps, k_start, wpx)
        # each anchored path is either the SAME canal as the one found (it lies on it) or ANOTHER canal beside it
        same, other = [], []
        for t, m, _, pm in paths:
            ut = {q[0]: q[1] for q in t}
            common = [abs(ut[q[0]] - q[1]) for q in own[0] if q[0] in ut]
            gap = np.median(common) if common else np.inf
            (same if gap < 1.5 * wpx else other).append((gap, t, m, pm))
        # same canal followed further towards the apex: require independent support for replacing it
        if same:
            _, t, m, pm = min(same, key=lambda x: x[0])
            if supported(m, ARGS.min_agree) and pm >= 0.3 and t[-1][0] - own[0][-1][0] >= 0.1 * len(own[0]):
                tracks = [x for x in tracks if x is not own[0]]
                accepted = [x for x in accepted if x[0] is not own[0]]
                completed.append((t, m))
                owner = assign(tracks)
        # a second canal in this root: at most one, needs independent support
        added = False
        for _, t, m, pm in other:
            if not added and supported(m, ARGS.min_agree) and pm >= 0.3 and not hugs_visible(t):
                completed.append((t, m))
                added = True
            else:
                rejected.append((t, m))
    if completed:
        methods_of.update({id(t): m for t, m in completed})
        accepted += completed
        tracks = tracks + [t for t, _ in completed]
        owner = assign(tracks)
    root_seqs = [configuration([t for k, t in enumerate(tracks) if owner[k] == j]) for j in range(len(rr))]
    seq = root_seqs[0] if root_count == 1 else tuple(sum(max(q) for q in root_seqs) for _ in (0,))

    canals, ov = [], cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cs, _ = cv2.findContours(tooth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cs, -1, (255, 160, 0), 2)
    root_of = {id(t): owner[k] for k, t in enumerate(tracks)}
    for j, t in enumerate(sorted(tracks, key=lambda t: np.mean([q[1] for q in t]))):
        vis_frac = np.mean([q[2] for q in t])
        uu = ndi.median_filter(np.array([q[1] for q in t]), 5, mode="nearest")
        P = xy(c, d, n, np.c_[s[[q[0] for q in t]], u[0] + uu])
        L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        crown_to_orifice = float(s[t[0][0]] - s0)
        kind = "visible" if vis_frac >= 0.5 else "hidden"
        meths = methods_of.get(id(t), ["mask"])
        pf = prob_fields(np.array([q[0] for q in t], float), uu.astype(float))
        pct, why = confidence_pct(t, kind, vis_frac, meths, pf["probability"])
        mm = (lambda px: round(px * mmpp, 2)) if mmpp else (lambda px: None)
        canals.append({
            "id": f"C{j + 1}", "root": root_of[id(t)] + 1, "kind": kind, "confidence": round(pct / 100, 2),
            "confidence_pct": pct, "confidence_basis": why, "methods": meths,
            "length_px": round(L, 1), "length_mm": mm(L),
            "working_length_est_mm": round(mm(crown_to_orifice + L) - 0.5, 2) if mmpp else None,
            "schneider_deg": round(schneider(P), 1), "dilaceration": dilaceration(P, mmpp),
            **canal_ratios(t, K, T, float(s[-1] - s[k_start]), L),
            "centreline": P[np.linspace(0, len(P) - 1, min(31, len(P)), dtype=int)].round(1).tolist(), **pf,
            "paired": paired_check(gray, P, tooth, wpx) if kind == "visible" else None})
        col = (0, 220, 0) if kind == "visible" else (0, 140, 255)
        cv2.polylines(ov, [P.astype(np.int32)], False, col, 2)
        cv2.putText(ov, canals[-1]["id"], tuple(P[-1].astype(int) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    track_xy = lambda t: xy(c, d, n, np.c_[s[[q[0] for q in t]], u[0] + np.array([q[1] for q in t])])  # noqa: E731
    rejected_out = []
    for t, m in rejected:  # single-method candidates: thin yellow, so the dentist/agent can judge them
        P = track_xy(t)
        cv2.polylines(ov, [P.astype(np.int32)], False, (0, 230, 255), 1)
        rejected_out.append({"methods": m, "length_mm": round(float(s[t[-1][0]] - s[t[0][0]]) * mmpp, 2) if mmpp else None,
                             "from_orifice_mm": round(float(s[t[0][0]] - s[k_start]) * mmpp, 2) if mmpp else None,
                             "mean_strength": round(float(np.mean([q[3] for q in t])), 2),
                             "centreline": P[:: max(1, len(P) // 15)].round(1).tolist(),
                             **prob_fields(np.array([q[0] for q in t], float), np.array([q[1] for q in t], float))})
    fb_out = []
    for f in fast_breaks:
        p = xy(c, d, n, [[s[f["level"]], 0]])[0]
        cv2.drawMarker(ov, tuple(p.astype(int)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 28, 3)
        fb_out.append({"kind": f["kind"], "xy": p.round(1).tolist(),
                       "from_orifice_mm": round(float(s[f["level"]] - s[f["track_start"]]) * mmpp, 2) if mmpp else None})
    cv2.imwrite(f"{CASE}/overlay.png", ov)
    images = write_maps(I0, I, cache, A, visible, accepted, rejected, T)
    # gmm / kmeans overlays: ungated class probability (gmm smoothed along the root like its strip tab)
    raw = {"gmm": lambda v: ndi.uniform_filter1d(v, max(1, ALONG // STEP), axis=0), "kmeans": lambda v: v}
    views = {k: np.where(A, np.clip(f(cache[f"_{k}_view"]), 0, 1), 0).astype(np.float32)
             for k, f in raw.items() if k in pmaps and f"_{k}_view" in cache}
    layers = write_layers(pmaps, tooth, c, d, n, s, u, views)
    write_views(gray, ov, tooth, layers)

    # what else the mask says about this tooth (shown to the dentist next to the canal findings)
    apex = xy(c, d, n, [[s1, 0]])[0]
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    near_apex = (xx - apex[0]) ** 2 + (yy - apex[1]) ** 2 <= (0.15 * (s1 - s0)) ** 2
    grown = cv2.dilate(tooth.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    # areas in mm^2 (0.02 mm/px assumed if unknown); specks below these are segmentation noise
    mm2 = lambda cls, where: float((np.isin(mask, cls) & where).sum()) * (mmpp or 0.02) ** 2  # noqa: E731
    findings = {
        "root_canal_filling": mm2((3,), tooth) >= 3.0,  # treated: a real fill runs down the canal (~10 mm2);
        # smaller RCF blobs are usually the model misreading the pulp chamber
        "filling": mm2((6,), grown) >= 0.5, "crown": mm2((4,), grown) >= 1.0,
        "apical_periodontitis": mm2((9,), near_apex) >= 1.0,  # periapical radiolucency at this apex
        "apical_lesion_mm2": round(mm2((9,), near_apex), 2),
    }
    notes = []
    if findings["apical_periodontitis"]:
        notes.append("possible apical radiolucency suggested by segmentation; verify on the film and clinically")
    prior = PRIORS.get(fdi)
    if fdi and not prior:
        notes.append(f"FDI {fdi}: no anatomy prior (premolars and molars only)")
    if prior and max(seq) < prior[2] and prior[1] >= 0.25:
        notes.append(f"{prior[0]}: ~{prior[1]:.0%} have {prior[2]}+ canals ({prior[3]}) but {max(seq)} found - "
                     "look for a missed canal (eccentric view / CBCT); the agent may retry with lower PROM")
    rp = ROOT_PRIORS.get(fdi)
    if rp and root_count < rp[1]:
        notes.append(f"{prior[0] if prior else f'FDI {fdi}'}: ~{rp[0]:.0%} have {rp[1]}+ roots ({rp[2]}) but {root_count} "
                     "found - check for a second (often palatal) root on an angled view / CBCT")
    if root_count > 1:
        notes.append("several roots: configuration/Vertucci are given per root in `roots`; canal_count is the total")
    for j, q in enumerate(root_seqs):
        if max(q) == 0 and root_count > 1:
            notes.append(f"root {j + 1} has no canal found - a missed (calcified/faint) canal, or part of a "
                         "neighbouring tooth inside the selection: check the overlay")
    if not mmpp:
        notes.append("no mm_per_px given: lengths in px only")
    if any(ca["kind"] == "hidden" for ca in canals):
        notes.append("hidden canals are candidates found by independent CV methods on one 2-D view - confirm "
                     "with an angled view or CBCT")
    for ca in canals:
        if ca["paired"]:
            notes.append(f"{ca['id']}: possible TWO canals close together - the dark band is double width with two dark lines "
                         "inside (an oval or C-shaped canal can look the same); confirm with a shifted view or CBCT")
    for f in fb_out:
        where = f" {f['from_orifice_mm']} mm from the orifice" if f["from_orifice_mm"] is not None else ""
        notes.append(f"fast break candidate ({f['kind']}){where}: inspect below it for a possible canal split or image artifact")
    if proj != "straight" and len(canals) >= 2:
        notes.append(f"{proj}-shifted view: apply SLOB - the canal that moved with the tube shift is lingual")
    tooth_len = float(s1 - s0)
    result = {
        "look_at": ["read_file /case/view/overlay.jpg (traces on the tooth)",
                    "read_file /case/view/probability.jpg (canal probability on the X-ray)"],
        "fdi": fdi, "tooth": prior[0] if prior else None, "prior_multi_canal": prior[1] if prior else None,
        "prior_min_canals": prior[2] if prior else None,
        "projection": proj, "mm_per_px": mmpp, "root_count": root_count,
        "canal_count": max(seq), "configuration": "-".join(map(str, seq)),
        "vertucci_type": VERTUCCI.get(seq) if root_count == 1 else None,
        "roots": classify_roots(root_seqs, canals, rr, T, wide, k_start, n, fdi, proj),
        "canal_count_probability": canal_count_probability(
            fdi, sum(ca["kind"] == "visible" for ca in canals),
            [ca["confidence_pct"] / 100 for ca in canals if ca["kind"] == "hidden"]
            + [0.5 * x.get("probability", 0) for x in rejected_out]),
        "canals": canals,
        "tooth_length_px": round(tooth_len, 1), "tooth_length_mm": round(tooth_len * mmpp, 2) if mmpp else None,
        "axis": {"crown_xy": xy(c, d, n, [[s0, 0]])[0].round(1).tolist(),
                 "apex_xy": xy(c, d, n, [[s1, 0]])[0].round(1).tolist()},
        "findings": findings, "fast_breaks": fb_out,
        "hidden_search": {"methods_run": ARGS.methods, "min_agree": ARGS.min_agree,
                          "families_run": sorted({FAMILY.get(m, m) for m in ARGS.methods}),
                          "enhance": ARGS.enhance, "prom": PROM, "hidden_len": HIDDEN_LEN,
                          "candidates": len(candidates), "accepted": len(accepted), "rejected": rejected_out},
        "images": images, "layers": layers, "notes": notes}
    json.dump(result, open(f"{CASE}/result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "canals"} |
                     {"canals": [{k: v for k, v in ca.items() if k not in ("centreline", "prob_trace")} for ca in canals]}))


if __name__ == "__main__":
    main()
