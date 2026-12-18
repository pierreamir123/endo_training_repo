"""Refine the PRNet segmentation with unsupervised Gaussian-mixture models beside the model.

1. Global GMM fusion: one Gaussian per class over [smoothed intensity, local detail], fitted on pixels the model is
   confident about (>= CONF), then EM rounds over the UNCERTAIN pixels (max prob < UNSURE) with the model's
   per-pixel probability as the prior: posterior ~ p_model(c)^ALPHA x N(x | class c)^BETA. Confident pixels never
   change. Root filling / crown / filling ("metal") and implant / ortho / lesion are never touched - letting the
   GMM move metal edges cost root-filling Dice in testing.
2. Local (per-tooth) pulp-vs-dentin fusion: brightness varies across an X-ray, so inside each tooth a 2-class model
   (dentin vs pulp) is fitted on that tooth's own confident pixels and re-decides its uncertain tooth/pulp pixels.

Measured on 30 PRAD test images (ground truth labels): pulp Dice 0.703 -> 0.710 (19 images better, 9 worse),
tooth / bone / root filling unchanged. A k-means pulp-growing step was tried and REMOVED: it lowered pulp Dice at
every setting (0.700 / 0.694 for 0.2 / 0.4 mm).

Tooth OUTLINE (missed root tips / lower roots, the biggest error: ~5% of the tooth missed and ~8% extra, far from
the edge, in every one of 60 test images): none of these could be fixed here, tooth-union Dice on 29 test images
(no implant) baseline 0.917 -> lower tooth threshold 0.4/0.3: 0.913/0.909; per-tooth tooth-vs-bone GMM growth
(R 40-80 px): 0.890-0.909; marker watershed on the gradient (R 25-50 px): 0.894-0.914; flip test-time augmentation
0.919 (+0.002, 3x the inference time). 80% of the missed pixels are outside what the GMM can act on (41% are
confidently "bone", p > 0.8), and tooth and bone brightness overlap. Needs a better model, not post-processing.
Also tried, the strongest version: per-tooth tooth-vs-bone GMM over [intensity, detail, texture] inside a 60 px band,
EM-updated, posterior = tempered model prior (alpha 0.3 / 1.0) x Gaussians x a distance penalty: Dice 0.902-0.911 on
29 images (model 0.917) at every setting. The pixels it adds are right only 17-22% of the time and it recovers 6-8% of
the missed root (same on the 30 images not used to pick the settings), so it is not even usable as a suggestion.
The dentist's polygon correction (server.py /mask) is the working fix until the model is retrained.

    python cv_agent/refine.py [n_images]   -> Dice per class, model vs refined, on PRAD test images
"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage as ndi

REFINE_CLASSES = (0, 1, 2, 7)  # background, tooth, bone, pulp - metal classes protected
TOOTH = (1, 3, 4, 6, 7)
CONF, UNSURE, BETA = 0.9, 0.6, 0.5          # global step
LOCAL_UNSURE, LOCAL_BETA = 0.8, 1.0         # per-tooth pulp step
ALPHA = 1.0


def features(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    return np.stack([g, g - cv2.GaussianBlur(g, (0, 0), 8)], -1)  # intensity + local detail


def _logpdf(X, mu, cov):
    d = X - mu
    inv = np.linalg.inv(cov)
    return -0.5 * (np.einsum("ni,ij,nj->n", d, inv, d) + np.log(np.linalg.det(cov)) + 2 * np.log(2 * np.pi))


def gmm_fuse(gray, probs, iters=3):
    """global step -> (mask, n changed pixels)"""
    F = features(gray)
    P = probs.astype(np.float32) / 255.0
    model, pmax = P.argmax(0), P.max(0)
    classes = [c for c in REFINE_CLASSES if (model == c).sum() > 500]
    rng = np.random.default_rng(0)
    conf_X = {}
    for c in classes:
        sel = (model == c) & (pmax >= CONF)
        if sel.sum() < 200:
            sel = model == c
        X = F[sel]
        conf_X[c] = X[rng.choice(len(X), min(len(X), 20000), replace=False)]
    mus = {c: conf_X[c].mean(0) for c in classes}
    covs = {c: np.cov(conf_X[c].T) + np.eye(2) * 1e-2 for c in classes}
    U = (pmax < UNSURE) & np.isin(model, classes)
    if U.sum() == 0:
        return model.astype(np.uint8), 0
    X = F[U]
    prior = np.stack([P[c][U] for c in classes], 1) + 1e-4
    for _ in range(iters):
        L = np.stack([_logpdf(X, mus[c], covs[c]) for c in classes], 1)
        lp = ALPHA * np.log(prior) + BETA * L
        lp -= lp.max(1, keepdims=True)
        R = np.exp(lp)
        R /= R.sum(1, keepdims=True)
        for k, c in enumerate(classes):  # M-step: confident sample (weight 1) + uncertain pixels (weight R)
            w = np.r_[np.ones(len(conf_X[c])), R[:, k]]
            Z = np.r_[conf_X[c], X]
            mus[c] = (w[:, None] * Z).sum(0) / w.sum()
            dz = Z - mus[c]
            covs[c] = (w[:, None, None] * np.einsum("ni,nj->nij", dz, dz)).sum(0) / w.sum() + np.eye(2) * 1e-2
    out = model.astype(np.uint8).copy()
    out[U] = np.array(classes, np.uint8)[R.argmax(1)]
    return out, int((out != model).sum())


def local_pulp_fuse(gray, mask, probs):
    """per-tooth step -> (mask, n changed pixels)"""
    F = features(gray)
    P = probs.astype(np.float32) / 255.0
    pmax = P.max(0)
    out = mask.copy()
    n, comp = cv2.connectedComponents(np.isin(mask, TOOTH).astype(np.uint8))
    changed = 0
    for k in range(1, n):
        reg = comp == k
        if reg.sum() < 5000:
            continue
        ys, xs = np.nonzero(reg)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        r, mm, pm, FF = reg[y0:y1, x0:x1], mask[y0:y1, x0:x1], pmax[y0:y1, x0:x1], F[y0:y1, x0:x1]
        conf = {c: r & (mm == c) & (pm >= CONF) for c in (1, 7)}
        if conf[7].sum() < 200 or conf[1].sum() < 500:
            continue
        mu = {c: FF[conf[c]].mean(0) for c in (1, 7)}
        cov = {c: np.cov(FF[conf[c]].T) + np.eye(2) * 1e-2 for c in (1, 7)}
        U = r & np.isin(mm, (1, 7)) & (pm < LOCAL_UNSURE)
        if not U.any():
            continue
        pr = np.stack([P[1, y0:y1, x0:x1][U], P[7, y0:y1, x0:x1][U]], 1) + 1e-4
        pr /= pr.sum(1, keepdims=True)
        lp = np.log(pr) + LOCAL_BETA * np.stack([_logpdf(FF[U], mu[c], cov[c]) for c in (1, 7)], 1)
        sub = out[y0:y1, x0:x1]
        new = np.array([1, 7], np.uint8)[lp.argmax(1)]
        changed += int((sub[U] != new).sum())
        sub[U] = new
    return out, changed


def clean(m, minfrac=0.002, keep=(9,)):
    """Drop per-class islands under 0.2% of the image; the pixels go to the nearest surviving class.
    Tested on 60 test images: tooth-union Dice 0.9156 -> 0.9162, every class >= model except class 9
    (small lesions, so exempt). ponytail: no smoothing, median filters added nothing."""
    out, minpx = m.copy(), int(minfrac * m.size)
    for c in np.unique(m):
        if c == 0 or c in keep:
            continue
        lab, n = ndi.label(m == c)
        for i, s in enumerate(ndi.sum(np.ones_like(lab), lab, range(1, n + 1)), 1):
            if s < minpx:
                out[lab == i] = 0
    gone = (out == 0) & (m != 0)
    if gone.any():
        idx = ndi.distance_transform_edt(out == 0, return_distances=False, return_indices=True)
        out[gone] = out[idx[0][gone], idx[1][gone]]
    return out


def refine(gray, probs):
    """-> refined mask, stats"""
    m1, c1 = gmm_fuse(gray, probs)
    m2, c2 = local_pulp_fuse(gray, m1, probs)
    m2 = clean(m2)
    return m2, {"global_gmm_changed_px": c1, "local_pulp_changed_px": c2,
                "uncertain_px": int((probs.max(0) < UNSURE * 255).sum())}


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from PIL import Image

    from segment import REPO, segment_probs
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    stems = [ln.split()[0] for ln in open(os.path.join(REPO, "segmentation_model", "splits.txt")) if ln.split()[1:] == ["test"]][:n]
    cls = {1: "tooth", 2: "bone", 3: "RCF", 7: "pulp"}
    dice = lambda a, b: 2 * (a & b).sum() / max(1, a.sum() + b.sum())  # noqa: E731
    acc = {k: {c: [] for c in cls} for k in ("model", "refined")}
    for st in stems:
        img = os.path.join(REPO, "dataset", "image", f"{st}.jpg")
        gt = np.array(Image.open(os.path.join(REPO, "dataset", "label", f"{st}.png")))
        model, probs = segment_probs(img)
        ref, _ = refine(np.array(Image.open(img).convert("L")), probs)
        for k, m in (("model", model), ("refined", ref)):
            for c in cls:
                if (gt == c).sum():
                    acc[k][c].append(dice(m == c, gt == c))
    print(f"Dice on {len(stems)} PRAD test images:  " + "".join(f"{cls[c]:>8}" for c in cls))
    for k in acc:
        print(f"{k:>36}  " + "".join(f"{np.mean(acc[k][c]):8.4f}" for c in cls))
    assert np.mean(acc["refined"][7]) >= np.mean(acc["model"][7]) - 0.005, "refinement lost pulp Dice"
