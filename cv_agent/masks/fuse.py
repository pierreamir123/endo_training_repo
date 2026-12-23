"""Tooth outlines from DenPAR, pulp and every other class from PRNet (plan/04-masks.md)."""
import cv2
import numpy as np

TEETH = (1, 3, 4, 6, 7)  # PRNet: dentin, root filling, crown, filling, pulp
CORE = (3, 7)            # root filling, pulp: what only a real tooth holds
CORE_MIN = 200           # px of pulp / filling that make a piece DenPAR missed a tooth
MIN_AREA = 0.01          # share of the image, as tooth_instances


def _largest(m):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return m if n <= 2 else lab == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())


def fuse(prnet, instances, split):
    """prnet: class mask; instances: [(bool mask, score)]; split: trace.tooth_instances.
    -> (mask, teeth int32 one id per tooth, {id: {source, agreement, check}})"""
    tooth_px = np.isin(prnet, TEETH)
    big = MIN_AREA * prnet.size
    teeth = np.zeros(prnet.shape, np.int32)
    for k, (m, _) in enumerate(sorted(instances, key=lambda i: i[1]), 1):  # higher score painted last
        teeth[_largest(m)] = k  # DenPAR masks carry loose specks; a tooth is one piece
    ids = [k for k in np.unique(teeth) if k and (teeth == k).sum() >= big]
    teeth[~np.isin(teeth, ids)] = 0
    source = {}
    if not ids:
        teeth = split(prnet).astype(np.int32)
        mask = prnet.copy()
        source = {int(k): "prnet" for k in np.unique(teeth) if k}
    else:
        # pulp / filling touching an outline belongs to it, so a clipped root tip does not cut the canal
        n, core = cv2.connectedComponents(np.isin(prnet, CORE).astype(np.uint8))
        near = cv2.dilate(teeth.astype(np.float32), np.ones((11, 11), np.uint8)).astype(np.int32)
        for c in range(1, n):
            piece = core == c
            touching = near[piece]
            if touching.any():
                teeth[piece & (teeth == 0)] = np.bincount(touching[touching > 0]).argmax()
        source = {int(k): "denpar" for k in ids}
        found = cv2.dilate((teeth > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        n, rest = cv2.connectedComponents((tooth_px & ~found).astype(np.uint8))
        for c in range(1, n):
            piece = rest == c
            if piece.sum() >= big and np.isin(prnet[piece], CORE).sum() >= CORE_MIN:
                k = int(teeth.max()) + 1
                teeth[piece] = k
                source[k] = "prnet"
        mask = prnet.copy()
        mask[tooth_px & (teeth == 0)] = 0
        mask[(teeth > 0) & np.isin(prnet, (0, 2, 9))] = 1
    # number left to right
    order = sorted(source, key=lambda k: np.nonzero(teeth == k)[1].mean())
    out, info = np.zeros_like(teeth), {}
    for i, k in enumerate(order, 1):
        m = teeth == k
        out[m] = i
        near = cv2.dilate(m.astype(np.uint8), np.ones((51, 51), np.uint8)) > 0
        ref = tooth_px & near & ((out == i) | ~((teeth > 0) & ~m))
        total = m.sum() + ref.sum()
        agreement = float(2 * (m & ref).sum() / total) if total else 0.0
        info[i] = {"source": source[k], "agreement": round(agreement, 3), "check": agreement < 0.8}
    return mask, out, info
