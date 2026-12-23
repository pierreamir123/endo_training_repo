"""Automatic local alternatives when the first region growth or generated code falls short."""
import cv2
import numpy as np

from masks.mask_code import validate
from masks.mask_flood import preview


def search(review, root, box, tip, previous=None):
    x, y, right, bottom = box
    gray = review.gray[y:bottom, x:right]
    mask = review.tooth[y:bottom, x:right].astype(bool)
    labels = review.mask[y:bottom, x:right]
    local = (tip[0]-x, tip[1]-y)
    yy, xx = np.indices(mask.shape)
    radius = np.hypot(xx-local[0], yy-local[1])
    inner = mask & (radius < 85)
    outer = ~mask & (radius > 70) & (radius <= 95)
    if inner.sum() < 60 or outer.sum() < 60:
        return None, "No reliable foreground or background samples"
    smooth = cv2.GaussianBlur(gray, (0,0), 2)
    tooth, background = np.median(smooth[inner]), np.median(smooth[outer])
    if tooth < background + 5:
        return None, "Local contrast too low for region separation"
    zone = ~mask & np.isin(labels, (0,2)) & (radius <= 78)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    touching = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    proposals = []
    for fraction in (0.35, 0.60):
        if review.budget.stop():
            break
        seed = zone & (smooth > background + fraction*(tooth-background))
        markers = np.full(gray.shape, cv2.GC_BGD, np.uint8)
        markers[zone] = cv2.GC_PR_BGD
        markers[seed] = cv2.GC_PR_FGD
        markers[mask & (radius < 90)] = cv2.GC_FGD
        features = cv2.merge([gray, smooth, cv2.GaussianBlur(gray,(0,0),5)])
        cv2.grabCut(features, markers, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
        for method, region in (("Graph cut", markers == cv2.GC_PR_FGD), ("Local threshold", seed)):
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, kernel)
            count, components, stats, _ = cv2.connectedComponentsWithStats(region)
            for i in np.unique(components[touching & (radius <= 78)]):
                if not i or stats[i, cv2.CC_STAT_AREA] < 12:
                    continue
                try:
                    added = validate(gray, mask, local, components == i, labels, review.tooth.sum()*0.1)
                except ValueError:
                    continue
                if previous is not None and np.array_equal(previous, added):
                    continue
                # Rank by contrast along the new outside boundary, never by area gained.
                rim = (cv2.dilate(added.astype(np.uint8), kernel) > 0) & ~(mask | added)
                edge = (cv2.dilate(rim.astype(np.uint8), kernel) > 0) & added
                if not edge.any() or not rim.any():
                    continue
                contrast = float(smooth[edge].mean() - smooth[rim].mean())
                if contrast > 0:
                    proposals.append((contrast, method, added))
    if not proposals:
        return None, "No additional connected region passed the image checks"
    _, method, pixels = max(proposals, key=lambda item:item[0])
    url, image = preview(review, root, box, pixels, prefix="automatic")
    return (pixels, image, url), f"{method} proposed {int(pixels.sum())} pixels"
