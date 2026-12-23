"""Connected region proposals on the original film, confined to the current root tip."""
import base64
from pathlib import Path

import cv2
import numpy as np


def supported_front(tooth, added):
    """Keep growth supported along the path back to the closest original boundary."""
    distance, nearest = cv2.distanceTransformWithLabels(
        (~tooth).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    y, x = np.nonzero(added)
    if not len(x) or not tooth.any():
        return distance, np.zeros_like(tooth), np.zeros_like(tooth)
    boundary = np.zeros((int(nearest.max())+1, 2), np.int32)
    boundary[nearest[tooth]] = np.argwhere(tooth)
    by, bx = boundary[nearest[y, x]].T
    # Reject a bright fringe reached by travelling around a gap in the growth front.
    support = cv2.dilate((tooth | added).astype(np.uint8), np.ones((3,3), np.uint8))
    keep = np.ones(len(x), bool)
    for fraction in np.linspace(0.05, 0.95, 19):
        sy = np.rint(y + fraction*(by-y)).astype(int)
        sx = np.rint(x + fraction*(bx-x)).astype(int)
        keep &= support[sy,sx] > 0
    direct = np.zeros_like(tooth)
    direct[y[keep],x[keep]] = True
    return distance, direct, support


def check_shape(tooth, added):
    """A crescent can be connected and hole-free yet curve back over a missing band."""
    if not added.any():
        return
    _, direct, _ = supported_front(tooth, added)
    if (added & ~direct).sum() > max(6, 0.04*added.sum()):
        raise ValueError("Hooked extension crosses a gap. Follow the original margin without wrapping around it.")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    merged = (tooth | added).astype(np.uint8)
    opened = cv2.morphologyEx(merged, cv2.MORPH_OPEN, kernel)
    if (added & (opened == 0)).sum() > max(12, 0.18*added.sum()):
        raise ValueError("Thin unsupported protrusion. Use a broader attachment or leave the tip uncertain.")


def continuous_extension(tooth, added, eligible, tip):
    distance, direct, support = supported_front(tooth, added)
    front = (tooth | direct).astype(np.uint8)
    # Taper toward the sides. A distant bright patch must not become the new tip.
    tx, ty = map(int, tip)
    gap = float(distance[ty,tx])
    yy, xx = np.indices(tooth.shape, dtype=np.float32)
    span = max(24, min(75, gap*1.8))
    taper = np.clip(1 - ((xx-tx)**2+(yy-ty)**2)/(span*span), 0, 1)
    front[(distance > (gap+4)*taper) & ~tooth] = 0
    # Regularize the union so smoothing cannot erode the original mask.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17,17))
    front = cv2.morphologyEx(front, cv2.MORPH_OPEN, kernel)
    front[tooth] = 1
    front = cv2.GaussianBlur(front.astype(np.float32), (0,0), 4) >= 0.5
    result = front & eligible & (support > 0) & ~tooth
    _, ids, stats, _ = cv2.connectedComponentsWithStats(result.astype(np.uint8))
    touching = cv2.dilate(tooth.astype(np.uint8), np.ones((3,3), np.uint8)) > 0
    valid = [i for i in np.unique(ids[touching]) if i and stats[i,cv2.CC_STAT_AREA] >= 12]
    if not valid:
        return np.zeros_like(tooth)
    return ids == max(valid, key=lambda i:stats[i,cv2.CC_STAT_AREA])


def grow(review, root, box, tip):
    x, y, right, bottom = box
    gray = review.gray[y:bottom, x:right]
    tooth = review.tooth[y:bottom, x:right].astype(bool)
    labels = review.mask[y:bottom, x:right]
    target = np.asarray(tip, float) - [x, y]
    canals = [np.asarray(c["centreline"], float) - [x, y] for c in review.result["canals"]
              if c["root"] == root and len(c["centreline"]) >= 2]
    if not canals or not tooth.any():
        return None, "Missing root or canal seed"
    path = min(canals, key=lambda p: np.linalg.norm(p[-1]-target))
    end = path[-1]
    axis = target-end
    length = np.linalg.norm(axis)
    if not 8 <= length <= 180 or axis @ (end-path[max(0, len(path)-30)]) <= 0:
        return None, "Tip outside the forward search region"
    axis /= length
    yy, xx = np.indices(gray.shape, dtype=np.float32)
    along = (xx-end[0])*axis[0] + (yy-end[1])*axis[1]
    cross = np.abs((yy-end[1])*axis[0] - (xx-end[0])*axis[1])
    inside = cv2.distanceTransform(tooth.astype(np.uint8), cv2.DIST_L2, 5)
    base = tooth & (along >= -36) & (along <= 0) & (cross < 24)
    if base.sum() < 60:
        return None, "Insufficient interior samples"
    width = float(np.clip(inside[base].max()*1.25, 12, 62))
    envelope = (along >= -15) & (along < length+4) & (
        cross < width * np.sqrt(np.clip(1-(np.maximum(0, along)/(length+5))**2, 0, 1)))
    flank = ~tooth & (cross > width+6) & (cross < width+35) & (along > 0) & (along < length)
    if flank.sum() < 40:
        return None, "Insufficient surrounding samples"
    image = cv2.GaussianBlur(gray, (0, 0), 2.5)
    high, low = float(np.median(image[base])), float(np.median(image[flank]))
    if high-low < 5:
        return None, "Weak separation between seed and surroundings"
    eligible = ~tooth & np.isin(labels, (0, 2))
    # Fixed thresholds avoid drift across gradual intensity changes.
    seed = np.unravel_index(np.argmin(np.where(tooth & envelope, along**2+cross**2, np.inf)), tooth.shape)
    if not envelope[seed] or not tooth[seed]:
        return None, "No connected seed"
    best = None
    for fraction in (0.65, 0.5, 0.35):
        tissue = (image >= low + fraction*(high-low)).astype(np.uint8)
        tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # Remove thin leaks and seal small voids within a supported region.
        tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        joined = ((tissue > 0) | tooth).astype(np.uint8)
        contours, _ = cv2.findContours((joined & envelope).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = cv2.drawContours(np.zeros_like(tissue), contours, -1, 1, cv2.FILLED)
        tissue |= filled & (image >= low)
        allowed = (envelope & (tooth | (eligible & (tissue > 0)))).astype(np.uint8)
        cv2.floodFill(allowed, None, (int(seed[1]), int(seed[0])), 2, flags=4)
        added = continuous_extension(tooth, (allowed == 2) & eligible, eligible & envelope, target)
        count = int(added.sum())
        if count < 12 or count > review.tooth.sum()*0.1:
            continue
        try:
            check_shape(tooth, added)
        except ValueError:
            continue
        gap = float(np.hypot(xx[added]-target[0], yy[added]-target[1]).min())
        if gap >= np.hypot(xx[tooth]-target[0], yy[tooth]-target[1]).min():
            continue
        if best is None or gap < best[0]:
            best = gap, added
        if gap <= 6:
            break
    if best is None:
        return None, "No bounded connected extension"
    gap, added = best
    return added, f"{int(added.sum())} proposed pixels, {gap:.1f} px from estimated tip"


def preview(review, root, box, pixels, prefix="flood"):
    x, y, right, bottom = box
    gray = review.gray[y:bottom, x:right]
    image = cv2.cvtColor(cv2.createCLAHE(2, (8, 8)).apply(gray), cv2.COLOR_GRAY2BGR)
    original = review.tooth[y:bottom, x:right].astype(np.uint8)
    image[cv2.morphologyEx(original, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (255, 210, 0)
    image[pixels] = 0.45*image[pixels] + 0.55*np.array([45, 235, 60])
    path = Path(review.d) / "maps" / f"{prefix}_root_{root}.png"
    path.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError("Cannot save flood fill preview")
    return f"/api/cases/{path.parent.parent.name}/maps/{path.name}", base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
