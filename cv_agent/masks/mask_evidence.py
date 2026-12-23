"""Local, image-aligned support for the original mask. Suggestions never modify pixels."""
import base64
from pathlib import Path

import cv2
import numpy as np


def displacement(gray, mask):
    """Search along outward normals for a light-to-dark transition at two scales."""
    signed = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1-mask, cv2.DIST_L2, 5)
    smooth = cv2.GaussianBlur(signed, (0, 0), 3)
    normals = -np.stack([cv2.Sobel(smooth, cv2.CV_32F, dx, dy) for dx, dy in [(1, 0), (0, 1)]], -1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    field = np.zeros((*mask.shape, 2), np.float32)
    if not contours:
        return field
    p = np.concatenate(contours)[:, 0, :].astype(np.float32)
    x, y = p.astype(int).T
    n = normals[y, x]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-5)
    offsets = np.arange(-16, 33, dtype=np.float32)
    samples = p[:, None, :] + n[:, None, :] * offsets[None, :, None]
    profiles = [cv2.remap(cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32),
                          samples, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for sigma in (1.5, 4)]
    scores = np.minimum(*(v[:, :-8] - v[:, 8:] for v in profiles))
    offsets = offsets[4:-4]
    valid = ((samples >= 1) & (samples < np.array(mask.shape[::-1])-1)).all(axis=2)
    scores[~(valid[:, :-8] & valid[:, 8:])] = -np.inf
    rank = scores - 0.25 * np.abs(offsets)
    shift = offsets[rank.argmax(axis=1)]
    shift[rank.max(axis=1) < 6] = 0
    field[y, x] = n * shift[:, None]
    return field


def filter_support(review, box):
    x, y, right, bottom = box
    layers = []
    for layer in review.result.get("layers", []):
        if layer.get("name") not in ("ridge", "gabor", "frangi", "tophat") or not layer.get("bbox"):
            continue
        rgba = review._layer(layer)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
            continue
        l, t, r, b = map(int, layer["bbox"])
        a, c, u, v = max(l, x), max(t, y), min(r, right), min(b, bottom)
        if a >= u or c >= v:
            continue
        tile = np.zeros((bottom-y, right-x), np.uint8)
        tile[c-y:v-y, a-x:u-x] = cv2.resize(rgba[..., 3], (r-l, b-t))[c-t:v-t, a-l:u-l]
        layers.append(tile)
    return np.mean(layers, axis=0).astype(np.uint8) if layers else None


def outline_support(gray, mask):
    """Find sustained outward intensity drops, including beyond a short mask."""
    if not mask.any() or mask.all():
        return np.zeros_like(gray)
    distance = cv2.distanceTransform(1-mask, cv2.DIST_L2, 5) - cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    def gradient(src, sigma):
        smoothed = cv2.GaussianBlur(src, (0, 0), sigma)
        return [cv2.Sobel(smoothed, cv2.CV_32F, dx, dy, scale=0.125) for dx, dy in [(1, 0), (0, 1)]]

    nx, ny = gradient(distance, 9)
    length = np.maximum(cv2.magnitude(nx, ny), 0.1)
    nx, ny = nx/length, ny/length
    votes = []
    for sigma in (2, 4, 8):
        gx, gy = gradient(gray.astype(np.float32), sigma)
        drop = np.maximum(0, -gx*nx - gy*ny)
        alignment = drop / (cv2.magnitude(gx, gy) + 0.01)
        votes.append(sigma * drop * alignment)
    strength = np.cbrt(votes[0]*votes[1]*votes[2])
    # Average along the boundary, then suppress broad slopes across it.
    y, x = np.indices(gray.shape, dtype=np.float32)
    def sample(a, dx, dy):
        return cv2.remap(a, x+dx, y+dy, cv2.INTER_LINEAR)
    score = sum(sample(strength, -ny*t, nx*t) for t in (-8, -4, 0, 4, 8)) / 5
    shoulder = (sample(score, nx*7, ny*7) + sample(score, -nx*7, -ny*7)) / 2
    score = np.maximum(score - shoulder*0.8, 0)
    score *= np.exp(-0.5 * (distance / np.where(distance < 0, 14, 38))**2)
    peak = max(3.0, float(np.percentile(score, 99.8)))
    return (255 * np.clip((score/peak - 0.09)/0.91, 0, 1)**0.68).astype(np.uint8)


def apex_crop(review, box):
    layer = next((v for v in review.result.get("layers", []) if v["name"] == "apex"), None)
    if not layer:
        return None
    rgba = review._layer(layer)
    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
        return None
    x,y,r,b = box
    l,t,u,v = map(int, layer["bbox"])
    a,c,d,e = max(x,l),max(y,t),min(r,u),min(b,v)
    if d <= a or e <= c:
        return None
    crop = np.full((b-y,r-x,3), 110, np.uint8)
    part = rgba[c-t:e-t,a-l:d-l]
    valid = part[:,:,3] > 0
    if not valid.any():
        return None
    crop[c-y:e-y,a-x:d-x][valid] = part[:,:,:3][valid]
    return base64.b64encode(cv2.imencode(".jpg",crop)[1]).decode()


def sheet(review, root, box):
    x, y, r, b = box
    gray = review.gray[y:b, x:r]
    mask = review.tooth[y:b, x:r].astype(np.uint8)
    enhanced = cv2.createCLAHE(2, (8, 8)).apply(gray)
    edges = outline_support(gray, mask)
    vectors = displacement(gray, mask)
    overlay = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    overlay[cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0] = (255, 210, 0)
    occupied = set()
    for j, i in zip(*np.nonzero(np.linalg.norm(vectors, axis=2) >= 3)):
        cell = (j//14, i//14)
        if cell in occupied:
            continue
        occupied.add(cell)
        end = tuple(np.rint([i, j] + vectors[j, i]).astype(int))
        cv2.arrowedLine(overlay, (i, j), end, (0, 210, 255), 1, cv2.LINE_AA, tipLength=.35)
    support = filter_support(review, box)
    name = "Canal filters" if support is not None else "Local dark lines"
    if support is None:
        support = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    scale = min(1, 360/max(gray.shape))
    def tile(image, label):
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        image = cv2.copyMakeBorder(image, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(image, label, (4, 17), 0, .48, (255, 255, 255), 1, cv2.LINE_AA)
        return image
    out = np.vstack([np.hstack([tile(enhanced, "CLAHE"), tile(edges, "Root outline filter")]),
                     np.hstack([tile(overlay, "Deformation hints"), tile(support, name)])])
    folder = Path(review.d) / "maps"
    folder.mkdir(exist_ok=True)
    path = folder / f"mask_root_{root}.png"
    if not cv2.imwrite(str(path), out):
        raise OSError("Cannot save root evidence")
    ok, jpeg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise OSError("Cannot encode root evidence")
    layer = folder / f"outline_root_{root}.png"
    rgba = np.empty((*edges.shape, 4), np.uint8)
    rgba[..., :3] = (120, 255, 60)  # OpenCV BGRA
    rgba[..., 3] = edges
    if not cv2.imwrite(str(layer), rgba):
        raise OSError("Cannot save outline overlay")
    prefix = f"/api/cases/{folder.parent.name}/maps/"
    return prefix + path.name, base64.b64encode(jpeg).decode(), prefix + layer.name
