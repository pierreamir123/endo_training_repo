"""SAM 2.1 click-to-segment for the Doctor tab: the dentist clicks +/- points, SAM proposes a region.
A proposal is only a preview; it becomes a dentist label when they press Apply (server.py paint_mask).
General SAM weights, not dental-tuned: root tips in low contrast may need extra clicks."""
import os
import threading

import numpy as np
import torch
from PIL import Image

CKPT = "facebook/sam2.1-hiera-small"
_lock = threading.Lock()
_model = _proc = None
_cache = {}  # image path -> (mtime, embeddings, original size): encode once per image, decode per click


def _load():
    global _model, _proc
    if _model is None:
        from transformers import Sam2Model, Sam2Processor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _proc = Sam2Processor.from_pretrained(CKPT)
        _model = Sam2Model.from_pretrained(CKPT).to(dev).eval()
    return _model, _proc


def _embed(path):
    m, p = _load()
    key = os.path.getmtime(path)
    if _cache.get(path, (None,))[0] != key:
        img = Image.open(path).convert("RGB")
        px = p(images=img, return_tensors="pt").pixel_values.to(m.device)
        with torch.no_grad():
            emb = m.get_image_embeddings(px)
        _cache.clear()  # ponytail: one image cached (VRAM is 6 GB); keep an LRU if several dentists click at once
        _cache[path] = (key, emb, [img.height, img.width])
    return _cache[path][1:]


def predict(path, points, labels):
    """-> bool HxW mask, the best of SAM's 3 proposals by predicted IoU. points = [[x, y]] in image pixels, labels 1/0."""
    with _lock:
        m, p = _load()
        emb, size = _embed(path)
        inp = p(input_points=[[[list(map(float, q)) for q in points]]], input_labels=[[list(map(int, labels))]],
                original_sizes=[size], return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m(input_points=inp["input_points"], input_labels=inp["input_labels"], image_embeddings=emb,
                    multimask_output=True)
        masks = p.post_process_masks(out.pred_masks.cpu(), [size])[0][0]  # (3, H, W)
        return masks[int(out.iou_scores[0, 0].argmax())].numpy().astype(bool)


if __name__ == "__main__":
    import glob
    import time
    from scipy import ndimage
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img = sorted(glob.glob(os.path.join(repo, "dataset", "image", "*.jpg")))[0]
    gt = np.array(Image.open(img.replace("image", "label").replace(".jpg", ".png"))) == 1
    lab, n = ndimage.label(gt)
    big = 1 + int(np.argmax(ndimage.sum(gt, lab, range(1, n + 1))))
    tooth = lab == big
    y, x = np.unravel_index(ndimage.distance_transform_edt(tooth).argmax(), tooth.shape)  # deepest point of a tooth
    t = time.time(); predict(img, [[x, y]], [1]); t1 = time.time()
    pred = predict(img, [[x, y]], [1]); t2 = time.time()
    dice = 2 * (pred & tooth).sum() / (pred.sum() + tooth.sum())
    print(f"{os.path.basename(img)} click ({x},{y}) dice {dice:.3f}; first {t1 - t:.2f}s (load+embed), click {t2 - t1:.3f}s")
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    assert dice > 0.5, dice  # smoke test: one click often covers only part of a tooth (0.67 on 1-1-2)
