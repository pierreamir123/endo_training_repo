"""DenPAR tooth instance segmentation (YOLOv8s-seg ONNX, CPU). Weights: models/denpar/tooth_seg.onnx, from
huggingface.co/rummanadib023/denpar-bone-loss-v2. The file says AGPL-3.0: local research use only."""
import functools
import os

import cv2
import numpy as np

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "denpar", "tooth_seg.onnx")
SIZE = 768


@functools.cache
def _session():
    import onnxruntime as ort
    return ort.InferenceSession(WEIGHTS, providers=["CPUExecutionProvider"])


def teeth(gray):
    """-> [(bool mask at original size, score)], one per tooth; [] when the weights are not installed"""
    if not os.path.exists(WEIGHTS):
        return []
    h, w = gray.shape
    s = SIZE / max(h, w)
    nw, nh = round(w * s), round(h * s)
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(gray, (nw, nh))
    boxes_out, protos = _session().run(None, {"images": np.repeat(canvas[None, None].astype(np.float32) / 255, 3, axis=1)})
    p = boxes_out[0].T
    p = p[p[:, 4] >= 0.25]
    boxes = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)] for cx, cy, bw, bh in p[:, :4]]
    out = []
    for i in np.array(cv2.dnn.NMSBoxes(boxes, p[:, 4].tolist(), 0.25, 0.5), int).reshape(-1):
        r = p[i]
        m = 1 / (1 + np.exp(-(r[5:37] @ protos[0].reshape(32, -1)))).reshape(192, 192)
        m = cv2.resize(m.astype(np.float32), (SIZE, SIZE))
        cx, cy, bw, bh = r[:4]
        x0, y0, x1, y1 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2)), int(cx + bw / 2) + 1, int(cy + bh / 2) + 1
        crop = np.zeros_like(m)
        crop[y0:y1, x0:x1] = m[y0:y1, x0:x1]
        out.append((cv2.resize(crop[py:py + nh, px:px + nw], (w, h)) > 0.5, float(r[4])))
    return out
