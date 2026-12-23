"""PRNet -> ONNX, and a torch-free runner (onnxruntime + numpy sliding window).

  python segmentation_model/onnx_infer.py export  --ckpt segmentation_model/runs/best.pt
  python segmentation_model/onnx_infer.py compare --ckpt segmentation_model/runs/best.pt --n 20

`predict_logits` needs only numpy + onnxruntime (the point: no 5 GB torch/CUDA in a deploy image).
Export and compare import torch/MONAI.

model.py's channel_shuffle() calls random.shuffle on every forward, so the exporter freezes ONE permutation
(random.seed(SEED) right before the trace). That also makes the ONNX model deterministic.
compare prints Dice vs ground truth for: torch with its natural random shuffle, torch with the frozen permutation
(must match ONNX), and ONNX.
"""
import argparse
import os
import random
import time

import numpy as np

os.environ.setdefault("PRAD_KEEP_CLASSES", "1,2,3,4,5,6,7,8,9")  # runs/best.pt = 10-class; must precede `import dataset`
SEED = 0
ROI = 256


def windows(size, roi=ROI, overlap=0.25):
    """window starts, same rule as MONAI sliding_window_inference (overlap 0.25, last window clamped to the edge)"""
    step = int(roi * (1 - overlap))
    n = max(1, -(-(size - roi) // step) + 1)
    return [min(i * step, size - roi) for i in range(n)]


def predict_logits(sess, x):
    """x: (H, W) float32, already z-scored, H and W >= 256 -> (C, H, W) logits, windows averaged (MONAI 'constant')"""
    H, W = x.shape
    name = sess.get_inputs()[0].name
    acc = cnt = None
    for y0 in windows(H):
        for x0 in windows(W):
            o = sess.run(None, {name: x[None, None, y0:y0 + ROI, x0:x0 + ROI].astype(np.float32)})[0][0]
            if acc is None:
                acc, cnt = np.zeros((o.shape[0], H, W), np.float32), np.zeros((H, W), np.float32)
            acc[:, y0:y0 + ROI, x0:x0 + ROI] += o
            cnt[y0:y0 + ROI, x0:x0 + ROI] += 1
    return acc / cnt


def _load_torch_model(ckpt_path):
    import torch
    from dataset import CROP, IN_CHANNELS, NUM_CLASSES
    from model import PRNet
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck["num_classes"] == NUM_CLASSES, (ck["num_classes"], NUM_CLASSES, "set PRAD_KEEP_CLASSES")
    m = PRNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, input_size=CROP)
    m.load_state_dict(ck["model"])
    return m.eval(), NUM_CLASSES


def export(ckpt_path, out_path):
    import torch
    m, _ = _load_torch_model(ckpt_path)
    x = torch.randn(1, 1, ROI, ROI)
    random.seed(SEED)  # the shuffle sequence of this one trace is what gets frozen
    with torch.no_grad():
        torch.onnx.export(m, (x,), out_path, input_names=["x"], output_names=["logits"], opset_version=17,
                          dynamo=False)
    print(f"exported {out_path} ({os.path.getsize(out_path) / 1e6:.0f} MB)")


def _dice(pred, gt, classes):
    out = {}
    for c in classes:
        g, p = gt == c, pred == c
        if g.sum():
            out[c] = 2 * (g & p).sum() / (g.sum() + p.sum())
    return out


def compare(ckpt_path, onnx_path, n):
    import onnxruntime as ort
    import torch
    from monai.data import Dataset
    from dataset import class_names, eval_transforms, list_pairs
    m, nc = _load_torch_model(ckpt_path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ds = Dataset(list_pairs("val", n), eval_transforms)
    names = class_names()
    classes = range(1, nc)
    acc = {k: {c: [] for c in classes} for k in ("torch_random", "torch_frozen", "onnx")}
    agree, t_onnx, worst = [], [], 0.0

    def torch_logits(x, seeded):
        out = np.zeros((nc,) + x.shape, np.float32)
        cnt = np.zeros(x.shape, np.float32)
        for y0 in windows(x.shape[0]):
            for x0 in windows(x.shape[1]):
                if seeded:
                    random.seed(SEED)
                with torch.no_grad():
                    o = m(torch.from_numpy(x[None, None, y0:y0 + ROI, x0:x0 + ROI]).to(dev))[0].cpu().numpy()
                out[:, y0:y0 + ROI, x0:x0 + ROI] += o
                cnt[y0:y0 + ROI, x0:x0 + ROI] += 1
        return out / cnt

    # 1. one window, same seed -> the exported graph must equal the eager model (up to float error)
    s0 = ds[0]
    w = s0["image"][0].numpy()[:ROI, :ROI].astype(np.float32)
    random.seed(SEED)
    with torch.no_grad():
        ref = m(torch.from_numpy(w[None, None]).to(dev))[0].cpu().numpy()
    got = sess.run(None, {"x": w[None, None]})[0][0]
    worst = float(np.abs(ref - got).max())
    print(f"single window, frozen permutation: max |torch - onnx| logit diff = {worst:.2e} "
          f"(logit range {ref.min():.1f}..{ref.max():.1f}), argmax agreement {(ref.argmax(0) == got.argmax(0)).mean():.4%}")

    # 2. full images
    for i in range(len(ds)):
        s = ds[i]
        x, gt = s["image"][0].numpy().astype(np.float32), s["label"][0].numpy()
        t = time.time()
        lo = predict_logits(sess, x)
        t_onnx.append(time.time() - t)
        preds = {"onnx": lo.argmax(0), "torch_random": torch_logits(x, False).argmax(0),
                 "torch_frozen": torch_logits(x, True).argmax(0)}
        agree.append(float((preds["onnx"] == preds["torch_frozen"]).mean()))
        for k, p in preds.items():
            for c, d in _dice(p, gt, classes).items():
                acc[k][c].append(d)
        print(f"  image {i + 1}/{len(ds)}  onnx {t_onnx[-1]:.1f}s  onnx==torch_frozen {agree[-1]:.3%}", flush=True)

    print(f"\nDice on {len(ds)} val images (class present in GT only)")
    print(f"{'class':<24}{'torch random':>13}{'torch frozen':>13}{'onnx':>9}{'n':>5}")
    mean = {k: [] for k in acc}
    for c in classes:
        row = {k: float(np.mean(v[c])) if v[c] else float("nan") for k, v in acc.items()}
        for k in row:
            if not np.isnan(row[k]):
                mean[k].append(row[k])
        print(f"{names[c]:<24}{row['torch_random']:>13.4f}{row['torch_frozen']:>13.4f}{row['onnx']:>9.4f}{len(acc['onnx'][c]):>5}")
    print(f"{'MEAN':<24}" + "".join(f"{np.mean(mean[k]):>{w}.4f}" for k, w in (("torch_random", 13), ("torch_frozen", 13), ("onnx", 9))))
    print(f"\nonnx vs torch_frozen pixel agreement: mean {np.mean(agree):.4%}, min {np.min(agree):.4%}")
    print(f"onnx CPU time per 512x512 image: mean {np.mean(t_onnx):.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "compare"])
    ap.add_argument("--ckpt", default=os.path.join(os.path.dirname(__file__), "runs", "best.pt"))
    ap.add_argument("--onnx", default=os.path.join(os.path.dirname(__file__), "runs", "best.onnx"))
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.ckpt, a.onnx)
    else:
        compare(a.ckpt, a.onnx, a.n)
