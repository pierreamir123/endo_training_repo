"""Run the TorchScript export (best.ts.pt) - no model.py needed - and check it matches best.pt.

    python segmentation_model/run_traced.py --ts runs/prnet-18-a10g/best.ts.pt --n 3
"""
import argparse
import os

import numpy as np
import torch
from monai.data import Dataset
from monai.inferers import sliding_window_inference
from PIL import Image

from dataset import CROP, class_names, eval_transforms, list_pairs
from eval import overlay


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--ts", required=True, help="TorchScript file (best.ts.pt)")
    p.add_argument("--ckpt", default=None, help="best.pt - if given, compare predictions")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=3)
    return p.parse_args()


def main():
    a = parse()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ts = torch.jit.load(a.ts, map_location=device).eval()  # loads without model.py
    print(f"loaded TorchScript: {a.ts} ({os.path.getsize(a.ts) / 1e6:.0f} MB) on {device}")

    pairs = list_pairs(a.split, a.n)
    ds = Dataset(pairs, eval_transforms)
    out_dir = os.path.join(os.path.dirname(a.ts), "traced_preds")
    os.makedirs(out_dir, exist_ok=True)
    names = class_names()

    ref = None
    if a.ckpt:  # same weights through the normal python model, for comparison
        from model import PRNet
        from dataset import IN_CHANNELS, NUM_CLASSES
        ref = PRNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, input_size=CROP).to(device)
        ref.load_state_dict(torch.load(a.ckpt, map_location=device)["model"])
        ref.eval()

    for i in range(len(ds)):
        s = ds[i]
        x = s["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            pred = sliding_window_inference(x, (CROP, CROP), 1, ts).argmax(1)[0].cpu().numpy()
        gt = s["label"][0].numpy()
        img = s["image"].numpy()  # overlay() handles the z-score -> [0,1] and gray -> RGB

        stem = os.path.basename(pairs[i]["image"])[:-4]
        Image.fromarray(np.hstack([np.array(overlay(img, gt)), np.array(overlay(img, pred))])).save(
            os.path.join(out_dir, f"{stem}_gt_vs_pred.png"))
        present = [names[c] for c in sorted(set(np.unique(pred).tolist()) - {0})]
        line = f"{stem}: predicted {present}"
        if ref is not None:
            with torch.no_grad():
                rp = sliding_window_inference(x, (CROP, CROP), 1, ref).argmax(1)[0].cpu().numpy()
            agree = float((rp == pred).mean())
            line += f" | traced vs checkpoint pixel agreement {agree:.4%}"
        print(line)
    print("overlays (GT | prediction):", out_dir)


if __name__ == "__main__":
    main()
