"""PRNet inference on one X-ray -> class-index mask at the ORIGINAL image size.

Reuses segmentation_model/dataset.py preprocessing (letterbox 512 + ITK AHE + z-score) and the same
sliding-window inference as segmentation_model/run_traced.py, then undoes the letterbox.
"""
import os
import random
import sys

SEED = 0  # see segment_probs

# runs/best.pt (prnet-18-a10g) is the 10-class, 1-channel, AHE checkpoint -> class ids = dataset ids
os.environ.setdefault("PRAD_KEEP_CLASSES", "1,2,3,4,5,6,7,8,9")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "segmentation_model"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from monai.inferers import sliding_window_inference  # noqa: E402
from monai.transforms import (Compose, EnsureChannelFirstd, LoadImaged, NormalizeIntensityd,  # noqa: E402
                              Resized, ResizeWithPadOrCropd)
from PIL import Image  # noqa: E402

from dataset import CROP, IN_CHANNELS, NUM_CLASSES, RESIZE, ItkPreprocessd, class_names  # noqa: E402
from model import PRNet  # noqa: E402

CKPT = os.environ.get("ENDO_SEG_CKPT", os.path.join(REPO, "segmentation_model", "runs", "best.pt"))
NAMES = class_names()  # index -> name, e.g. 1 Tooth, 7 Pulp
_tf = Compose([  # = dataset._LOAD + _FINALIZE, image only
    LoadImaged(keys="image", reader="PILReader", image_only=True),
    EnsureChannelFirstd(keys="image"),
    Resized(keys="image", spatial_size=RESIZE, size_mode="longest", mode="bilinear"),
    ItkPreprocessd(keys="image"),
    ResizeWithPadOrCropd(keys="image", spatial_size=(RESIZE, RESIZE)),
    NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
])
_model = None


def _load():
    global _model
    if _model is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = PRNet(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, input_size=CROP)
        m.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=False)["model"])
        _model = m.to(dev).eval()
    return _model


def segment(image_path):
    """-> uint8 HxW mask at the original resolution (0 background, 1..9 dataset classes)."""
    return segment_probs(image_path)[0]


def segment_probs(image_path):
    """-> (mask uint8 HxW, probs uint8 CxHxW = softmax x 255) at the original resolution."""
    w, h = Image.open(image_path).size
    m = _load()
    x = torch.as_tensor(_tf({"image": image_path})["image"])[None].to(next(m.parameters()).device)
    with torch.no_grad():
        # PRNet's channel_shuffle() calls random.shuffle on every forward, even in eval, so the same X-ray gave a
        # different mask each time. Same seed -> same permutation sequence -> same mask. (model.py stays untouched.)
        random.seed(SEED)
        prob = torch.softmax(sliding_window_inference(x, (CROP, CROP), 2, m), 1)[0].cpu().numpy()
    # MONAI's PILReader yields (W, H) arrays, so the output is transposed. Undo letterbox (longest side ->
    # RESIZE, centre-pad), then transpose back to (H, W).
    s = RESIZE / max(h, w)
    cw, ch = round(w * s), round(h * s)
    a, b = (RESIZE - cw) // 2, (RESIZE - ch) // 2
    prob = np.ascontiguousarray(prob[:, a:a + cw, b:b + ch].transpose(0, 2, 1))
    probs = np.stack([np.array(Image.fromarray(p.astype(np.float32)).resize((w, h), Image.BILINEAR)) for p in prob])
    probs = (np.clip(probs, 0, 1) * 255).astype(np.uint8)
    return probs.argmax(0).astype(np.uint8), probs


if __name__ == "__main__":
    import glob
    img = sorted(glob.glob(os.path.join(REPO, "dataset", "image", "*.jpg")))[0]
    mask = segment(img)
    gt = np.array(Image.open(img.replace("image", "label").replace(".jpg", ".png")))
    assert mask.shape == gt.shape, (mask.shape, gt.shape)
    dice = 2 * ((mask == 1) & (gt == 1)).sum() / ((mask == 1).sum() + (gt == 1).sum() + 1e-8)
    print(os.path.basename(img), mask.shape, "classes", sorted(set(np.unique(mask)) - {0}), f"tooth dice {dice:.2f}")
    assert dice > 0.5, dice
    assert (segment(img) == mask).all(), "same image gave a different mask on a second run"  # determinism
    print("deterministic: ok")
