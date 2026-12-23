"""PRAD dataset -> MONAI dict pipeline for PRNet (fixed 256x256 input).

PRAD = Periapical Radiograph Analysis Dataset: intraoral close-ups of 2-4 teeth
(NOT panoramic). Images are 1600x1200 / 1200x1600 RGB jpg - the dataset mixes both
sensor orientations (64% portrait, 36% landscape). Masks are palette-indexed png
(2D class index array, 0=bg, 1-9). We letterbox each image to 512x512 (longest side
to 512, then pad - keeps aspect ratio) and train on random 256 crops; eval runs
sliding-window (256) over the 512 image (see train.py / eval.py).
"""
import os

import cv2
import numpy as np
import SimpleITK as sitk
import torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, ScaleIntensityd, Resized,
    ResizeWithPadOrCropd, RandSpatialCropd, RandFlipd, RandRotate90d, RandAffined,
    RandGaussianNoised, RandScaleIntensityd, RandAdjustContrastd, Lambdad,
    CastToTyped, EnsureTyped, MapTransform, MapLabelValued, NormalizeIntensityd,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("PRAD_DATA_ROOT", os.path.join(ROOT, "dataset"))  # ponytail: env override for Modal volume
IMG_DIR = os.path.join(DATA_ROOT, "image")
LBL_DIR = os.path.join(DATA_ROOT, "label")
# Train only the well-populated classes; the rest become background. Dropped here are
# Denture Crown (577 imgs), Apical Periodontitis (670), Implant (20), Orthodontic Devices (39)
# - each in <14% of images, and each scored <=0.49 Dice (IM 0.0, OD absent) in the 10-class run.
# PRAD_KEEP_CLASSES="1,2,3,4,5,6,7,8,9" restores all 10 classes (to eval an older checkpoint).
KEEP_CLASSES = [int(c) for c in os.environ.get("PRAD_KEEP_CLASSES", "1,2,3,6,7").split(",")]
NUM_CLASSES = len(KEEP_CLASSES) + 1  # + background
RESIZE = 512
CROP = 256  # PRNet input_size is fixed at this
IN_CHANNELS = 1  # grayscale


def class_names():
    names = {0: "background"}
    with open(os.path.join(DATA_ROOT, "label distribution.txt")) as f:
        for line in f:
            line = line.strip()
            if line:
                i, n = line.split(" ", 1)
                names[int(i)] = n
    return ["background"] + [names[c] for c in KEEP_CLASSES]


SPLITS = os.path.join(os.path.dirname(__file__), "splits.txt")


def list_pairs(which="train", limit=None):
    """which in {'train','val','test','all'}. Returns list of {'image','label'} dicts.

    Split assignment comes from splits.txt (patient-level, no leakage), written by
    balanced_splits.ipynb and committed - do not regenerate."""
    stems = sorted(p[:-4] for p in os.listdir(IMG_DIR) if p.endswith(".jpg"))
    if which != "all":
        if not os.path.exists(SPLITS):
            raise FileNotFoundError(
                f"{SPLITS} missing - restore it: git checkout segmentation_model/splits.txt")
        keep = {ln.split()[0] for ln in open(SPLITS).read().splitlines()
                if ln.strip() and ln.split()[1] == which}
        stems = [s for s in stems if s in keep]
    if limit:
        stems = stems[:limit]
    pairs = []
    for s in stems:
        lbl = os.path.join(LBL_DIR, s + ".png")
        assert os.path.exists(lbl), f"missing mask for {s}"
        pairs.append({"image": os.path.join(IMG_DIR, s + ".jpg"), "label": lbl})
    return pairs


def _clip01(x):  # module-level (Lambdad lambdas don't pickle for Windows DataLoader workers)
    return x.clip(0.0, 1.0)


AHE_RADIUS = 6  # ~20 px at native 1600 res, scaled to RESIZE
# Intensity enhancement, picked for an A/B ablation (PRAD_PREP=none|ahe|enhance):
#   none    - gray + rescale only (closest to the PRAD paper, which uses no enhancement)
#   ahe     - ITK AHE, radius AHE_RADIUS (previous default)
#   enhance - anisotropic-diffusion denoise -> CLAHE blended 50/50 with the denoised image -> unsharp
#             mask (after TV-CLAHE for endodontic radiographs, PMC12347500). No flat-field step and
#             only half AHE: both flatten metal (RCF/fillings) toward tooth gray, and that brightness
#             is the main cue for those classes.
PREP = os.environ.get("PRAD_PREP", "ahe")
assert PREP in ("none", "ahe", "enhance"), PREP
# Bump when the deterministic stage (_LOAD) changes: on-disk caches are keyed by it.
PREP_VERSION = f"gray-{RESIZE}-{PREP if PREP != 'ahe' else f'ahe{AHE_RADIUS}'}-cls{''.join(map(str, KEEP_CLASSES))}"


def _enhance(im):
    """sitk float image in [0,1] -> enhanced, in [0,1]."""
    im = sitk.CurvatureAnisotropicDiffusion(im, timeStep=0.0625, conductanceParameter=1.0,
                                            numberOfIterations=5)     # edge-preserving denoise
    # tiled CLAHE (clip 2, 8x8 - the periapical literature default) via OpenCV: ~5 ms vs ~480 ms
    # for ITK AHE at radius 32 (ITK's sliding window scales with radius^2)
    x = sitk.GetArrayFromImage(sitk.RescaleIntensity(im, 0.0, 65535.0)).astype(np.uint16)
    x = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(x)
    ahe = sitk.GetImageFromArray(x.astype(np.float32) / 65535.0)
    ahe.CopyInformation(im)
    im = 0.5 * sitk.RescaleIntensity(im, 0.0, 1.0) + 0.5 * ahe        # local contrast, keeps metal bright
    return sitk.UnsharpMask(im, sigmas=[1.0, 1.0], amount=0.5)        # crisp canal / PDL edges


class ItkPreprocessd(MapTransform):
    """RGB(-as-gray) jpg -> 1-channel grayscale, then the PREP intensity enhancement.

    Runs AFTER the resize, before padding: ITK AHE is ~2.5 CPU-s/img at native res vs
    ~0.6 s at 512 (and pad zeros stay out of its histograms). Deterministic, so the
    caches store its output. Module-level class -> picklable for workers."""

    def __init__(self, keys, radius=AHE_RADIUS):
        super().__init__(keys)
        self.radius = radius

    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            x = np.asarray(d[k], dtype=np.float32).mean(axis=0)          # CHW -> HW gray
            im = sitk.RescaleIntensity(sitk.GetImageFromArray(x), 0.0, 1.0)
            if PREP == "ahe":
                im = sitk.AdaptiveHistogramEqualization(im, radius=[self.radius] * 2, alpha=0.5, beta=0.5)
            elif PREP == "enhance":
                im = _enhance(im)
            im = sitk.RescaleIntensity(im, 0.0, 1.0)
            d[k] = sitk.GetArrayFromImage(im)[None]                       # -> 1HW
        return d


_LOAD = [
    LoadImaged(keys=["image", "label"], reader="PILReader", image_only=True),
    EnsureChannelFirstd(keys="image"),                       # HWC -> CHW
    EnsureChannelFirstd(keys="label", channel_dim="no_channel"),  # HW -> 1HW
    # keep aspect ratio (dataset mixes 1600x1200 and 1200x1600): longest side -> RESIZE, then pad
    Resized(keys=["image", "label"], spatial_size=RESIZE, size_mode="longest",
            mode=("bilinear", "nearest")),
    ItkPreprocessd(keys="image"),                            # grayscale + ITK AHE, in [0, 1]
    # 0-9 dataset labels -> 0-5: kept classes renumbered in KEEP_CLASSES order, dropped ones -> background
    MapLabelValued(keys="label", orig_labels=list(range(10)),
                   target_labels=[KEEP_CLASSES.index(c) + 1 if c in KEEP_CLASSES else 0 for c in range(10)]),
    ResizeWithPadOrCropd(keys=["image", "label"], spatial_size=(RESIZE, RESIZE)),  # pads with 0 (bg)
]
_FINALIZE = [
    # z-score per image over non-pad pixels (letterbox zeros stay 0)
    NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
    CastToTyped(keys="label", dtype=torch.long),
    EnsureTyped(keys=["image", "label"]),
]

_AUG = [
    RandSpatialCropd(keys=["image", "label"], roi_size=(CROP, CROP), random_size=False),
    RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.5),
    RandRotate90d(keys=["image", "label"], prob=0.3),  # dataset has both sensor orientations
    RandAffined(keys=["image", "label"], prob=0.5, rotate_range=0.17,
                scale_range=(0.1, 0.1), mode=("bilinear", "nearest"),
                padding_mode="zeros"),
    RandGaussianNoised(keys="image", prob=0.2, std=0.05),
    RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
    RandAdjustContrastd(keys="image", prob=0.3, gamma=(0.7, 1.5)),
    Lambdad(keys="image", func=_clip01),  # intensity augs can exceed [0, 1]
]

train_transforms = Compose(_LOAD + _AUG + _FINALIZE)
eval_transforms = Compose(_LOAD + _FINALIZE)
# split stages: deterministic prefix (cacheable once, e.g. on disk) + what runs after it
load_transforms = Compose(_LOAD)
train_post = Compose(_AUG + _FINALIZE)
eval_post = Compose(_FINALIZE)


if __name__ == "__main__":
    for w in ("train", "val", "test"):
        print(f"{w:5s}: {len(list_pairs(w))}")
    pair = list_pairs("train", limit=1)[0]
    ev = eval_transforms(dict(pair))
    assert tuple(ev["image"].shape) == (IN_CHANNELS, RESIZE, RESIZE), ev["image"].shape
    assert tuple(ev["label"].shape) == (1, RESIZE, RESIZE), ev["label"].shape
    assert torch.isfinite(torch.as_tensor(ev["image"])).all(), PREP
    print("prep", PREP_VERSION)

    mins = []
    for _ in range(20):  # augs are stochastic - check the clip holds across draws
        sample = train_transforms(dict(pair))
        img, lbl = sample["image"], sample["label"]
        mins.append(float(img.min()))
        assert tuple(img.shape) == (IN_CHANNELS, CROP, CROP)
        assert tuple(lbl.shape) == (1, CROP, CROP)
        assert abs(float(img[img != 0].mean())) < 0.2 and 0.8 < float(img[img != 0].std()) < 1.2,             (float(img.mean()), float(img.std()))  # z-score normalised
        assert lbl.min() >= 0 and lbl.max() < NUM_CLASSES
    print("image", tuple(img.shape), img.dtype, "min over 20 draws", round(min(mins), 4))
    print("label", tuple(lbl.shape), lbl.dtype, "classes", sorted(set(lbl.unique().tolist())))
    print("ok")
