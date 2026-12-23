---
date: 2026-11-22
updated: 2026-11-22
type: architecture-module
tags: [architecture-module, architecture]
project: "[[ENDO X-ray AI]]"
scanned-commit: 8b6db9c
scanned-dirty: true
confidence: high
ai-first: true
---

## For future agent
File-by-file description of `segmentation_model/`, the only core module of [[ENDO X-ray AI]]. Written 2026-11-22 from commit 8b6db9c plus uncommitted edits to `dataset.py`, `train.py`, `modal_train.py` and `requirements-train.txt`.

<!-- @generated:start -->
# Architecture - segmentation_model

| File | Role |
|---|---|
| `model.py` | Vendored [[PRNet]]; do not refactor |
| `networks/wtconv/` | Vendored `WTConv2d` (wavelet convolution) |
| `dataset.py` | Preprocessing, augmentation, split loading, self-check |
| `train.py` | Training loop, checkpoints, TorchScript export |
| `eval.py` | Per-class Dice/IoU table and overlay PNGs |
| `run_traced.py` | Runs `best.ts.pt`; can compare it with `best.pt` |
| `profile_train.py` | Times preprocessing, cache and GPU steps |
| `modal_train.py` | Modal cloud training; see `MODAL.md` |
| `make_splits.py` | Legacy md5 split rule; refuses to overwrite an existing `splits.txt` |
| `balanced_splits.ipynb` | Source of the current `splits.txt` |
| `check_dataset.ipynb`, `predict.ipynb` | Visual checks of the pipeline and of predictions |
| `upload_to_modal_colab.ipynb` | Uploads the dataset to the Modal Volume from Colab |
| `wbutil.py` | Loads `.env`, starts W&B |

## dataset.py
- Resize longest side to 512, then pad. Grayscale is the channel mean.
- `PRAD_PREP`: `none`, `ahe` (default, ITK adaptive histogram equalization, radius 6) or `enhance` (anisotropic diffusion, 50/50 CLAHE blend, unsharp mask). Uncommitted as of 2026-11-22.
- `PRAD_KEEP_CLASSES` defaults to `1,2,3,6,7`; dropped classes become background, so `NUM_CLASSES` is 6 by default.
- `PRAD_DATA_ROOT` moves the dataset location (used on Modal).
- `PREP_VERSION` names the cache folder, so a changed setting does not reuse old arrays. It must be bumped by hand if the code of the deterministic stage changes.
- Training augmentation: 256 crop, flip, 90-degree rotation, small affine, noise, intensity and contrast. Then per-image z-score over non-zero pixels.

## train.py
- `DiceFocalLoss`, AdamW (lr 2e-4, weight decay 1e-4), half-epoch warmup then cosine, early stop after 15 stale epochs, batch size 2.
- Mixed precision is bf16 where supported natively, otherwise fp16 with GradScaler. The loss is always fp32.
- Stability guards: non-finite batches are skipped, gradients are clipped at 1.0, and PRNet gain parameters are clamped to +/-4. An epoch with more than half its batches skipped aborts the run.
- Runs also copy their weights to `runs/best.pt` and `runs/last.pt`, except `--limit` runs.

## modal_train.py
- Code default GPU is A10G, with 6 CPU, 12 GiB and a RAM cache. Volumes are `prad-data` and `prad-runs`; the runs Volume is committed every 3 minutes.
- `splits.txt` ships with the code and must not be regenerated there.
<!-- @generated:end -->
