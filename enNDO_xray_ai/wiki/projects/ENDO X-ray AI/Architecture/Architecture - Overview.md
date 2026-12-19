---
date: 2026-11-22
updated: 2026-12-19
type: architecture-overview
tags: [architecture-overview, architecture]
project: "[[ENDO X-ray AI]]"
scanned-commit: 8b6db9c
scanned-dirty: true
confidence: high
ai-first: true
---

## For future agent
Architecture overview of [[ENDO X-ray AI]], generated 2026-11-22 from commit 8b6db9c with uncommitted changes. It covers the stack, the data flow and the support folders. Refresh it by re-running /obsidian-architect against this vault.

<!-- @generated:start -->
# Architecture - Overview

Python 3.12 in the conda env `endo`. Core libraries: PyTorch 2.13.0+cu126, MONAI 1.6.0, SimpleITK 2.5.6, PyWavelets 1.9.0, W&B 0.29.0 (pinned in `segmentation_model/requirements-train.txt` as of 2026-11-22). There is one core module, [[Architecture - segmentation_model]]. The scan found no CI and no Dockerfile.

```mermaid
flowchart LR
  DS["dataset/ (image, label)"] --> DP["dataset.py: resize, gray, enhance, remap classes"]
  SP["splits.txt (balanced, by patient)"] --> DP
  DP --> TR["train.py"]
  M["model.py: PRNet + networks/wtconv"] --> TR
  TR --> R["runs/NAME: best.pt, last.pt, metrics.csv, best.ts.pt"]
  TR --> WB["Weights and Biases (metrics)"]
  MO["modal_train.py (cloud GPU)"] --> TR
  R --> EV["eval.py: Dice and IoU table, overlays"]
  R --> RT["run_traced.py: checks TorchScript"]
```

## Flow
1. `balanced_splits.ipynb` wrote `splits.txt`, keeping each patient in one split. See [[PRAD dataset]].
2. `dataset.py` letterboxes to 512, converts to grayscale, applies the `PRAD_PREP` enhancement, remaps classes, and gives random 256 crops for training or the full 512 for evaluation.
3. `train.py` trains [[PRNet]] locally, or on Modal through `modal_train.py`.
4. Validation and `eval.py` use sliding-window inference with a 256 window.
5. The best model is also exported to TorchScript (`best.ts.pt`).

## Support folders
- `data_processssing/` (misspelled on disk, keep it): `explore_dataset.ipynb` and `interactive_viewer.ipynb`.
- Root `Makefile`: `setup`, `smoke`, `train`, `eval`, `explore`.

## Personas (confidence: speculation)
- ML engineer training and comparing segmentation models.
- Dental or endodontic researcher reviewing overlays and per-class scores.
<!-- @generated:end -->

## Current clinician application (2026-12-19)

The model-training map above is only the `segmentation_model/` part of the repository. The current interactive application is `cv_agent/`: FastAPI session/API service plus a React, TypeScript, Vite and Cornerstone single-page workspace. See [[Architecture - Clinician workspace]] for detailed modules, persistence, workflow and verification boundaries.

```mermaid
flowchart LR
  A[Mode chooser] --> B[Case and selected tooth]
  B --> C[Shared Cornerstone viewer]
  C --> D[Analysis: supervisor, agent events and replay]
  D --> E[Findings popup and evidence]
  C --> F[Annotation side tabs]
  F --> G[Marks, masks, canal/root records and diagnosis]
  E --> H[Clinician review]
  G --> H
  H --> I[FastAPI doctor record save/reopen]
```

The frontend build and three frontend checks pass on pushed commit `0f2cf85` (`annotation-mode`). Full Python session tests and the endodontist review have not been completed. This implementation is an engineering prototype, not clinical validation.
