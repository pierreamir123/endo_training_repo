---
date: 2026-11-22
updated: 2026-12-19
type: issue-log
status: open
tags: [issue-log, risk]
project: "[[ENDO X-ray AI]]"
confidence: high
ai-first: true
---

## For future agent
Traps found while reading [[ENDO X-ray AI]] on 2026-11-22. Each comes from the files themselves unless marked otherwise. Two traps were fixed the same day (uncommitted) and are listed under Fixed; verify the rest before acting.

<!-- @generated:start -->
# Known issues and doc drift

## Traps (as of 2026-11-22)
1. **`balanced_splits.ipynb` overwrites `splits.txt` when run to the end** (it keeps a `.bak`). See [[Training runs]] for why changing the split matters.
2. **Older checkpoints do not fit the current defaults.** 10-class grayscale runs, including the current `runs/best.pt`, need `PRAD_KEEP_CLASSES=1,2,3,4,5,6,7,8,9`; `eval.py` now says so instead of crashing. `modal-prnet-100` takes 3 channels, which does not fit `IN_CHANNELS = 1`, yet `predict.ipynb` points at it. (The 3-channel case was read from checkpoint shapes; loading was not attempted.)
3. **Inference is not deterministic.** `channel_shuffle` in [[PRNet]] uses `random.shuffle` in the forward pass. The TorchScript export freezes one permutation (stated in `train.py`).

## Fixed on 2026-11-22 (uncommitted)
- **A smoke run had replaced `runs/best.pt`** with a 0.0273 checkpoint. `--limit` runs now leave the top-level weights alone, `make smoke` writes `runs/smoke/`, `eval.ps1` uses `runs/best.pt`, and the top-level files were restored from `prnet-18-a10g`.
- **`make_splits.py` would have overwritten the balanced split.** It now exits if `splits.txt` exists, and `CLAUDE.md` no longer says to run it.
- Checked by running `make smoke`: top-level weights and `splits.txt` stayed byte-identical.

## Docs that no longer match
| Document | Says | Actually |
|---|---|---|
| `CLAUDE.md` | Not a git repository | It is one |
| `CLAUDE.md` | Best checkpoint logged to W&B as an artifact | No artifact logging in the code |
| `CLAUDE.md` | No mention of grayscale, `PRAD_PREP` or the 5-class default | All three are in `dataset.py` |
| `train.py` docstring | Default batch size 4 | Default is 2 |
| `MODAL.md`, `.env.modal.example` | Default GPU T4 | Code default is A10G |
| `MODAL.md` | Mentions a 21 GB disk cache | `modal_train.py` uses a RAM cache |
| `README.md` | Title only, UTF-16 encoded | No real content |

The vault folder `enNDO_xray_ai/` sits inside the repo and is neither committed nor ignored (as of 2026-11-22).
<!-- @generated:end -->

## Current frontend verification limits (2026-12-19)

- Current UI work is in `cv_agent/`, not the older `endo_agent/` paths described in some 2026-11-22 planning notes. See [[Architecture - Clinician workspace]].
- `npm.cmd --prefix cv_agent/web run build` and `npm.cmd --prefix cv_agent/web test` pass; the Node test command reports 3 passing checks. The production build still reports Cornerstone codec externalization and a large-bundle warning.
- The `cv_agent/tests/test_sessions.py` doctor round-trip test exceeded 30 seconds and was stopped. Do not report the Python session suite as passing.
- The app server on 127.0.0.1:7861 could not be restarted from the sandbox because the port was already bound; sandbox HTTP calls could not reach the backend. The latest findings popup and clinician side tabs are build-verified but not visually checked with a loaded case.
- Endodontist review and full clinical validation are not done.
- Correction to the older note above: the `enNDO_xray_ai/` vault is tracked within this repository in the current branch; do not assume it is untracked.
