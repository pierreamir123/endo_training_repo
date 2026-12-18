---
date: 2026-11-22
updated: 2026-11-22
type: experiment-log
tags: [experiment-log, training]
project: "[[ENDO X-ray AI]]"
confidence: high
ai-first: true
---

## For future agent
Checkpoints and scores found locally in `segmentation_model/runs/` on 2026-11-22 for [[ENDO X-ray AI]]. Scores come from each run's `metrics.csv` and checkpoint metadata. Runs stored only on Modal or W&B are not covered.

<!-- @generated:start -->
# Training runs

Validation Dice is the mean over foreground classes. Table as of 2026-11-22.

| Run folder | Input | Outputs | Epochs | Best val Dice | Best epoch | Weights dated |
|---|---|---|---|---|---|---|
| `modal-prnet-100` (run name `prnet-100`) | 3-channel | 10 | 100 | 0.5635 | 88 | 2026-09-22 01:48 |
| `prnet-gray-10` | 1-channel | 10 | 1 | 0.2216 | 1 | 2026-09-22 02:51 |
| `prnet-18-a10g` | 1-channel | 10 | 18 | 0.5250 | 18 | 2026-09-23 01:16 |
| `prnet-20261005-030712` | 1-channel | 6 | 1 | 0.0273 | 1 | 2026-10-05 03:09 |

`prnet-18-a10g-100` has no weights or metrics, only an overlays folder. Times are local file dates (UTC+3), which can be the download time rather than the end of training.

## Do not compare these directly
- **Splits differ.** The balanced split was written 2026-09-22 03:11. `modal-prnet-100` and `prnet-gray-10` predate it, and their optimizer step counts match the md5 split's 4092 training images (1023 steps per epoch at batch 4, and 2046 at batch 2). `prnet-18-a10g` did 500 steps per epoch, matching the balanced split's 3998 at batch 8 (confidence: high; batch sizes 4 and 8 are inferred).
- **The md5 split overlaps the current test set.** 423 of the 501 current test images (84%) and 408 of the 501 current val images were training images under the md5 split. A `modal-prnet-100` score on the current test split would therefore be inflated.
- **Class sets differ.** A 10-class mean includes very rare classes such as Implant (20 images); a 5-class mean does not. Compare per class instead.
- `prnet-18-a10g` was still rising slightly at its last epoch (0.5232 to 0.5250), when the cosine learning rate reached zero.

## Other numbers
- `predict.ipynb` holds a saved output for `modal-prnet-100`: mean Dice 0.7985 over **6** test images. Too few images to be a test score, and the split it used is not recorded.
- `prnet-20261005-030712` took 6 optimizer steps, which matches `make smoke` (12 images, batch 2). `runs/smoke/` holds the 2026-11-22 smoke run (val Dice 0.0908).
- Local W&B folders from 2026-08-31, 2026-09-07 and 2026-09-22 were only skimmed; the summaries read were 1-epoch or aborted runs.
- No full test-split result was found locally. An 8-image check of `prnet-18-a10g` on 2026-11-22 only confirmed that it loads and evaluates.
- As of 2026-11-22 `runs/{best,last,best.ts}.pt` are copies of `prnet-18-a10g`, the latest real run on the balanced split.

Setup details: [[Architecture - segmentation_model]]. Class counts: [[PRAD dataset]].
<!-- @generated:end -->
