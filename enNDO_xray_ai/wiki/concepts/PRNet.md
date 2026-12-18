---
date: 2026-11-22
updated: 2026-11-22
type: concept
tags: [concept, model, segmentation]
related-projects: ["[[ENDO X-ray AI]]"]
confidence: high
ai-first: true
---

## For future agent
Reference for PRNet, the segmentation network vendored in `segmentation_model/model.py` of [[ENDO X-ray AI]]. Written 2026-11-22 from the code; the PRAD paper was not read. Upstream named by the project: https://github.com/nkicsl/PRAD

<!-- @generated:start -->
# PRNet

A U-Net-shaped network, about 41.2 million parameters in the local checkpoints, trained here on the [[PRAD dataset]].

- **Stem:** 1x1 then 3x3 convolution, 64 channels.
- **Encoder:** four stages (64 to 128, 256, 512 and 1024 channels). Each mixes ordinary 3x3 and 5x5 convolutions with `WTConv2d` wavelet convolutions (vendored from BGU-CS-VIL/WTConv).
- **Skips:** `MWCA_new`. Its wavelet branch is commented out, so it only runs `MCA`.
- **Decoder:** four upsampling stages and a two-layer segmentation head.

## Constraints
- **Input must be exactly 256x256.** `conv_para` and `wtconv_para` are learned per pixel, so their size is fixed. Larger images use sliding-window inference.
- Those gains start at 1.0 with no normalisation after them, so they can drift and overflow fp16. `train.py` adds a warmup and clamps them to +/-4.
- `channel_shuffle` is random on each forward pass, including at inference. See [[Known issues and doc drift]].

`model.py` is vendored with the `thop` import and broken `__main__` removed. Scores: [[Training runs]]. Use in code: [[Architecture - segmentation_model]].
<!-- @generated:end -->
