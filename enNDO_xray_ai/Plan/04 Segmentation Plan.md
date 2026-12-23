---
date: 2026-11-22
updated: 2026-11-22
type: plan
status: draft
tags: [plan, endo-agent]
project: "[[ENDO X-ray AI]]"
confidence: high
ai-first: true
---

## For future agent
State and gaps of the PRNet segmentation that is stage one of the Endo agent, plus the planned (not started) improvements. Observations come from looking at overview images of 46 unlabeled X-rays, not from scores. Written 2026-11-22.

# Segmentation Plan

## Where it stands
The model used is `runs/best.pt`, run `prnet-18-a10g`: 10 classes, 1-channel input, 256x256 window, validation Dice 0.525 on the balanced split ([[Training runs]]). A published summary reports about 0.84 mean Dice for PRNet on PRAD with 9 classes and a different split (secondary source, https://arxiv.org/abs/2504.07760, not checked against the full paper), so the local model is well below the paper.

## Observed failures on the 46 X-rays (visual only, no labels)
- An implant was not found as an implant (case 19).
- A white cone-cut region was labelled crown (case 30).
- The jaw border was labelled tooth (cases 37, 45, 46).
- Hard vertical seams in bone predictions (cases 3, 5, 6), probably from tiled inference.
- Over-labelled bone on dark or blurry images.

## Why segmentation alone is not enough
By arithmetic (as of 2026-11-22, for 1200-1650 pixel images shrunk to 512 pixels), a 0.1-0.5 mm canal spans 1.6-8 pixels; at the native 0.02 mm spacing it spans 5-25 pixels. Canal evidence therefore uses the **native** image and classical computer vision ([[05 Analysis Pipeline]]). PRNet supplies only where the tooth and pulp are.

## Cheap fixes inside the app (planned, WP4 and WP6b)
- Overlap 0.5 with Gaussian blending to reduce seams.
- Repeatable inference (fixed random seed, because PRNet shuffles channels at inference).
- Film-edge and cone-cut masks set to background; implants or orthodontic devices raise a warning.

## Training work (NOT STARTED, needs separate approval)
1. Full 5-class run with the `PRAD_PREP` none/ahe/enhance comparison.
2. Second stage at native resolution around the tooth.
3. Evaluation only on the fixed test split, reported once.

```mermaid
flowchart LR
  N["Native image 0.02 mm"] --> R["Resize to 512 + pad"]
  R --> P["PRNet tiles 256, overlap 0.5"]
  P --> M["Class mask at native size"]
  M --> W["Where: tooth and pulp"]
  N --> CV["Classical CV on native pixels"]
  W --> CV
```
