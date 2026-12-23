---
date: 2026-11-22
updated: 2026-11-22
type: plan
status: draft
tags: [plan, endo-agent]
project: "[[ENDO X-ray AI]]"
confidence: medium
ai-first: true
---

## For future agent
How the Endo agent will be validated honestly: an extracted-tooth bench study first, then a silent clinical pilot. Includes sample-size arithmetic and the rule that hidden-canal alerts must beat a simple prior. None of this has started; owner of the study is the dentist.

# Validation and Bench Study

## Why a bench study
Hidden canals cannot be labelled from X-rays, so truth must come from outside: **clearing** (demineralise, inject dye, make the tooth transparent) shows the real canals without a scanner (standard technique, textbook knowledge not verified in this session). With micro-CT or CBCT access the truth is 3D, but none is assumed.

## Protocol (draft, dentist to approve)
1. Ethics and consent first, following local rules (assumption).
2. Mount each extracted tooth in a jig with fixed distance; X-ray at 0, 20, 30 and 40 degrees mesial and distal; record angle and direction.
3. Measure external length with calipers.
4. Two readers read the X-rays blind, before clearing.
5. Clear and photograph; record true canal count and shape.
6. Split train/validation/test **by tooth**, never by image.

## Sample sizes
- About 50 multi-canal teeth give roughly +/-10 points around 85% sensitivity (95% interval).
- Lower first premolars are about 15% multi-canal, so about 330 random teeth are needed to find 50 (Egyptian figures in [[02 Dental Background]]). Add upper first premolars to enrich.
- With fewer teeth, report a feasibility study with wide intervals.

## Metrics and targets
| Measure | Target or rule |
|---|---|
| Length versus calipers and apex locator | Mean absolute error 1.0 mm or less; 95% within 2.0 mm (targets, not results) |
| Canal count | Sensitivity and specificity with 95% intervals, grouped by tooth |
| Hidden-canal alert | Recall at a fixed false-alarm rate, plus calibration |
| Value of the alert | If it cannot beat the tooth-type prior, it is not shown as AI evidence |
| Views per tooth | Fewer views with no extra missed canals |

Two months with one dentist supports a prototype and a pilot protocol, **not a clinical accuracy claim**.

```mermaid
flowchart TD
  T["Extracted tooth"] --> J["Fixed jig"]
  J --> X["X-rays at 0, 20, 30, 40 degrees"]
  X --> R["Two blind readers"]
  T --> C["Clearing: true canals"]
  X --> A["Tool output"]
  R --> E["Compare"]
  C --> E
  A --> E
  E --> M["Metrics with intervals"]
```

## Test input and a smoke run (2026-11-22)
Local, git-ignored test files are in `endo_data/test_input/`: the 46 real X-rays rewritten as anonymous DICOM (0.02 mm), six synthetic roots (including a two-view pair), and three negative files (no pixel spacing, not a DICOM, 31 MB). `README.txt` there says which points to click; `RESULTS.md` holds the last run. Through the running container: all 46 real X-rays were read and segmented in 60 s; the real `case_14` premolar gave `supported`, one canal; the synthetic pair gave `supported_two_views`; all negative files were refused or handled as designed. This is a smoke test of the software, **not** validation: no reference truth exists for these images. Finding: a writer that declares 16 bits for 12-bit data made the low-contrast rule fire wrongly; the rule now treats such files as 12-bit (test added).

