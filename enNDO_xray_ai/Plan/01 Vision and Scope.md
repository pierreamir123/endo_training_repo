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
Defines the goal, outputs, users and limits of the Endo agent. The key limit: canals that are not visible on an X-ray cannot be counted from it, so the tool reports evidence and risk, never proof. Written 2026-11-22.

# Vision and Scope

## Goal
Help a dentist decide, from the X-rays already taken, what the root canal system probably looks like and whether another X-ray is worth taking, so fewer repeat X-rays are needed and radiation dose falls.

## Version 1 outputs (per root)
1. **Visible canal count** with an evidence level (supported, weak, none).
2. **Shape candidates** as a coronal-to-apical sequence such as 1, 2-1, 1-2-1, mapped to Vertucci and Ahmed names ([[02 Dental Background]]).
3. **Length estimate in mm** with a range, always "confirm with apex locator".
4. **Hidden-canal warning signs** and a risk word: `visible_multiple`, `raised` or `cant_tell`. There is no "low".
5. **Next-view suggestion** as plain text, never blocking.

## Users
- Dentist or endodontist (decides and confirms every step)
- Assistant who uploads images
- Researcher (you) who reviews cases and outcome logs

## Out of scope for version 1
Diagnosis, treatment planning, CBCT input, automatic buccal/lingual calls, a clinic chat assistant, any model training, regulatory submission.

## The central limit
A canal that is not visible cannot be labelled from that X-ray. Against micro-CT on 114 extracted premolars, human readers matched the true canal type 55% of the time on periapicals and 89% on CBCT (https://pubmed.ncbi.nlm.nih.gov/28527842/, from source abstract, as of 2026-11). So the tool never says "no hidden canal"; a single visible canal never lowers the risk.

## How success is measured
Primary: X-rays per tooth needed without missing extra canals, measured in the bench study and pilot ([[08 Validation and Bench Study]]). Dose saving is claimed only after that is measured.

```mermaid
flowchart LR
  U["Dentist"] -->|uploads DICOM| T["Endo tool"]
  T -->|overlay, evidence, length, risk| U
  U -->|confirms points and findings| T
  T -->|outcome log| R["Researcher"]
  R -->|calibration, validation| T
```
