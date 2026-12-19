---
date: 2026-11-22
updated: 2026-12-19
type: adr
tags: [adr, decision]
decision: "Log of the main technical decisions in ENDO X-ray AI"
status: accepted
related-projects: ["[[ENDO X-ray AI]]"]
confidence: high
ai-first: true
---

## For future agent
Decision log for [[ENDO X-ray AI]], reconstructed 2026-11-22 from git history and code comments. Reasons marked (stated) come from a comment, notebook or commit message; the rest are marked speculation. The automatic commit miner found only one candidate, so most entries came from reading the code.

<!-- @generated:start -->
# Architecture - Key decisions

## 2026-08-31: Letterbox to 512 instead of squashing to a square
Commit `a5ac653`. The dataset mixes 1200x1600 and 1600x1200; the commit replaced a square squish with resize plus padding (stated).

## 2026-08-31: Stop logging gradients to W&B
Commit `e404f2c` ("remove log gradient"). Reason not recorded; probably log size or speed (confidence: speculation).

## 2026-09-07: Train on Modal as well as locally
Commit `13863cf`. Data is pulled once into a Volume (stated). The 6 GB local GPU probably drove this (confidence: speculation).

## 2026-09-22: Guard against non-finite losses
Commit `7634a6a`. Bad batches are skipped, and the loss runs in fp32 to avoid overflow on T4 GPUs (stated). [[PRNet]] gain parameters are unbounded, hence the warmup and clamp (stated in `train.py`).

## 2026-09-22: Replace the md5 split with a balanced patient-level split
Committed in `0027eb6`. The greedy split in `balanced_splits.ipynb` targets 80/10/10 for every class (stated). It changed which images are test images; consequences in [[Training runs]].

## 2026-09-22 to 2026-09-23: Grayscale input with ITK equalization
1-channel input was in place by `0027eb6`. The AHE radius in commits went 50 (`0027eb6`), 20 (`683a9e5`), then 6 at 512 px (`fb319e0`). Equalization runs after the resize because it costs about 2.5 CPU-s per image at native size and 0.6 s at 512 (stated).

## By 2026-11-22: RAM cache only on Modal
A disk cache on the Volume read about 4 files/s, slower than recomputing, and a stopped run left truncated files (stated in `modal_train.py`).

## 2026-10-05: Train 5 foreground classes
Commit `8b6db9c`. Denture Crown, Implant, Orthodontic Devices and Apical Periodontitis become background: each is in under 14% of images and scored at most 0.49 Dice in the 10-class run (stated). `PRAD_KEEP_CLASSES` restores all classes.

## Uncommitted as of 2026-11-22: Switchable preprocessing
`PRAD_PREP=none|ahe|enhance` for an A/B comparison. `enhance` is described as "after TV-CLAHE for endodontic radiographs, PMC12347500" (stated in the code; the paper was not checked). It skips flat-field correction and uses half-strength equalization to keep metal bright (stated).
<!-- @generated:end -->

## 2026-12-19: Keep Analysis and Annotation on one shared Cornerstone viewer

The current `cv_agent/` workspace changes inspectors in place so the same case and camera survive mode switches. Annotation tools and shortcuts share a registry; findings are an overlay popup on that canvas; clinician tasks are grouped in side tabs. This decision is implemented in React rather than the older `endo_agent/` design described in [[07 Web and Deployment]]. Details and remaining verification are in [[Architecture - Clinician workspace]].

## 2026-12-19: Persist annotation metadata alongside Cornerstone geometry

Image annotation records are reconciled by Cornerstone annotation UID. The frontend retains stable UI record ID, label, source, tooth/root/canal association, visibility and review state while replacing geometry from live Cornerstone events. The backend's `list[dict]` storage preserves those extra fields without a destructive schema migration. See `cv_agent/web/src/api.ts` and [[Architecture - Clinician workspace]].
