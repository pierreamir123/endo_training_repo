---
date: 2026-11-22
updated: 2026-12-19
type: project
status: active
tags: [project, dental, segmentation, deep-learning]
repo: C:/Users/pierre bassily/projects/ENDO_xray_ai
related-people: []
related-projects: []
confidence: high
ai-first: true
---

## For future agent
Hub note for the ENDO X-ray AI project, written 2026-11-22 from the repo at commit 8b6db9c plus uncommitted changes. It says what the project is, where work stands, and what to read next. Scores and branch state are as of 2026-11-22; re-check git and `runs/` before relying on them.

<!-- @generated:start -->
# ENDO X-ray AI

Semantic segmentation of periapical (intraoral) dental X-rays. A [[PRNet]] model is trained on the [[PRAD dataset]] (5000 image/mask pairs) and evaluated with per-class Dice and IoU. The git remote is `pierreamir123/endo_training_repo` on GitHub.

## Where it stands (as of 2026-11-22)
- Current branch `new-preprocess-approch` is at `8b6db9c` (2026-10-05), 14 commits ahead of `main` and at the same commit as `grayscale-itk`.
- Uncommitted on that branch: a switchable preprocessing step (`PRAD_PREP=none|ahe|enhance`), W&B validation overlays, a `--weight-decay` flag and `opencv-python-headless==5.0.0.93`. Details in [[Architecture - Key decisions]].
- The code trains 5 foreground classes by default (Tooth, Alveolar Bone, Root Canal Filling, Dental Fillings, Pulp) on 1-channel grayscale input.
- **No full training run for that 5-class setup was found locally.** The only 6-output checkpoints are 1-epoch smoke runs (val Dice 0.0273 and 0.0908). See [[Training runs]].
- `python segmentation_model/dataset.py` passed in all three `PRAD_PREP` modes on 2026-11-22. `make smoke` also passed that day. No full training or full test-split evaluation was run.
- Fixed on 2026-11-22, uncommitted: smoke runs no longer replace `runs/best.pt`, and `make_splits.py` no longer overwrites the split. See [[Known issues and doc drift]].

## Read next
- [[Architecture - Overview]]: how the parts fit together
- [[Architecture - Clinician workspace]]: current `cv_agent/` React/FastAPI runtime, canvas, annotation tabs, popup, records and verification limits
- [[Architecture - segmentation_model]]: the training package, file by file
- [[Architecture - Key decisions]]: what was decided and when
- [[Training runs]]: checkpoints, scores, and which ones can be compared
- [[Known issues and doc drift]]: traps to know before running anything

## Candidate next steps (confidence: speculation)
- Run the `none` / `ahe` / `enhance` comparison the uncommitted code was written for, on the 5-class setup.
- Work through what is still open in [[Known issues and doc drift]].
<!-- @generated:end -->

## Current application status (2026-12-19)

The active engineering branch is `annotation-mode`, synced to `origin/annotation-mode` through commit `0f2cf85`. The current clinician-facing app lives in `cv_agent/`; the older `endo_agent/` and its planned LangGraph workflow in the numbered Plan notes describe a separate implementation lineage. Do not use those older paths as the current UI source of truth.

- The React/Vite frontend now has Analysis and Annotation modes sharing one Cornerstone canvas, grouped tools/shortcuts, a derived workflow stack, and a clinician record panel organized as side tabs (Tools, Segmentation, Canals, Roots, Diagnosis).
- Findings open in an animated canvas popup with SVG controls; choosing a finding focuses the corresponding viewer region. Annotation record metadata is merged by Cornerstone UID and retained with geometry.
- Build and three frontend checks pass. Python session tests and the complete annotation/save browser workflow remain unverified; endodontist review and clinical validation are outstanding.
- Read [[Architecture - Clinician workspace]] for module ownership, state/data flow, SVG/animation behavior, API persistence, a Mermaid diagram, current test results, and known limits.

The vault files are committed in the repository. The installer, ticket PDFs and annotation walkthrough video in the working tree are unrelated untracked files; they were not included in the recent commits.

## Plan
Planning documents for the clinic decision-support tool are in [[00 Start Here]] (folder `Plan/`, written 2026-11-22). Status of the build is tracked there, not in this note.
