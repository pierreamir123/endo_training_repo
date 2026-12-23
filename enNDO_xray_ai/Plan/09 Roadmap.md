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
Work packages, gates and an indicative 12-week schedule for the Endo agent starting 2026-11-23. WP0-WP12 are software and documents the assistant can do now; training, bench study, calibrated risk model and pilot are later and need separate approval.

# Roadmap

| WP | Deliverable | Gate | Owner |
|---|---|---|---|
| 0 | Baseline and pinned installs | Existing package versions unchanged | Tool |
| 1 | Data protected in .gitignore | No data file tracked | Tool |
| 2 | These documents and canvases | Links, canvas and health checks pass | Tool |
| 3 | De-identify and annotation import | No patient value in any output | Tool |
| 4-5 | Segmentation wrapper and length | Matches earlier predictions, synthetic length exact | Tool |
| 6-6b | Canal evidence and classical CV | Synthetic benchmark reproduced; bone-strip control 0 of 87 supported | Tool |
| 7 | Risk and suggestion tables | Table tests pass | Tool |
| 8-9 | Graph and reports | Pause and resume survive restart | Tool |
| 10 | Web app | Full flow in browser | Tool |
| 11 | Containers | Compose config passes (build if daemon is up) | Tool |
| 12 | Full test and 46-image run | Hashes of weights and split unchanged | Tool |
| Later | Segmentation training | Separate approval | Tool |
| Later | Bench study | Ethics approval | Dentist |
| Later | Calibrated risk model | Enough teeth | Both |
| Later | Silent pilot | Ethics approval | Dentist |

```mermaid
gantt
  title Endo agent, indicative
  dateFormat YYYY-MM-DD
  section Software
  WP0-2 baseline, data, docs      :a1, 2026-11-23, 7d
  WP3-9 pipeline and agent        :a2, after a1, 14d
  WP10-12 web, containers, tests  :a3, after a2, 7d
  section Models
  Segmentation training           :b1, 2026-12-07, 21d
  section Clinic
  Bench study                     :c1, 2026-12-07, 49d
  Risk model                      :c2, 2027-01-18, 21d
  Silent pilot                    :c3, 2027-02-01, 21d
```

## Status (2026-11-22)
| WP | Result |
|---|---|
| 0-1 | Done. Pinned installs added; only `certifi` (a transitive package) was upgraded. Data file types are git-ignored |
| 2 | Done. 11 notes and 3 canvases; 13 Mermaid diagrams parse and render in the browser pane |
| 3 | Done. 44 records, 34 same-image pairs, 26 suspected defaults; spacing guard added after a default of 1 mm per pixel was found |
| 4-5 | Done |
| 6-6b | Done. Synthetic benchmark reproduced; bone-strip control 0 of 87 supported |
| 7 | Done, with the vanishing-canal limit pinned |
| 8-9 | Done |
| 10 | Done, including the browser check. UI rebuilt in React + Vite with a teeth chart widget (see [[07 Web and Deployment]]) |
| 11 | Done. Image built (11 GB) and the running stack tested: login, full flow, GPU, no internet from `api`, restart persistence |
| 12 | 43 of 43 tests pass; 46 images processed; baseline hashes unchanged |
Nothing was committed. No model was trained. Gemini was not called.
