---
date: 2026-11-22
updated: 2026-12-19
type: plan
status: draft
tags: [plan, endo-agent]
project: "[[ENDO X-ray AI]]"
confidence: medium
ai-first: true
---

## For future agent
Entry point for the Endo agent plan written 2026-11-22: a clinic decision-support web tool that reads periapical X-rays, built around the existing PRNet segmentation plus classical computer vision. Read this first, then the numbered notes in order. Everything is design plus measured prototypes; nothing here is clinically validated.

# Start Here

## What we are building
A web tool for a dentist. Input is a **periapical X-ray only**. Output, per root: how many canals are *visible*, which canal-shape candidates fit, an estimated length in mm, hidden-canal warning signs, and a text-only suggestion about whether another view may help. It is decision support, not a diagnosis.

## Decisions already made (from the owner, 2026-11-22)
| Topic | Decision |
|---|---|
| Clinic input | Periapical X-rays only. No CBCT in the plan |
| Segmentation | PRNet is not enough alone; classical computer vision is added (see [[05 Analysis Pipeline]]) |
| Language model in the clinic | **None.** Reports come from templates |
| Gemini | Development and demos only, never patient data (its terms bar clinical use) |
| Delivery | Local web app, Docker-ready, on an RTX 4050 6 GB |
| First teeth | Premolars, using lower molars for early tuning |
| Team and time | One dentist, 2-3 months |
| Ground truth later | Dentist outcome log, extracted teeth (number unknown), expert reading |

## Reading order
1. [[01 Vision and Scope]]
2. [[02 Dental Background]]
3. [[03 Data Audit]]
4. [[04 Segmentation Plan]]
5. [[05 Analysis Pipeline]]
6. [[06 Agent Design]]
7. [[07 Web and Deployment]]
8. [[08 Validation and Bench Study]]
9. [[09 Roadmap]]
10. [[10 Risks and Open Questions]]

Canvases (open in Obsidian): `Architecture.canvas`, `Roadmap.canvas`, `Decision Flow.canvas`.

```mermaid
flowchart LR
  A["Periapical X-ray (DICOM)"] --> B["De-identify and check spacing"]
  B --> C["Quality gate"]
  C --> D["PRNet: where are tooth and pulp"]
  D --> E["Dentist confirms tooth and 3 points"]
  E --> F["Classical CV: what do the pixels show"]
  F --> G["Evidence level, risk signs, length"]
  G --> H["Dentist accepts and logs outcome"]
  H --> I["Template report"]
```

Related: [[ENDO X-ray AI]], [[Architecture - Overview]], [[Training runs]].

## Build status (2026-11-22)
The software in WP0-WP12 exists in `endo_agent/` and passes 43 local tests; see [[09 Roadmap]] for the table and [[05 Analysis Pipeline]] for the limits found. Container image built and tested. Not done: segmentation training, bench study, risk calibration, pilot. The tool is **not validated**.

## Current `cv_agent/` workspace status (2026-12-19)

The current interactive app has since evolved in the separate `cv_agent/` tree. Its React/Vite + Cornerstone client has shared Analysis/Annotation modes, a grouped canvas tool rail, a clinician record side-tab menu, an animated findings popup, and FastAPI-backed case/doctor records. See [[Architecture - Clinician workspace]] and [[07 Web and Deployment]] for the as-built map. On pushed `annotation-mode` commit `0f2cf85`, the frontend build and three frontend checks pass. The Python session suite and full live save/reopen workflow are not verified, and the work is not clinically validated.
