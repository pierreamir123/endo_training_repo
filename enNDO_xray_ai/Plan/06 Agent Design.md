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
Design of the LangGraph workflow, its two human-confirmation pauses, the state it keeps, and the guard that keeps patient data away from Gemini. Planned design as of 2026-11-22; the as-built status is added when implementation finishes.

# Agent Design

## Shape
A fixed-order LangGraph `StateGraph`, not a free-roaming agent. Every number comes from deterministic code. No language model reads pixels or invents numbers. LangGraph pauses with `interrupt` and resumes with `Command` using the same thread id (https://docs.langchain.com/oss/python/langgraph/interrupts, read in a search result). An interrupted node **re-runs from its start** on resume, so no file writes or model calls come before an `interrupt()`. MedRAX shows the same tool pattern for chest X-rays (https://github.com/bowang-lab/medrax).

## Nodes
`ingest`, `quality`, `segment`, `confirm_points` (pause), `enhance_grade`, `analyse`, `advise`, `confirm_findings` (pause), `report`.

## State (JSON-safe values only)
`case_id, source, fdi, shift, view_paths, meta, mask_path, quality, points, length, canals, risk, suggestion, confirmed, report_path, status, error`. No arrays in state.

## Rules
- `source` is `patient`, `extracted_tooth` or `synthetic`.
- A second view is rejected if its pixel hash matches an existing view.
- Allowed FDI codes: premolars 14, 15, 24, 25, 34, 35, 44, 45; exploratory molars 16, 17, 26, 27, 36, 37, 46, 47.
- Checkpoints persist in SQLite so a case resumes after a restart.

## Language model modes
- `template` (default): all reports from templates.
- `gemini-dev`: development only, findings text only, never images or notes. Gemini's Additional Terms (effective 2026-03-23) bar use in clinical practice or for medical advice on all tiers, and the free tier may be used for training and human review (https://ai.google.dev/gemini-api/terms, page read). The code raises an error **before building the client** for any `patient` case.
- No local LLM, by decision.

```mermaid
stateDiagram-v2
  [*] --> ingest
  ingest --> quality
  quality --> segment
  segment --> confirm_points
  confirm_points --> enhance_grade: dentist resumes
  enhance_grade --> analyse
  analyse --> advise
  advise --> confirm_findings
  confirm_findings --> report: dentist resumes
  report --> [*]
```

```mermaid
sequenceDiagram
  participant D as Dentist
  participant W as Web page
  participant G as Graph
  D->>W: Upload DICOM
  W->>G: start case
  G-->>W: pause: confirm tooth and points
  D->>W: click 3 points
  W->>G: resume with points
  G-->>W: pause: confirm findings
  D->>W: accept and enter outcome
  W->>G: resume
  G-->>W: report
```

## As built (2026-11-22)
Implemented in `endo_agent/graph.py` and `report.py`; tests cover pause, restart, resume, validation re-asks, duplicate views, the outcome log, and the Gemini guard.
- The plan's `quality` state key is `warnings` (a node and a state key cannot share a name in LangGraph). Per-view fields are lists indexed by view; `risk`, `suggestion`, `combined` and `register` are per case.
- A second view is added with `add_view` after the first run finished: the same thread is invoked again, the graph appends the view, pauses for its points, and recomputes the combined evidence and the report.
- Bad answers to either pause re-ask up to 5 times, with the reason in the payload.
- `LLM_MODE` accepts only `template` or `gemini-dev`. In `gemini-dev` a patient case raises `PermissionError` before any import or client. Tests use a stub; **Gemini was never called** and no API key is stored in the repo.
- Outcome log: `endo_data/outcomes.jsonl` (case id, source, tooth, evidence level, risk, accepted, canals found, working length; no notes).

## Current `cv_agent/` implementation note (2026-12-19)

This older `endo_agent/` LangGraph design is not the source of truth for the current interactive app. The active `cv_agent/` workflow is described in [[Architecture - Clinician workspace]]: React/Vite + Cornerstone client, FastAPI session endpoints, supervisor/orchestrator progress and budgets, event/replay UI, manual annotation fallback, and clinician review. Current code paths include `cv_agent/web/src/App.tsx`, `cv_agent/web/src/Viewer.tsx`, `cv_agent/server.py` and `cv_agent/agent.py`.

The findings popup and clinician side tabs are implemented and pushed in `annotation-mode` through `0f2cf85`. Frontend build and three frontend checks pass. Python session tests, full live save/reopen workflows and endodontist review remain open; do not infer clinical suitability from the UI implementation.
