---
date: 2026-12-19
updated: 2026-12-19
type: architecture-module
status: engineering-handoff
tags: [architecture, frontend, clinician-workspace, cv-agent]
project: "[[ENDO X-ray AI]]"
repo-branch: annotation-mode
repo-commit: 0f2cf85
confidence: high
ai-first: true
---

## For future agent
Current architecture note for the React/FastAPI dental X-ray workspace in `cv_agent/`. Refreshed from pushed commit `0f2cf85` on 2026-12-19. This describes the implemented engineering workflow, not a clinically validated product. The earlier `endo_agent/` design in [[06 Agent Design]] and [[07 Web and Deployment]] is a separate plan/implementation lineage; use this note for the current `cv_agent/` UI.

# Architecture - Clinician workspace

## Product boundary

The app supports one selected tooth on a 2-D periapical X-ray. It has two work modes: agent-assisted Analysis and clinician Annotation. Both modes share one Cornerstone viewer and the selected case. The agent produces proposals and evidence; the clinician remains responsible for reviewing traces, masks, measurements, and diagnoses. Pixel-based length tools are disabled without spacing calibration. This work makes no clinical-accuracy claim.

## Runtime and source map

| Area | Implementation | Responsibility |
|---|---|---|
| Frontend | React + TypeScript + Vite in `cv_agent/web/` | Mode shell, canvas, review and clinician controls |
| Image viewer | `cv_agent/web/src/Viewer.tsx` | Cornerstone image, viewport, marks, focus, overlays and trace handles |
| App composition | `cv_agent/web/src/App.tsx` | Case state, SSE events/replay, mode state, selected tooth, shared canvas and workflow |
| Tool catalog | `cv_agent/web/src/annotationTools.ts` | Stable tool IDs, labels, SVG-like glyphs, groups, shortcuts, availability and calibration requirements |
| Annotation inspector | `cv_agent/web/src/workspace/DoctorPanel.tsx` | Side-tabbed tools, mask correction, clinician traces, roots, diagnoses and save |
| Findings inspector | `cv_agent/web/src/workspace/FindingsPanel.tsx` | Evidence cards, candidate review, clinician feedback and report link |
| Shared workspace pieces | `cv_agent/web/src/workspace/` | Mode chooser, canvas toolbar and derived workflow stack |
| API and records | `cv_agent/web/src/api.ts`; `cv_agent/server.py` | FastAPI requests, session persistence and annotation record metadata |

## Interaction flow

```mermaid
flowchart LR
  A[Choose Analysis or Annotation] --> B[Open or resume case]
  B --> C[Select one tooth and projection]
  C --> D{Work mode}
  D -->|Analysis| E[Run bounded supervisor/orchestrator]
  E --> F[Agent activity, replay, traces and mask review]
  F --> G[Open Findings popup]
  D -->|Annotation| H[Shared Cornerstone canvas]
  H --> I[Side tabs: Tools, Segmentation, Canals, Roots, Diagnosis]
  G --> J[Select evidence to focus matching canvas region]
  I --> K[Save clinician record]
  J --> K
  K --> L[Review and continue manually]
```

## Shared canvas and mode changes

- `ModeChooser` is the start screen. The mode switch changes the active inspector without unmounting the viewer, so the selected case and camera are retained.
- `CanvasToolRail` consumes the same `ANNOTATION_TOOLS` registry as the keyboard handler. Tools are grouped as Measure, Outline and Mark, show shortcuts, and gate calibrated measurements when spacing is missing.
- Shortcuts yield while an input, dialog, drawing action, mask edit, or outline prompt owns interaction.
- `WorkflowStack` derives Open case, Select tooth, Analyse/Annotate, Review and Save status from existing case/run/record state. Agent budget and supervisor progress remain visible in the Analysis panel.
- Unsaved clinician edits prompt before case replacement or leaving the page. A failed save preserves edits and offers a retry message.

## Annotation side tabs

`DoctorPanel` shows one section at a time in a side rail:

1. **Tools** — active canvas tool, calibration notice, Cornerstone marks, per-mark label/root/canal/review state, visibility, delete and undo-delete.
2. **Segmentation** — class selection, SAM-assisted or manual region proposal, preview/apply, cancel, undo-last edit and reset.
3. **Canals** — hand-traced canals, finish/undo/stop, geometry adjustment, undo/redo and root/canal labels.
4. **Roots** — clinician-entered root morphology and canal configuration, including explicit uncertainty.
5. **Diagnosis** — pulpal/apical diagnosis, notes and record save.

The rail uses inline SVG icons, count badges, keyboard arrow/Home/End navigation and a horizontal arrangement on narrow screens. The active content is a semantic tab panel. Image marks are kept distinct from segmentation masks.

## Findings popup

- The canvas toolbar and the Review/Findings controls open a centered popup over the X-ray; the findings list is no longer rendered as a stacked inspector block.
- The popup contains SVG icons, entry and icon-draw animation, close button, backdrop dismissal, Escape dismissal, and focus restoration. Reduced-motion settings disable animation.
- Selecting a finding highlights and focuses the matching region in the shared viewer. The panel retains provisional/incomplete-review labeling and clinician feedback controls.

## Record and mask behavior

- Doctor data continues through `POST /api/cases/{id}/doctor` and case reopen. Backend image annotations are dictionaries, so Cornerstone geometry and extra clinician metadata round-trip together.
- `reconcileAnnotations` merges live Cornerstone geometry by annotation UID while preserving record ID, label, source, tooth/root/canal links, visibility, review state and unknown fields. Legacy annotations receive defaults when loaded.
- Mask edits use the existing local manual/SAM correction flow and per-edit undo. Changing a mask rebuilds the tooth list and requires selecting the tooth again before analysis. Preserving the pulp depends on the doctor choosing the correct class and region; this UI has not been clinically validated.

## Verification and limits

- `npm.cmd --prefix cv_agent/web run build`: passes. Vite still warns about externalized Cornerstone codec modules and the large application chunk.
- `npm.cmd --prefix cv_agent/web test`: three checks pass (annotation metadata reconciliation, legacy metadata defaults, and replay ordering).
- A previous browser walkthrough on a disposable DICOM verified Analysis ↔ Annotation retained the open case. The newer findings popup and side-tab menu compiled, but could not be visually exercised with case data because the local API was unreachable from the sandbox.
- `cv_agent/tests/test_sessions.py` did not complete: the doctor round-trip test exceeded 30 seconds and was stopped. The whole session suite is not verified.
- Docker access was denied in the sandbox. Vite reported ready at `127.0.0.1:5173`; the backend restart hit an already-bound port `7861`, and direct sandbox HTTP requests could not reach either service.
- Endodontist review, full annotation/mask/save/reopen browser workflow, and clinical validation remain open.

## Source of truth

Code and current engineering status: [`docs/frontend-redesign-engineering-status.md`](../../../../../docs/frontend-redesign-engineering-status.md) and [`docs/superpowers/plans/2026-12-19-frontend-redesign.md`](../../../../../docs/superpowers/plans/2026-12-19-frontend-redesign.md). The pushed UI commits include `27acc5a` (findings panel), `f32731f` (animated findings popup), and `0f2cf85` (clinician side tabs), on `annotation-mode`.
