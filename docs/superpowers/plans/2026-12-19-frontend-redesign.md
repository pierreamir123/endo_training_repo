# Dental imaging frontend redesign implementation plan

> Execution: use superpowers:executing-plans for the staged implementation. Review each deliverable before continuing.

**Goal:** Rebuild the clinician's frontend around a shared X-ray workspace for selected-tooth annotation and agent-assisted analysis.

**Architecture:** Keep React, Zustand, Cornerstone and the existing FastAPI endpoints. Extract the workstation in stages from `App.tsx`; retain a single viewer and explicitly synchronize its annotations with the case record. Build each mode from shared canvas, tool and inspector components.

**Tech stack:** React 19, TypeScript, Vite, Zustand/zundo, Cornerstone 5.28, FastAPI.

**Design:** [Dental imaging frontend redesign](https://chatgpt.com/space/page_b6e6ff2803348191a65be4a8db06de0e), including the workflow stack and per-annotation controls. The selected approach is incremental rebuilding around the current viewer. Layout details remain proposals for review.

## Global constraints

- Existing cases, doctor records, image geometry and agent event/replay behavior must remain compatible.
- Support both modes for one selected tooth and preserve user edits across mode switches.
- Distinguish clinician records from agent proposals and unreviewed results; failed optional model steps must permit manual continuation.
- Do not present uncalibrated distances as reliable measurements. Keep case and patient information local unless existing consent permits otherwise.
- Do not commit personal files, patient images or the live test DICOM. Clinical suitability requires separate clinician validation.

## Review focus

1. Existing records with no roots, annotations or IDs load without data loss.
2. Unsaved edits survive mode switches and are not silently lost on case change or refresh.
3. Cornerstone marks remain attached to the right image and case across reopens and ports.
4. Missing pixel spacing, failed saves and interrupted agent runs have clear recoverable states.
5. Annotation, mask editing, outline questions and keyboard shortcuts never claim the same pointer interaction simultaneously.

## File ownership

- `cv_agent/web/src/App.tsx`: composition and integration of existing case, replay and mode state; progressively extract panels.
- `cv_agent/web/src/Viewer.tsx`: Cornerstone viewport and coordinate mapping; expose a narrow annotation adapter.
- `cv_agent/web/src/api.ts`, `store.ts`: API contracts, record normalization and unsaved state.
- `cv_agent/web/src/annotationTools.ts`: tool definitions, groups, shortcuts and calibration requirements.
- New `cv_agent/web/src/workspace/`: shell, mode chooser, workflow stack, toolbar, annotation inspector and status components, with colocated styles.
- `cv_agent/server.py` and `cv_agent/tests/test_sessions.py`: only if persistent per-item metadata requires a backwards-compatible schema extension.
- `cv_agent/web/src/styles.css`: shared tokens and legacy styles during migration; remove rules only when consumers move.

## Task 1: Baseline and contracts

- [ ] Inventory every screen, tool, event and transition in `App.tsx` and `Viewer.tsx`, including replay, stop, outline prompts, history, save and mask edits. Record current screenshot baselines and existing known failures.
- [x] Map persisted `Doctor` records and Cornerstone annotation UIDs; document which fields can be absent and how the backend handles unknown fields.
- [ ] Add a frontend interaction test runner and browser test setup appropriate to Vite. Use an isolated synthetic case or temporary case directory, never a patient's case. Establish a build and existing backend test baseline.
- [ ] Acceptance: an old case and a new case open; an agent replay and manual save are recorded as baseline behavior. Build: `npm.cmd --prefix cv_agent/web run build`.

## Task 2: Shared workstation and navigation

- [ ] Extract mode chooser, case header and shared shell into `workspace/`; retain existing callbacks and save behavior. Design for a large canvas, left tool rail, collapsible workflow/inspector on the right, and status strip.
- [x] Implement responsive desktop and narrow layouts; provide labelled icon buttons, keyboard focus and a textual active-tool indicator.
- [x] Preserve selected case, tooth, zoom and unsaved record while switching modes. Warn before changing case or leaving with unsaved work; do not claim success on failed save.
- [x] Verify switching Analysis ↔ Annotation keeps the open case and workspace state in the live browser.
- [ ] Verify zoom persistence, loading/empty/error screens and keyboard navigation at desktop and narrow widths.

## Task 3: Canvas toolbar and shortcuts

- [x] Define one registry in `annotationTools.ts` containing stable ID, label, icon, group, shortcut, availability and calibration requirement. Toolbar and keyboard handler consume the same registry.
- [x] Implement grouped expandable icon tools with accessible names, tooltips and shortcut help. Use the same toolbar in both modes.
- [ ] Centralize interaction priority for navigation, annotation, canal tracing, mask editing, trace handles and supervisor questions. Disable shortcuts in editable controls, while drawing, and when a modal or prompt owns input.
- [ ] Verify each enabled tool can be activated and deselected, calibration restrictions are enforced, and no canvas click both draws and selects a tooth.

## Task 4: Workflow stack

- [x] Add a collapsible stack for Open case, Select tooth, Inspect, Annotate or Analyse, Review and Save. Derive status from existing state instead of maintaining a separate fictitious completion counter.
- [ ] Permit returning to earlier steps without clearing work. When mask or tooth changes invalidate results, mark them stale and explain the action needed.
- [ ] Show supervisor progress, elapsed time, budget, stop and failure recovery within Analysis. Keep manual annotation available after optional-model failure.
- [ ] Verify interrupted runs, replay, no-progress termination, mode changes and manual continuation with the existing session tests and a browser trial.

## Task 5: Individual annotations and persistence

- [x] Define a versioned backwards-compatible metadata contract for stable ID, type, root/canal association, source, label, visibility and review state. Audit which fields persist in `Doctor`; extend server models and migration logic as needed without dropping unknown legacy data.
- [x] Build a list grouped by tooth/root/canal plus unassigned items. Selecting an item highlights and focuses the matching mark. Implement per-item visibility, rename, edit, linking and delete with undo; never confuse mask regions with image annotations.
- [x] Reconcile Cornerstone events and record state by UID; suppress restoration events and prevent case-to-case leakage. Restore image references safely for the current case and preserve legacy unlinked marks.
- [ ] Verify two annotations can be independently hidden, edited and removed; undo and save/reopen retain their geometry and metadata. Test old records, different origin, failed save and cross-case navigation.

## Task 6: Annotation and analysis inspectors

- [x] Add a mask overflow popover, reachable by keyboard and click, for each available mask layer or editable region. Show its class, source, visibility and opacity, plus edit and undo controls when supported; keep it inside the viewport and dismiss on Escape or outside click.
- [x] Connect Edit to the existing class selector, manual region drawing, smart-region refinement, apply and undo flows. Show the active class and preview before applying, preserve other labels including pulp unless explicitly painted, and clearly distinguish per-edit undo from the existing global reset. Do not promise independent region editing until the underlying mask representation supports it.
- [ ] Verify popover placement near viewport edges, keyboard focus, overlapping masks, safe cancellation, mask edit persistence and undo. Confirm that selecting or editing a mask does not accidentally activate a canvas annotation tool.
- [x] Extract clinician record and diagnosis controls into an annotation inspector. Support multiple canals per root, root morphology, canal configuration and explicit uncertain values. Keep edited trace metadata when geometry changes.
- [x] Extract candidate findings, evidence, and clinician feedback into a dedicated `FindingsPanel`. Selecting a finding focuses the corresponding X-ray region; the panel labels incomplete and provisional review states.
- [ ] Extract agent activity, replay controls, and supervisor progress from `App.tsx` into the analysis inspector.
- [x] Expose layer visibility, opacity, mask source and calibration status. Show a concise status and recovery action for upload, model and save errors.
- [ ] Verify trace editing, multi-canal root records, clinician save, uncertainty display and review states against actual API data.

## Task 7: End-to-end verification and rollout

- [x] Run `npm.cmd --prefix cv_agent/web run build` and `npm.cmd --prefix cv_agent/web test`; resolve frontend regressions.
- [ ] Run relevant `cv_agent/tests` using the project's Python environment. The session test did not return within 30 seconds and was stopped; resolve/diagnose before marking complete.
- [ ] On a disposable case created from `cv_agent/live_test/dicom.dcm`, exercise upload, selection, both modes, tools, independent annotation controls, save, reload, failure recovery and replay. Avoid entering unverified clinical interpretations as ground truth.
- [ ] Review with an endodontist on supported display sizes; document observed usability problems and measurement limitations. Do not describe the result as clinically validated based on engineering tests alone.
- [x] Inspect the final diff, keep unrelated files untouched, and deliver a change summary and verification results. Commit is authorized by the prior “commit and continue” request.

## Open design decisions

The preferred stack placement and target desktop resolutions are not yet confirmed. Default proposal: right-side collapsible stack beside a tabbed annotation inspector; validate it in wireframes before implementation. Intended research versus clinical deployment and its validation requirements remain unresolved. Confirm whether “overflow popups on the masks” means contextual menus on selected masks or information shown on hover; the proposal above assumes contextual menus.

## Handoff boundary

The workspace, shared tools, annotation metadata, clinician inspector, and candidate findings panel are implemented. Remaining unchecked items are outstanding engineering verification or rollout work, including agent activity extraction, independent annotation/mask interaction tests, Python session tests, fuller browser workflows, and endodontist review. Do not describe this as clinically validated until that review occurs.
