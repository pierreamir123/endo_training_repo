# Frontend redesign engineering status

Updated: 2026-12-19

## Baseline and contracts

- `cv_agent/web/src/App.tsx` owns case upload and history, selected tooth and projection, shared X-ray state, live agent events and replay, outline prompts, findings navigation, and mode switching.
- `cv_agent/web/src/Viewer.tsx` owns the Cornerstone stack viewport, image coordinate mapping, annotation restore/events, pan/zoom, outline selection, canvas marks, and trace handles.
- Clinician data is saved through `POST /api/cases/{id}/doctor` and read through case reopen. The backend stores image annotations as `list[dict]`, preserving extra per-annotation metadata. Existing trace/root fields are still parsed by the current Pydantic schema.
- Annotation records now version their UI metadata and retain Cornerstone geometry separately. `reconcileAnnotations` merges geometry events by annotation UID and preserves prior custom metadata. Legacy records receive defaults when restored; they remain editable and are not rewritten until a save.

## Implemented workspace behavior

- The mode chooser, grouped canvas tool rail, workflow stack, and clinician inspector are extracted under `cv_agent/web/src/workspace/`.
- Both modes share one viewer. Switching modes in place keeps the current camera and case state.
- Canvas tools and shortcuts share one registry, show tool icons/labels/shortcuts, group tools by task, and explain keyboard mappings. Calibrated tools disable when pixel spacing is missing. Shortcut handling ignores editable fields, dialogs, active drawing, mask editing, and outline prompts.
- The workflow stack derives its step state from case, tooth, run, review, and saved-record state. Agent elapsed time, budget, supervisor updates, stop, and failure recovery remain in the analysis panel.
- Unsaved clinician edits warn before replacing the case or navigating away. Save errors retain the current edits and provide a retry path.
- Image marks can be selected and focused, renamed, linked to a tooth/root/canal, reviewed individually, hidden/shown, deleted, and restored with undo. Mask regions remain a separate workflow.
- Mask options include source, visibility, opacity, and edit navigation; the popover closes on outside click or Escape. Existing manual/SAM correction and per-edit undo remain available.
- Clinician records support multiple canal traces, root morphology, canal configuration, and explicit uncertain values. Measurement tools warn when spacing is unavailable.
- Candidate findings, supporting evidence, and clinician feedback are extracted into `cv_agent/web/src/workspace/FindingsPanel.tsx`; selecting a finding continues to focus the shared viewer.
- Findings now open in an SVG-accented, animated canvas popup with Escape/backdrop dismissal. The clinician panel groups Tools, Segmentation, Canals, Roots and Diagnosis into keyboard-navigable side tabs, switching to a horizontal rail on narrow screens.

## Verification and remaining rollout checks

- Frontend production build: `npm.cmd --prefix cv_agent/web run build` passes.
- Frontend tests: `npm.cmd --prefix cv_agent/web test` passes metadata compatibility and replay checks.
- A browser walkthrough on the existing local Vite session loaded the disposable `cv_agent/live_test/dicom.dcm` case and confirmed switching Analysis ↔ Annotation retained the open case and workspace. Tooth selection, individual mark editing, mask editing, save/reopen, and failure recovery were not verified in that walkthrough.
- `cv_agent/tests/test_sessions.py` was attempted using the project Conda interpreter. The doctor round-trip test did not return within 30 seconds, so it was stopped. The full suite did not complete.
- Docker reports an access-denied error for its engine pipe in this sandbox. After the commit, Vite restarted and reported ready at `127.0.0.1:5173`. The backend restart could not complete because port `7861` was already bound (`WinError 10048`); direct HTTP requests from this sandbox cannot reach either local port. The existing backend process was left untouched.
- Endodontist usability review and clinical suitability remain external review steps. The build and engineering tests do not validate clinical accuracy or measurement safety.

## Known technical follow-up

- `App.tsx` still composes agent activity, step replay, and supervisor progress alongside the shared shell. Those controls remain the next analysis-inspector extraction.
- The production bundle still exceeds Vite's 500 kB chunk warning because Cornerstone codecs are bundled together. This does not fail the build, but code splitting should be considered separately.
- Verify annotation delete/undo, cross-case restore, narrow-screen layout, and mask popup positioning in a browser with a reachable case service.

## Delivery status

The implementation and frontend verification are complete for the items listed above. This is an engineering handoff, not a completed clinical rollout: session-backend tests, full browser workflows, and endodontist review remain open. No claim of clinical accuracy or validation is made.
