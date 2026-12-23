# Frontend rebuild

**Goal:** the dentist sees the X-ray first, can tell who drew each line, and never loses a trace.

**Approach:** rebuild the shell, state and styles in place, one working slice at a time. Keep the parts that work: the
Cornerstone viewer, `api.ts`, `frames.ts`, `plot.ts`, the annotation tools and the event stream.

**Design source:** the `ui-ux-pro-max` skill (density 8, motion 2, variance 2). Used: app shell with a detail panel,
minimal style, 1 px borders, status shown by more than colour. Not used: its light palette (the X-ray must be the
brightest thing on screen) and its Google Fonts (the app must work offline and send nothing out).

## What is wrong today

Checked on 23 December 2026 in the running app and the code.

| # | Problem | Evidence |
|---|---|---|
| 1 | **"Save annotations" does not save.** It only opens the Doctor tab. The real button is at the bottom of Doctor > Diagnosis | `App.tsx:625`, `DoctorPanel.tsx:210` |
| 2 | A drawn canal is lost unless "Finish canal" is pressed; the dirty check does not see it | `finish()` in `DoctorPanel.tsx` |
| 3 | Findings open as a dialog that covers the X-ray they describe | `findings-popup-layer` in `App.tsx` |
| 4 | Tracer, agent and dentist lines cannot be told apart or compared; refused redraws flash and vanish | canals are coloured by visible / hidden only |
| 5 | The X-ray is crowded: tool menu, hint, toggles, legend, step markers and top buttons all float over it | 127 visible controls in analysis mode |
| 6 | Text is too small: most sizes are 12 px or less, down to 8.5 px | 23 `position: absolute` rules, 130 hex colours in `styles.css` |
| 7 | In a narrow window (676 px) the X-ray shrinks to about 110 px high | screenshot |
| 8 | Two modes and a start screen split one job; the same three panels appear in both | `ModeChooser.tsx` |
| 9 | `App.tsx` holds about 66 state values in 792 lines, so one event changes many things by hand | `receive()` |
| 10 | Steps and edits do not say which agent made them | `edit` / `step` events in `team/agent.py` |

## The new screen

```
+--------------------------------------------------------------------------------+
| Endo Canal | Case 093c.. v | Tooth 46 v | Straight v |     Unsaved (2) [Save]   |
+----+----------------------------------------------------+----------------------+
| V  | View: X-ray v   Layers v        - 100% +  Fit      | Canals | Agent | Dx  |
| D  |                                                    |----------------------|
| A  |                                                    | [x] Tracer  [x] Agent|
| M  |                                                    | [x] Dentist [ ] Refused
| O  |                    X-ray                           |                      |
| S  |                                                    | ROOT 1               |
| T  |                                                    | T C1  13.4 mm Flagged|
|    |                                                    | A C4  13.5 mm Flagged|
|    |                                                    | D D1  13.1 mm Yours  |
|    |                                                    | [Draw canal]         |
+----+----------------------------------------------------+----------------------+
| > Engineer, root 1: drawing C4   2:14   ||||||||||||   [Stop]                   |
+--------------------------------------------------------------------------------+
```

- **Top bar:** case, tooth number, projection, save state and the only Save button. `Ctrl+S` does the same.
- **Tool rail (left):** select, draw canal, adjust, measure, outline, segmentation, mark text. Icon plus label.
- **X-ray:** only traces, their labels and the active tool. Filter images move to the *View* list; mask source,
  opacity and overlays move to *Layers*. Step markers show only while replaying a step.
- **Canals panel:** one row per canal, never a dialog. Selecting a row zooms to the canal; its details open in the row.
- **Agent panel:** Analyse, options, the Gemini consent box, the plan and the steps grouped by agent.
- **Dx panel:** diagnosis, roots, notes and feedback on the run.
- **Timeline (bottom):** one line; opens to the current filmstrip. Hidden when there is no run.
- No start screen and no modes. Drawing is locked only while an analysis runs, as now.

**Widths:** 1280 px and up as drawn. 900-1279 px: the panel is 320 px and the rail shows icons with tooltips.
Under 900 px: the panel goes below the X-ray, which keeps at least 55% of the height.

## Who drew the line

| Source | Colour | Prefix | Style |
|---|---|---|---|
| Tracer | `#3DDC84` | T | solid |
| Agent | `#FFB020` | A | solid |
| Dentist | `#E879F9` | D | solid, thicker |
| Refused by the checks | `#FF6B6B` | R | thin dots, off by default, reason on click |

Flagged canals are dashed and carry the word "Flagged". Hidden or visible is written in the row. A canal is *Agent* when
its `methods` are `["ai-edit"]`. An agent redraw keeps the tracer's old line in the Tracer layer (attempt 1).

When dentist traces exist, the canal closest to each one also shows its distance to that trace: median and
largest, in mm, or px without a pixel size. Label: "distance to your trace", never "accuracy".

## Design tokens

Contrast was calculated on all three surfaces.

| Token | Value | Lowest contrast |
|---|---|---|
| `--bg`, `--surface`, `--raised` | `#07090D`, `#10151C`, `#18202A` | |
| `--text` | `#E6EDF3` | 13.9 |
| `--muted` | `#9AA7B4` | 6.7 |
| `--accent` with text `#04161A` | `#22B8CF` | 7.8 for its text |
| `--border-control` | `#5A6878` | 3.2 on `--surface` |
| `--danger` | `#FF6B6B` | 5.9 |

- Type: system font; 13 px for data, 14 px for text, 16 px for headings, nothing under 12 px. Numbers use tabular figures.
- Spacing 4 / 8 / 12 / 16 / 24. Radius 6. Controls 32 px high, 44 px on touch screens.
- Motion: 150 ms on state changes only; none with `prefers-reduced-motion`.
- Icons: one inline SVG set. No emoji, no arrow characters as icons.
- Focus ring 2 px on every control. Every drag has a button or key as well.

## Files

| File | Job |
|---|---|
| `src/state/run.ts` | pure `reduce(state, event)` for every server event |
| `src/state/record.ts` | the dentist's record, open draft, dirty, save, undo |
| `src/state/view.ts` | visible sources, layers, selection, camera |
| `src/lines.ts` | `lines(attempts, record, edits)` gives every line with source and status; distances |
| `src/shell/` | `TopBar`, `ToolRail`, `Stage`, `Timeline`, `SidePanel` |
| `src/panels/` | `CanalsPanel`, `AgentPanel`, `DiagnosisPanel` |
| `src/styles/tokens.css`, `app.css` | tokens; all other styles, with no raw hex |

`App.tsx` ends as layout only. `ModeChooser`, `WorkflowStack`, the findings dialog and the old `styles.css` are deleted.

**No new packages.** Zustand is already installed; an agent-UI library would replace the working event stream without
solving any problem in the table above.

## Tasks

Work on a new branch `ui-rebuild`. In every task: failing test first (`node --test`), then code, `npm run build`, a
browser check with a public case, commit. The app must work after each task.

### 1. Saving that works (in the current UI)
- [x] `record.save()` closes an open draft of 2 or more points, posts the record, and clears dirty only on success.
- [x] Save button in the header with `Unsaved` / `Saving` / `Saved 04:12` / `Not saved, retry`; `Ctrl+S`; the workflow button saves too.
- [x] Dirty includes an open draft. Unsaved work is kept in `localStorage` per case and offered after a reload.
- [x] Server: accept an empty record when `doctor.json` already exists, so the last trace can be deleted.
- [x] Tests: `save_includes_open_draft`, `failed_save_stays_dirty`, `draft_restored_for_same_case_only`, server `test_clear_saved_record`.

### 2. Run state
- [x] Move `receive()` into `reduce(state, event)`; `App.tsx` reads it from the store.
- [x] Backend: add `agent` to `step`, `edit`, `stack` and `proposal` events. Old runs without it still replay.
- [x] Tests: `flagged_run_is_not_reviewed`, `refused_edit_is_kept`, `old_run_without_agent_replays`, plus the existing replay test.

### 3. Lines by source
- [x] `lines()` and `distance(a, b)`; the viewer draws lines from this list with source colours, prefixes and flags.
- [x] Tests: `redraw_keeps_tracer_line`, `added_canal_is_agent`, `refused_has_reason`, `distance_same_line_is_zero`, `distance_without_pixel_size_is_px`.

### 4. Tokens and shell
- [x] `tokens.css`, top bar, tool rail, stage, side panel, timeline, three widths. Remove modes and the start screen.
- [x] Check at 1440, 1024 and 676 px: nothing overlaps the X-ray except its own labels, and no text is under 12 px.
- Done early: the findings dialog is gone, its content is the Canals tab. The panels keep their old content until tasks 5 and 6.
- `App.tsx` still holds the top bar, stage and panels; `src/shell/` has `ToolRail`, `Menu` and `Icon`.

### 5. Canals panel
- [x] Rows, source switches, details, two-canal warnings, distances, flags.

### 6. Agent and Dx panels, timeline
- [x] Steps grouped by agent, plan, stop, consent, mask question, code and logs, replay, follow-agent.
- [x] Diagnosis, roots, notes, segmentation correction, Smart region, feedback, report and export links.
- Report and export links stay in the Canals tab, because the Dentist tab is closed for archived runs.

### 7. Finish
- [x] Keyboard-only pass: open a case, select a tooth, run the quick trace, step through canals, save.
- [x] Go through the list below, delete the old files, update `docs/ARCHITECTURE.md` and `CLAUDE.md`.

- `App.tsx` did not end as layout only: it still holds the view state. `state/view.ts`, `TopBar`, `Stage` and `Timeline` were not split out.

## Nothing may be lost

Upload DICOM / JPG / PNG and drag-and-drop; history and archived runs; reconnect after reload; tooth select and join;
tooth number and projection; analyse, quick trace, stop; Gemini consent, off by default for each case; mask question with
pins; filter images and overlays; mask sources, before / after / changes; polygon and Smart region with undo; draw,
adjust with snap, undo and redo; measurement and annotation tools with their shortcuts; roots, diagnosis, notes; replay,
follow-agent, code and logs; findings walk-through; feedback; printed report; export zip.

## Risks

- **Viewer regressions.** The overlay transform follows the Cornerstone camera. Task 3 changes what is drawn, not the transform.
- **Mode removal changes habits.** If two modes are still wanted, task 4 can keep them as two panel layouts.
- **Drafts in `localStorage`** hold coordinates and typed notes on this computer. They are deleted after a successful save.
- The design is not tested with a dentist other than the owner.
