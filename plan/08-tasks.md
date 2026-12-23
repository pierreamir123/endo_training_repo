# Tasks

Each task: write the failing test, run it, implement, run it, commit. Run from `cv_agent/` with
`C:/Users/pierre bassily/miniconda3/envs/endo/python.exe -m unittest`. Tests use a scripted fake model; no paid
model call unless asked. No new dependencies (`onnxruntime` is already installed).

## 0. Save the starting point
- [ ] Commit the current `cv_agent` changes on `annotation-mode` (not `live_test/`, installers, PDFs, `experiments/`).
- [ ] Run the test suite and note existing failures.

## 1. Mask fusion ([04-masks.md](04-masks.md))
**Files:** new `denpar.py`, `fuse.py`, `tests/test_fuse.py`; change `server.py` (`create_case`), `requirements.txt`.
- [ ] `denpar.teeth(gray) -> list[(mask, score)]`: move the decoding from `experiments/denpar_test/run.py`; CPU; weights in `models/denpar/tooth_seg.onnx`; missing file means `[]`.
- [ ] `fuse.fuse(prnet, instances) -> (mask, teeth, info)` with rules 1-6.
- [ ] Tests: `test_outside_spill_removed`, `test_pulp_kept_past_clipped_outline`, `test_missed_tooth_with_pulp_kept`, `test_uncovered_blob_without_pulp_dropped`, `test_no_instances_is_prnet`, `test_overlap_higher_score_wins`.
- [ ] Wire into upload; `meta["tooth_info"]`; `TOOTH_MODEL=prnet` skips fusion; pin `onnxruntime==1.32.0`.
- [ ] Score fused vs PRNet on PRAD test (tooth and pulp Dice) and view the live test films. Report both, tune nothing on test.

## 2. Measurements ([06](06-measurements-exports.md))
`measure.canal(gray, tooth, pulp, points, mmpp, crown_px) -> dict`, `measure.tooth(review) -> dict`.
- [ ] Tests: `test_straight_canal` (280 px, 0.02 -> 5.6 mm), `test_known_width` (7 px ± 2), `test_no_pixel_size`, `test_faint_line`, `test_curved_canal` (30° ± 5), `test_working_length_margin_once`.

## 3. Export
`export.write(review, status) -> list[str]`.
- [ ] Tests: `test_all_files`, `test_originals_untouched`, `test_index_per_canal`, `test_csv_row_per_canal`.

## 4. State and gates ([02](02-workflow.md))
`Judgement{id, action: accept|redo, problem}`, `CanalReport{id, verdict, evidence}`; `record_mask`,
`record_mask_review`, `record_report`, `record_review`, `record_anatomy`, `done_blocker(review)`.
- [ ] Tests: `test_trace_refused_before_masks_done`, `test_mask_edit_outside_tooth_refused`, `test_failed_retrace_restores`, `test_total_mask_change_limit`, `test_out_of_turn_refused`, `test_stops_at_round_three`, `test_worse_redo_restored`, `test_other_root_refused`.

## 5. Skills ([07](07-literature-and-skills.md))
Three new skills, `roles.py` (`ROLE_SKILLS`, `skill_list(role)`), curvature words 10/30 in `plan.py` and `trace.py`.
- [ ] Tests: every listed skill exists; only engineers get `trace-edit`; `curve_word(9/25/31)`.

## 6. Case workspace ([05](05-case-workspace.md))
`workspace.routes(run_dir)`, `note()`, `save_image_tool()`, `index()`.
- [ ] Tests: `test_write_stays_inside`, `test_doctor_files_hidden`, `test_note_survives_new_run`, `test_stale_note_labelled`.

## 7. Team ([01](01-architecture.md))
`team.build(sandbox, review, model, weak)`, `lessons()`, `Delegation`; delete the fake dispatch and `write_plan`.
- [ ] Tests: `test_three_agents_per_root`, `test_only_engineers_edit`, `test_lessons_reach_every_agent`, `test_unknown_subagent_refused`, `test_fifth_call_refused`, `test_silent_subagent_leaves_root_open`.

## 8. Wire the run
`run_case` builds the team and always exports; `export.zip` route; agent names in the UI; `npm run build`.
- [ ] Tests: two roots with one redo give `reviewed` and all files; Stop gives `unreviewed` and files.

## 9. Folders ([03](03-folder-structure.md))
- [ ] `tests/test_layout.py`, move, fix imports, full suite, start the server.

## 10. Docs
- [ ] Update `CLAUDE.md`, `docs/ARCHITECTURE.md`, `workflow.excalidraw`; one public image end to end in the browser.
