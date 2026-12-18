# CV agent architecture

![Canal analysis and review](workflow.svg)

Open the [editable workflow](workflow.excalidraw) in Excalidraw to edit the steps and arrows.

## Using History

Start the single-process local app with `./cv_agent/run.ps1 -Build` from PowerShell. Open an X-ray, select a tooth, then choose **Analyse** or **quick trace**. Save doctor records explicitly before leaving the case. The URL includes an opaque local case ID. Refreshing it reopens the saved case and follows an active run. **History** lists current cases and read-only archives by time and case ID. Choose the current case to start another run. A historical run can be replayed without contacting a model.

A completed review means the reviewer submitted a decision that passed the program checks. It does not establish clinical accuracy. A quick trace, a stopped run, a failed review and an outstanding mask retrace can all lack a completed decision. The findings panel and exported report indicate review status. The reviewer can receive images depending on provider settings. Gemini consent starts off on every reopen and is cleared on submission.

## Ownership and recovery

- `server.py` owns edits to the working case. `cases/<id>/` holds the DICOM, masks, tooth selection, saved doctor record and current run reference. Changing the selection or painting invalidates the current analysis. The old run stays in History.
- `sessions.py` snapshots inputs in `cases/<id>/runs/<id>-<run>/`. Each run has its own ROI, transcript when available, result, maps, layers and event journal. These local files contain sensitive data. They are ignored by Git and grow with each run. Treat backups like the source images.
- The worker owns execution. Closing the browser detaches the viewer. Stop requests are cooperative. A lock prevents concurrent runs and input changes for one case in the single server process. Do not share the case directory across server processes.
- The original POST stream and GET replay use the same timestamped events. The UI uses a single event handler for both. After a process restart, a truncated journal ends in an interruption warning. Model execution cannot resume from that journal. Start another analysis from the working case.
- Older cases can show existing saved results, but missing events cannot be reconstructed. The first change snapshots an existing legacy result. Unsaved drawings, undo stacks, camera state and draft form values remain browser state.

## Tracing and review

The tracer creates candidate tracks, groups supporting methods by family, and rejects proposals that lack independent support. Root completion applies the same family minimum. The reviewer loads the probability layer before initializing the cost map for waypoint snapping. A successful retrace updates the cost map and clears stale measurements and filter candidates. A failed retrace blocks submission. Redrawing a canal reruns the paired-band check and invalidates its old verdict.

The lead and CV engineer share the reviewer. Each current canal needs a separate line starting with its ID, a verdict and an evidence term. For example, `C1 kept based on the continuous ridge and visible outline.` The host counts successful reports by tool call ID and checks coverage again before planning. An introductory message or timeout notice does not count. Only the host can submit. The checks require current canal IDs, candidate coverage, paired verdicts and the existing outline and plan sections. They cannot verify the truth of the model's reasoning. Feedback includes the run ID to reject stale submissions. The doctor's saved record remains attached to the working case. Run-specific feedback exports use the run ID.

## Segmentation review and replay

Optional MedSAM inference can supply a tooth-outline candidate when an estimated root tip lies outside the current mask. Install the official MedSAM repository's `segment_anything` package in the `endo` environment and place `medsam_vit_b.pth` in `cv_agent/models/`. Set `MEDSAM_CHECKPOINT` to override that path. See the [official MedSAM setup](https://github.com/bowang-lab/MedSAM). If the checkpoint or package is unavailable, review continues with the existing candidates. MedSAM uses the same review, staging and retrace path, and its proposed additions cannot overwrite pulp. Its performance on this dataset has not been established.

Run `python cv_agent/scripts/eval_medsam.py` in the `endo` environment for a local single-image comparison. The selected test tooth had baseline Dice 0.8731 and 0.8723 after eligible proposal additions. The candidate failed the existing size or protected-label check and was not applied. No pulp pixels were overwritten. This one image does not establish model performance, and the evaluation's full-tooth prompt differs from the root crop used during review.

The first vision request estimates each root tip using only the film and a coordinate grid. A second request sees the outline, the film-only estimates and their distances outside the tooth. If a tip estimate is more than six image pixels outside the current mask, a keep decision requires reconsideration. The staged result must cover each estimate within this tolerance. This geometric tolerance has no clinical validation. An unreadable tip or unresolved disagreement requires manual review. The agent can keep the outline, identify a missing tip, propose a small polygon for tooth or pulp, or flag uncertainty. The app stages proposed changes together and runs the tracer once. Invalid proposals, root count changes, lost canals and failed retraces keep the original segmentation and require manual review. These checks cannot validate anatomy.

After a successful correction the viewer switches to the corrected mask and contours. **Before** shows the initial trace. **After** shows the latest corrected result. **Changes** marks additions in green and removals in red. Expand a root to see the reason and zoom to the tip. The run stores its own mask and change images. The original segmentation and doctor labels stay separate. New analyses start from the working case. Use the Doctor tab to make a correction part of the working case.

Each serialized edit saves its own attempt number and geometry before another tool can modify them. The replay uses the recorded number even if parallel tools return in a different order. Run `node --test replay.test.mjs` in the web directory with Node 24 to check this behavior.

## Timing and recovery

Model outputs are checked before use. Empty, truncated, refused and malformed replies trigger bounded retries. A final plan is recorded only after a complete reply passes the existing review checks. Generated refinement code is parsed and checked on the host, then executed inside the Docker sandbox. Failed sandbox jobs remain failed candidates and leave the saved mask unchanged.

Quick runs have a five-minute worker deadline. Agent runs have a ten-minute worker deadline, a shared limit of 36 graph model turns and 24 sandbox code executions, and phase deadlines that reserve time for reporting. The orchestrator stops review after three identical tool calls or 18 calls without an accepted edit or usable engineer report. The supervisor receives a compact workflow status and returns a continue-or-stop decision. Its response cannot bypass the deadline, evidence requirements or retrace checks. If the supervisor is unavailable, the normal checks apply. Workers still review assigned roots in parallel.

The orchestrator starts the baseline tracer. Once a baseline exists, the supervisor checks whether to begin outline review, whether to dispatch the root workers, and whether to request a final plan. It also reports why repeated work was stopped and summarizes the outcome. A stopped or unverified review stays incomplete. If generated refinement code fails, the sandbox returns the error to the agent with its previous code so it can propose a repair within the existing limits.

Stop is cooperative. Optional classification overlaps tracing and waits up to 22 more seconds after tracing. The default wait for an individual model response is 125 seconds. A timed-out background request can finish later. At the worker deadline the event stream ends with an incomplete status, while an already running external operation may need time to finish cleanup.

Once the outline, current canal findings and paired checks are complete, the host requests a plan. It allows one correction. Failed checks leave the run incomplete. Review the saved attempts and correct the working case before starting a new run.

## Verification

| Command from the repository root | Coverage |
| --- | --- |
| `make app-check` or `.\cv_agent\test.ps1 -Offline` | Python tests, synthetic tracing, API history, review tools and Node 24 replay |
| `make app-test` or `.\cv_agent\test.ps1` | All offline checks plus Docker, a local test image and the PRNet checkpoint |
| `npm.cmd --prefix cv_agent/web run build` | TypeScript and production build with installed dependencies |

The [GitHub workflow](../../.github/workflows/cv-agent.yml) runs the dependency-free review checks, compiles Python sources, tests replay and builds the web app on relevant pushes and pull requests. It uses no patient files, model credentials or Docker. The full integration test runs locally with hosted calls replaced by fixtures. These checks measure software behavior only.
