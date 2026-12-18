# CV agent architecture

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

The lead and CV engineer share the reviewer. A report must name a current canal, state a disposition and cite image evidence. An introductory message or timeout notice does not count. Only the lead can submit. The checks require current canal IDs, candidate coverage, paired verdicts and the existing outline and plan sections. They cannot verify the truth of the model's reasoning. Feedback includes the run ID to reject stale submissions. The doctor's saved record remains attached to the working case. Run-specific feedback exports use the run ID.

## Segmentation review and replay

The first vision request estimates each root tip using only the film and a coordinate grid. A second request sees the outline, the film-only estimates and their distances outside the tooth. If a tip estimate is more than six image pixels outside the current mask, a keep decision requires reconsideration. The staged result must cover each estimate within this tolerance. This geometric tolerance has no clinical validation. An unreadable tip or unresolved disagreement requires manual review. The agent can keep the outline, identify a missing tip, propose a small polygon for tooth or pulp, or flag uncertainty. The app stages proposed changes together and runs the tracer once. Invalid proposals, root count changes, lost canals and failed retraces keep the original segmentation and require manual review. These checks cannot validate anatomy.

After a successful correction the viewer switches to the corrected mask and contours. **Before** shows the initial trace. **After** shows the latest corrected result. **Changes** marks additions in green and removals in red. Expand a root to see the reason and zoom to the tip. The run stores its own mask and change images. The original segmentation and doctor labels stay separate. New analyses start from the working case. Use the Doctor tab to make a correction part of the working case.

Each serialized edit saves its own attempt number and geometry before another tool can modify them. The replay uses the recorded number even if parallel tools return in a different order. Run `node --test replay.test.mjs` in the web directory with Node 24 to check this behavior.

## Five-minute limit

The clock starts when the server accepts an analysis request. Upload and segmentation happen separately. The API closes the event stream with an explicit incomplete status before five minutes if a worker stalls. The clock continues through browser disconnects.

- From 0 to 165 seconds the tracer, lead and CV engineers gather evidence. The optional classifier overlaps tracing. The reviewer receives an overview and labeled root-tip crops before the host dispatches the engineering jobs. The lead has nine turns and each engineer has four, subject to a shared 17-turn limit. A shared cap of five code runs limits repeated exploration.
- As soon as the engineering reports arrive, or by the exploration cutoff, a separate planning call reads the current overlay, evidence, measurements and reports. One correction is allowed within the same deadline. Unresolved prerequisites and failed validation leave the run unreviewed.
- Planning ends by 285 seconds, leaving 15 seconds for saving and cleanup. Slow external calls can finish in the background. Late model responses cannot submit decisions. A timeout cannot guarantee a valid model response.

## Verification

Run `./cv_agent/test.ps1` with the project's Python environment and Docker Desktop. The real-image integration check replaces the hosted model calls. It verifies the probability map, streamed results, persisted replay and media routes. Run `npm.cmd run build` in `cv_agent/web` after web changes. The tests cover software behavior on fixtures and a sample image. They do not measure sensitivity or specificity on a labeled clinical cohort.
