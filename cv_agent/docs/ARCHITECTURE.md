# CV agent architecture

![Canal analysis and review](workflow.svg)

Open the [editable workflow](workflow.excalidraw) in Excalidraw to edit the steps and arrows.

## Using History

Start the single-process local app with `./cv_agent/run.ps1 -Build` from PowerShell. Open an X-ray, select a tooth, then choose **Analyse** or **Quick trace**. **Save** (or Ctrl+S) stores your traces, marks, roots and diagnosis. Unsaved work stays in this browser and is offered again after a reload. The URL includes an opaque local case ID. Refreshing it reopens the saved case and follows an active run. **History** lists current cases and read-only archives by time and case ID. Choose the current case to start another run. A historical run can be replayed without contacting a model.

A completed review means the reviewer submitted a decision that passed the program checks. It does not establish clinical accuracy. A quick trace, a stopped run, a failed review and an outstanding mask retrace can all lack a completed decision. The **Canals** tab and exported report indicate review status. The agents' model can receive images depending on provider settings. Gemini consent starts off on every reopen and is cleared on submission.

## The screen

| Part | Content |
| --- | --- |
| Top bar | history, open X-ray, tooth number, projection, save state, server state |
| Tool rail | select, draw, adjust, measure, outline, mask, note, erase, list of keys |
| X-ray | the film, the segmentation and one line per canal, coloured by who drew it: T tracer, A agent, D dentist, R refused |
| **Canals** tab | one row per canal, items to check, report and ZIP |
| **Agent** tab | Analyse, options, plan, and every step by agent with its code and answer |
| **Dentist** tab | diagnosis, roots, feedback on the run, your canals, mask corrections, marks |
| Timeline | what runs now, Stop, and the steps to replay |

A quick trace has a report but no ZIP, because only agent runs write exports.

### Without a mouse

Press X to go to the X-ray. Arrow keys move a pointer (Shift: one pixel) and the image moves when the pointer reaches the edge. Enter clicks: it selects a tooth, adds a point or places a pin. Shift+Enter joins a piece. With a measuring or outline tool, Enter presses, the arrows drag and Enter releases. `[` and `]` change contrast; comma and dot change brightness. With **Adjust** on, Tab reaches each point of a line and the arrow keys move it. The **Keys** button lists all keys.

### Web code

`web/src/App.tsx` holds the layout and the screen's own state. `state/run.ts` reduces every server event, for live runs and replays alike. `record.ts` holds the save rules, `lines.ts` gives each canal line its source, `Viewer.tsx` draws over Cornerstone, `keys.ts` holds the keyboard rules, `panels/` and `shell/` hold the parts named above. Colours exist only in `styles/tokens.css`; a test enforces it.

## Ownership and recovery

- `server.py` owns edits to the working case. `cases/<id>/` holds the DICOM, masks, tooth selection, saved doctor record and current run reference. Changing the selection or painting invalidates the current analysis. The old run stays in History.
- `app/sessions.py` snapshots inputs in `cases/<id>/runs/<id>-<run>/`. Each run has its own ROI, transcript when available, result, maps, layers and event journal. These local files contain sensitive data. They are ignored by Git and grow with each run. Treat backups like the source images.
- The worker owns execution. Closing the browser detaches the viewer. Stop requests are cooperative. A lock prevents concurrent runs and input changes for one case in the single server process. Do not share the case directory across server processes.
- The original POST stream and GET replay use the same timestamped events. The UI uses a single event handler for both. After a process restart, a truncated journal ends in an interruption warning. Model execution cannot resume from that journal. Start another analysis from the working case.
- Older cases can show existing saved results, but missing events cannot be reconstructed. The first change snapshots an existing legacy result. Unsaved traces, marks and notes are kept per case in the browser's `localStorage` until they are saved or discarded. Undo stacks and camera state are lost on reload.

## Masks

Upload runs PRNet + GMM, then DenPAR (`models/denpar/tooth_seg.onnx`), and `masks/fuse.py` joins them: tooth outlines from DenPAR, pulp and every other class from PRNet. A tooth DenPAR misses is kept from PRNet when it holds pulp or root filling. `TOOTH_MODEL=prnet` skips the fusion. `meta.json` `tooth_info` records the source and agreement per tooth. On the 501 PRAD test images tooth Dice was 0.907 for PRNet and 0.856 fused; pulp was 0.655 for both. The DenPAR file says AGPL-3.0: local research use only.

## Agent team

The orchestrator (`team/team.py`) runs three subagents per root: engineer, endodontist and anatomy doctor. `tracing/states.py` enforces the order:

- The outline phase is off for now (`OUTLINE_STAGE=1` turns it on): every root starts at tracing.
- With it on, outlines first: engineer, then anatomy, at most three rounds. Traces after that: engineer, endodontist, anatomy.
- Only engineers edit. Each agent is bound to its root.
- A redrawn canal that shows less dark line or raises a new check is undone.
- Mask edits are limited to 10% of the tooth per run. A failed retrace, a lost canal or a changed root count restores the previous outline.
- A canal still open after round three is exported as `flagged`.

Each subagent can be called four times per phase. The orchestrator gets 40 turns, engineers 20 per call, endodontists 10, anatomy doctors 8; the last three of each are kept for handing in. Repeated or unproductive work stops the run.

## Case workspace and exports

`cases/<id>/agent/` keeps notes and saved views across runs (`/notes/` to the agents). `/history/` shows the case read-only without the dentist's `doctor*` files. Every run, also a stopped or failed one, writes `export/` (tooth, pulp and canal masks, `traces.json`, `measurements.csv` and `.json`) and `decision.md`. All numbers come from `metrics/measure.py`. `GET /api/cases/{id}/export.zip` downloads exports and notes.

A review is `reviewed` when every root passed both reviewers. The three agents share one model and one film, so this does not establish accuracy.

## Segmentation review and replay

Optional MedSAM inference can supply a tooth-outline candidate when an estimated root tip lies outside the current mask. Install the official MedSAM repository's `segment_anything` package in the `endo` environment and place `medsam_vit_b.pth` in `cv_agent/models/`. Set `MEDSAM_CHECKPOINT` to override that path. See the [official MedSAM setup](https://github.com/bowang-lab/MedSAM). If the checkpoint or package is unavailable, review continues with the existing candidates. MedSAM uses the same review, staging and retrace path, and its proposed additions cannot overwrite pulp. Its performance on this dataset has not been established.

Run `python cv_agent/scripts/eval_medsam.py` in the `endo` environment for a local single-image comparison. The selected test tooth had baseline Dice 0.8731 and 0.8723 after eligible proposal additions. The candidate failed the existing size or protected-label check and was not applied. No pulp pixels were overwritten. This one image does not establish model performance, and the evaluation's full-tooth prompt differs from the root crop used during review.

After a successful correction the viewer switches to the corrected mask and contours. **Before** shows the initial trace. **After** shows the latest corrected result. **Changes** marks additions in green and removals in red. Expand a root to see the reason and zoom to the tip. The run stores its own mask and change images. The original segmentation and doctor labels stay separate. New analyses start from the working case. Use the **Dentist** tab, section **Mask**, to make a correction part of the working case.

Each serialized edit saves its own attempt number and geometry before another tool can modify them. Run `node --test replay.test.mjs` in the web directory with Node 24 to check replay order.

Agent runs have no time limit. Stop is cooperative: what exists is exported as unreviewed.

## Verification

| Command from the repository root | Coverage |
| --- | --- |
| `make app-check` or `.\cv_agent\test.ps1 -Offline` | Python tests, synthetic tracing, API history, review tools and Node 24 replay |
| `make app-test` or `.\cv_agent\test.ps1` | All offline checks plus Docker, a local test image and the PRNet checkpoint |
| `npm.cmd --prefix cv_agent/web run build` | TypeScript and production build with installed dependencies |

The [GitHub workflow](../../.github/workflows/cv-agent.yml) runs the dependency-free review checks, compiles Python sources, tests replay and builds the web app on relevant pushes and pull requests. It uses no patient files, model credentials or Docker. The full integration test runs locally with hosted calls replaced by fixtures. These checks measure software behavior only.
