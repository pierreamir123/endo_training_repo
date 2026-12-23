# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Status

Early. The dataset plus:

- `data_processssing/` (name is misspelled on disk, keep it consistent) — data prep.
  `explore_dataset.ipynb` (overlay viewer + per-class stats); `interactive_viewer.ipynb`
  (ipywidgets slider viewer, self-contained).
- `segmentation_model/` — PRNet training. See its section below.
- `cv_agent/` — canal-analysis agent + dentist UI. See its section below.

Git repository (main branch `main`); patient data folders are git-ignored.

## Environment

Use the conda env named **`endo`** for all Python work, not `base`. Installed: python 3.12, numpy, pillow, matplotlib, pandas, ipykernel, nbconvert. Install more into `endo` as needed.

- Interpreter: `C:/Users/pierre bassily/miniconda3/envs/endo/python.exe`
- Jupyter kernel registered as `endo` / display name "Python (endo)".
- `conda run -n endo python -c ...` breaks on multi-line scripts on this Windows setup — call the interpreter path directly with a script file instead.
- `jupyter nbconvert` is invoked as `python.exe -m jupyter nbconvert` (Scripts/ not on PATH).

Training deps (torch, torchvision, monai, PyWavelets, wandb) are pinned in
`segmentation_model/requirements-train.txt`. **torch is the CUDA 12.6 build**
(`2.13.0+cu126`) — `torch.cuda.is_available()` is True on the RTX 4050 (6 GB).
Keep every requirements file pinned after any install.

GNU make 4.4.1 is installed in the `endo` env (`conda install -c conda-forge make`),
on PATH once the env is activated.

No lint/test setup. `make smoke` (or the `.ps1` scripts) is the closest thing to a
test — it runs the dataset self-check, a model forward, and a 1-epoch train+eval on
12 images.

## segmentation_model/

PRNet (from https://github.com/nkicsl/PRAD) trained on this repo's dataset (which **is**
the PRAD dataset). PRNet's `input_size` is baked into learnable params → **input must be
exactly 256×256**.

- `model.py` — vendored PRNet, `thop` import + broken `__main__` removed. Do not refactor.
- `networks/wtconv/` — `WTConv2d` vendored from BGU-CS-VIL/WTConv (PRAD repo omitted it).
- `dataset.py` — MONAI dict pipeline. Letterbox to 512 (longest side → 512, then pad —
  keeps aspect; dataset mixes 1600×1200 and 1200×1600) → random 256 crop + aug for train;
  full 512 for eval (sliding-window 256 at inference). Split (train/val/test) is read
  from `splits.txt` (committed, **do not regenerate**) — class-balanced 80/10/10 by
  **patient id** (stem field A), made by `balanced_splits.ipynb`; no patient leaks across
  splits. `make_splits.py` is the legacy md5 split and refuses to overwrite `splits.txt`.
  Run `dataset.py` directly for a self-check.
- `train.py` — `DiceFocalLoss` + AdamW/cosine + AMP, **W&B logging** (metrics only, no weight upload).
- `eval.py` — per-class Dice/IoU table + prediction/GT overlay PNGs, optional W&B.
- `wbutil.py` — loads `.env` (repo root) into env, then `wandb.init`.

**Weights:** each run gets `runs/<run-name>/{best,last}.pt` (+ `metrics.csv`); the best
+ last are also copied to `runs/{best,last}.pt` as the "latest" pointer, except for
`--limit` runs (`make smoke` writes `runs/smoke/`). Run name is
`--name` or `prnet-<timestamp>`. `train.py` logs the best checkpoint to W&B as a model
artifact named after the run.

**W&B:** `.env` (gitignored) holds `WANDB_API_KEY` + `WANDB_PROJECT=prad-segmentation-model`
+ `WANDB_ENTITY=pierrebassily`. `--wandb online|offline|disabled` — train defaults
`online` (falls back to `offline` with no key), eval defaults `disabled`. This machine's
network drops large uploads; if an online run's final artifact sync fails, recover it
with `wandb sync wandb/offline-run-*` (or `wandb/run-*`).

Run via the wrappers (PowerShell) or `make`:

```
# PowerShell:
segmentation_model\setup.ps1
segmentation_model\train.ps1 --epochs 100 --name prnet-baseline
segmentation_model\eval.ps1 --save-overlays 6 --wandb online

# make (GNU make is in the endo env; run from Git Bash after `conda activate endo`):
make smoke
make train ARGS="--epochs 100 --name prnet-baseline"
make eval  ARGS="--save-overlays 6 --wandb online"
```

Wrappers pass extra args straight to the `.py`. `eval.ps1` and `make eval` default
to `runs/best.pt`. Evaluating a 10-class checkpoint needs
`PRAD_KEEP_CLASSES=1,2,3,4,5,6,7,8,9`.

**GPU/perf:** trains on CUDA automatically. Default `--batch-size 2` (~5 GB peak with
`DiceFocalLoss` on the 6 GB RTX 4050; `4` OOMs). `train.py` sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on non-Windows to limit fragmentation.
`--cache disk` (default) uses `PersistentDataset` → `runs/<name>/cache/` (~21 GB, built
during epoch 1, then ~13 s/32 imgs). `--cache ram` needs ~20 GB free RAM (this box has
~6); `--cache none` reloads each epoch. Rough full-dataset cost: first epoch tens of
minutes to build cache, then ~25 min/epoch — start with `--epochs 30` or run overnight.

## cv_agent/

Premolar + molar canal analysis: deepagents agent that writes/runs CV code in a Docker sandbox, on top of PRNet.
UI: `cv_agent\run.ps1` (`-Build` rebuilds the web UI; also `test.ps1`, `try_nvidia.ps1`, `make app`) or `python cv_agent/server.py` → http://127.0.0.1:7861 (FastAPI serving the built React app; rebuild the
frontend with `npm run build` in `cv_agent/web` after UI changes). Check: `python cv_agent/tests/test_agent.py` (no LLM).

Code lives in packages: `app/` (sessions, report, feedback), `team/` (agent, team, roles, workspace, model, sandbox),
`tracing/` (review, states), `masks/` (segment, refine, denpar, fuse, sam ...), `metrics/` (measure, export, plan);
`server.py` and `paths.py` stay at the top. Self-checks run as modules from `cv_agent/` (`python -m tracing.review`).
Build plan: `plan/`.

- **Masks**: `masks/fuse.py` = tooth outlines from DenPAR (`masks/denpar.py`, `models/denpar/tooth_seg.onnx`, AGPL-3.0,
  local research only), pulp and every other class from PRNet; `TOOTH_MODEL=prnet` switches back. PRAD test tooth Dice
  0.907 PRNet vs 0.856 fused, pulp 0.655 both (`experiments/denpar_test/fused.py`).
- **Agent team** (`team/team.py`): orchestrator + engineer / endodontist / anatomy doctor per root. Order, rounds (3),
  root binding and mask gates are code (`tracing/states.py`, `tracing/review.py`); only engineers edit; role skills are
  listed in each prompt (`team/roles.py`). There is no operation plan any more: the deliverable is masks, traces and
  measurements.
- **Numbers and exports**: `metrics/measure.py` computes every number; `metrics/export.py` writes `export/` for every run
  (also stopped); `decision.md` is code-written; `GET /api/cases/{id}/export.zip`.
- **Case workspace** (`team/workspace.py`): `/notes/` = `cases/<id>/agent/` kept across runs, `/history/` read-only
  without `doctor*` files.

- `server.py` — upload (DICOM/JPG/PNG → anonymous Secondary-Capture DICOM + segmentation + tooth instances,
  `teeth.npy`), `select` ({teeth: [ids]} → union saved as `tooth.npy`), `run` (SSE stream of structured agent
  events: todos / step / attempt / images / final), `maps/{file}` (image tabs), `feedback`.
- `web/` — React 19 + Cornerstone3D 5 (Vite 8). Cornerstone shows the DICOM; click a tooth's mask to select it
  (hover highlights, shift+click joins split pieces), left-drag pan, right/wheel zoom, shift+drag W/L. Overlays
  (mask, instance outlines, canals, candidates, fast breaks) are an SVG layer whose transform is recomputed from
  `imageToWorldCoords`+`worldToCanvas` on every camera change. The View list holds the X-ray and
  every image the agent wrote to `/case/maps/` (per attempt). One screen, no modes: top bar, `shell/ToolRail`, X-ray, panel
  with tabs `panels/CanalsPanel` | `AgentPanel` | `DentistPanel`, timeline. `state/run.ts` = pure reducer for every server event,
  `record.ts` = the dentist's record (dirty, save, draft), `lines.ts` = every canal line with its source (tracer, agent,
  dentist, refused), `styles/tokens.css` = the only place with hex colours. Tests: `npm test`. The X-ray works without a mouse (`keys.ts`, `onKey` in `Viewer.tsx`): X focuses
  it, arrows move a pointer, Enter sends real mouse events there. The focus sits on `.xray`, not `.cs`: Cornerstone's key listener swallows Tab.
  Agent activity UI (`Activity.tsx` + `frames.ts`): filmstrip of steps in the timeline, status bar, focus box, numbered
  markers, replay, follow-agent camera; steps by agent in `panels/Steps.tsx`. Built from the UI-only SSE events `call` / `result` (paired by tool-call id,
  `agent.activity`); raw steps and tool names live under "Code and logs". A reload reconnects through the run journal. See cv_agent/docs/ARCHITECTURE.md for the case and run lifecycle.
  Needs the `events` npm package: vtk.js → xmlbuilder2 extends Node's EventEmitter (blank page without it).

- `masks/segment.py` — PRNet inference at original size. `runs/best.pt` is the **10-class** AHE checkpoint, so it
  sets `PRAD_KEEP_CLASSES=1..9` (class ids = dataset ids). MONAI `PILReader` arrays are **(W, H)** — the
  un-letterbox transposes back; forgetting this silently misaligns masks (Dice 0.9 → 0.4). `random.seed(0)` runs
  before every inference: PRNet's `channel_shuffle` is random in eval, so without it the same X-ray gave a
  different mask each time (`python -m masks.segment` asserts two runs are identical).
- `masks/refine.py` — GMM refinement beside PRNet (uses `segment_probs` softmax): global per-class Gaussians on
  [intensity, local detail] re-decide only uncertain pixels (max prob < 0.6; metal classes protected), then a
  per-tooth pulp-vs-dentin GMM (< 0.8). `python -m masks.refine 30` = Dice vs PRAD labels: pulp 0.703 → 0.709,
  others ≥ model (19/28 images better, 9 worse — small). k-means pulp growth was tried and removed (lowered
  pulp Dice). Upload saves `mask.npy` (refined, used for analysis), `mask_model.npy`, `mask{,_model,_changes}.png`.
- `team/sandbox.py` — `DockerSandbox(BaseSandbox)`: one container per case (`--network none`, read-only, tmpfs
  `/case`, skills mounted ro at `/skills`). Image `endo-cv-sandbox:3` (numpy/scipy/skimage/cv2 + SimpleITK, skan, scikit-learn) from `Dockerfile.sandbox`, built on
  first use. Needs Docker Desktop running.
- `skills/canal-trace/` — seed skill (`trace.py` + `SKILL.md`): cross-section tracing, per-root Vertucci,
  Schneider, working length, priors by FDI. Hidden canals: `--methods all` = profile, ridge (Sato), frangi,
  tophat, gabor, lcr, gmm (own NumPy EM, BIC 2/3 classes), kmeans (scipy), minpath; `--enhance tvclahe`;
  accepted only when `--min-agree` (default 2) technique **families** (filters / clustering / profile — see `FAMILY`) trace the same path (five dark-ridge filters = one vote; fewer families run than required = nothing accepted); fast breaks always reported.
  `paired_check` flags a visible canal whose dark band stays double width with two dark lines inside (two canals pressed
  together, which `hugs_visible` would drop) as `canal.paired`. The reviewer must settle it before `submit_decision`: `check_two_canals` (code finds the two lines) then `judge_two_canals` (two | one | unsure, skill `skills/two-canals/`); `paired.proposed` is shown to the dentist and never changes the canal count or Vertucci type.
  Writes `maps/<method>.png` + `result["images"]`. `tooth_instances()` splits touching teeth (EDT-peak
  watershed, pieces merged only when stacked along the canal axis). Roi: `tooth_mask` (UI), else `box` /
  `crown_xy`+`apex_xy` / `tooth_xy`. Importable (args parse only under `__main__`). The sandbox has scikit-learn, SimpleITK and skan (image `endo-cv-sandbox:3`; trace.py still uses its own NumPy EM / SciPy k-means and doesn't need them), for the agents' own code.
  Per root (`classify_roots`): name (mesial/distal… by FDI side, standard labial mounting assumed), Vertucci,
  form (where the outline splits), curvature class, apex shape (taper 90%/50%), dilaceration. Per canal:
  `confidence_pct` — a confidence score, not validated accuracy (visible max 95, hidden max 85). Hidden tracks
  within 1.5 canal widths of a visible canal are rejected as its edge. Tooth set includes crown (class 4).
  `canal_count_probability`: P(n canals) = `COUNT_PRIORS` prevalence x detection evidence (MISS = 0.35 per
  unseen canal); per canal `length_ratio` / `width_ratio` (+ apical) / `narrow` flag.
  Root completion (`root_paths`): a root left without a canal gets anchored minimal paths chamber floor → apex
  (combined probability, pulp mask = certain), up to 2 (second kept out of the first's corridor only over 10-70% of the length, so canals can share an orifice and join apically); new paths require
  the configured independent-family minimum and mean P >= 0.3. A second path in an empty root also needs >=50% of the accepted first path's P. Methods tagged `root-completion`.
- `skills/periapical-reading/` — radiology knowledge for the reviewer (reading order, hidden-canal signs, look-alikes), details in
  `references/`, every number cited in `references/sources.md`. Not clinically validated. Reviewer tool calls in one model reply run in
  parallel threads: tools that change state hold one lock in `Reviewer.tools()`, `look` / `evidence` don't.
- `team/llm.py` — reviewer model, chosen by `REVIEW_MODEL` (see the next entries) or `MODAL_API_URL`; none set = error. The agent SEES PNGs: deepagents `read_file`
  sends them as images; prompts tell lead + validator to look at `overlay.png` / `layers/probability.png`. Qwen / `modal_llm.py` (self-hosted vLLM) was removed.
- `masks/sam.py` — SAM 2.1 small (`transformers`, general weights, not dental-tuned) for the Dentist tab's **Smart region (AI)**: include/exclude clicks → `POST /api/cases/{id}/mask/sam` returns a preview polygon (largest piece, holes dropped); Apply goes through the normal `paint_mask`, so it is the dentist's label only after Apply. Image embedding cached per image; `python -m masks.sam` = self-check (~0.5 GB VRAM, ~13 ms/click).
- `app/feedback.py` — approve → adapted script becomes `skills/canal-trace-<case>/`; correct → lesson line in
  `memory/AGENTS.md`; both save `training_data/<case>/` (image, `pseudo_mask.png`, tooth, meta). The mask is a
  **prediction, not a label** (approve/correct don't validate pixels): only the dentist's `doctor.json` traces are
  ground truth, so never train PRNet on `pseudo_mask.png`. `cases/` and `training_data/` hold patient data (git-ignored).
  The agent's `/skills/` and `/memories/` routes are read-only (`ReadOnlyBackend` in `team/agent.py`); only `app/feedback.py`
  writes them. DICOM upload applies the modality + VOI LUT and a 0.5–99.5 percentile clip before the 8-bit scaling.
- `team/llm.py` `openrouter_model()` — `REVIEW_MODEL=<id with a slash>` (e.g. `nvidia/nemotron-3.5-super-vl:free`) + `OPENROUTER_API_KEY` makes an OpenRouter
  model the main reviewer for EVERY case, patient uploads included (the dentist's explicit choice; free third-party providers may keep inputs,
  not cleared for clinical use). `Modal Model API` (`MODAL_API_*`) is the other hosted option.
- `team/llm.py` `claude_model()` — `REVIEW_MODEL=claude-opus-5-5` + `ANTHROPIC_API_KEY` in `.env` switches the reviewer
  to Claude (sends X-ray crops to Anthropic; the middleware for weaker models is skipped).
- `team/classify.py` — stage 1: Gemini (`gemini-3.8-flash`, `GEMINI_API_KEY`) classifies the selected tooth; the reviewer evaluates the claim. A crop (≤768 px) of the
  selected tooth is sent only for an exact copy of a `dataset/image` file (flag file `public`) or when the dentist ticks the
  per-case consent box (`gemini_consent` in the run request → `roi.json`; off by default, reset on each upload): Google free
  tier may use inputs and its terms forbid clinical use. Thinking is off (`thinkingBudget: 0`: ~13 s instead of up to 56 s);
  18 s request timeout, overlapped with tracing and skipped after 22 s from run start; a 429 (quota) is not retried, the review just runs without Gemini.
- Dentist tab: `POST /api/cases/{id}/doctor` saves traces + diagnosis to the case and `training_data/`. Same tab,
  "Correct the segmentation": the dentist picks a class, clicks a polygon, Apply → `POST /api/cases/{id}/mask`
  (`mask_auto.npy` keeps the untouched model + GMM mask; `mask_edits.json` is replayed onto it, so undo/reset are free;
  teeth are re-split, so the tooth must be selected again). Saving writes `doctor_mask.png` (PRAD palette) to `training_data/` —
  `mask_changes.png` is rebuilt after each edit (GMM + dentist changes vs the raw model); unlike `pseudo_mask.png`, that one IS a label (the model misses root tips: see `masks/refine.py` docstring). `GET /api/status` = Docker / reviewer model / Gemini.
- `scripts/try_nvidia.py` — reviewer on NVIDIA free `nemotron-3.5-super-vl` for PUBLIC dataset stems only (`NVIDIA_API_KEY`);
  NVIDIA trial terms forbid health/personal data, so the app never routes patient uploads there.
- `team/agent_tools.py` — lead-agent extras: no computer-use / marking tool (removed at the user's request: it looped and placed points badly).
  `scripts/eval_gemini.py` scores Gemini Decision 1 on public images only. `limit_images` (server takes ≤6), `retry_loops` (cut-off repetition / malformed tool call → ask again).
  `TodoListMiddleware` must be added explicitly (deepagents 0.7.44 has no `write_todos`). `team/llm.py` caps replies
  (`max_tokens`); `sandbox.read` must not truncate (it broke image `read_file`).
- Deps pinned in `cv_agent/requirements.txt` (Python) and `cv_agent/web/package.json` (exact versions).

## Dataset

Semantic segmentation of **periapical** (intraoral) dental X-rays — close-ups of 2–4
teeth, NOT panoramic. This is the PRAD (Periapical Radiograph Analysis Dataset).

- `dataset/image/*.jpg` — 5000 X-ray images. Mixed sensor orientation: ~64% are
  1200×1600 (portrait), ~36% 1600×1200 (landscape). `dataset.py` letterboxes both.
- `dataset/label/*.png` — 5000 masks, **palette-indexed PNG** (open with PIL, `np.array` gives the class-index array directly — do not treat as RGB).
- Pairing is 1:1 by identical filename stem: `1-1-2.jpg` ↔ `1-1-2.png`. Stem format is `A-B-C` (patient-image-instance style), not a plain index.
- `dataset/label distribution.txt` — class map. Index 0 is background; foreground classes 1–9:

  1 Tooth · 2 Alveolar Bone (AB) · 3 Root Canal Filling (RCF) · 4 Denture Crown (DC) · 5 Implant (IM) · 6 Dental Fillings (DF) · 7 Pulp · 8 Orthodontic Devices (OD) · 9 Apical Periodontitis (AP)

- `.DS_Store` files are present in the dataset dirs — filter them out when listing.
