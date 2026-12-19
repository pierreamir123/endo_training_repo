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
Planned web service, endpoints, container layout and privacy zones of the Endo agent. Design as of 2026-11-22; Docker was installed but its daemon was not running when checked, so nothing here has been built in a container.

# Web and Deployment

## Service
FastAPI serving a React + Vite single-page app (built into `endo_agent/web/dist`). An older single-file page stays in `endo_agent/static/` as a fallback when no build exists. Binds to 127.0.0.1 by default. The app refuses to start without `ENDO_USER` and `ENDO_PASSWORD`; every route except `/healthz` needs HTTP Basic auth. State-changing routes need `X-Requested-With: endo`. Case ids are 32 hex characters. Uploads are DICOM only, at most 30 MB.

| Route | Purpose |
|---|---|
| `POST /api/cases` | Upload, returns case id and first pause |
| `POST /api/cases/{id}/views` | Second view |
| `GET /api/cases/{id}` | State without file paths |
| `GET /api/cases/{id}/image`, `/overlay` | PNGs |
| `POST /api/cases/{id}/resume` | Answer a pause |
| `GET /api/cases/{id}/report` | Report |

## Containers
`api` (CUDA, non-root, model mounted read-only) on an internal-only network, plus a Caddy `proxy` on both networks that publishes `127.0.0.1:8443` with a local certificate. A port published from an internal-only network would not be reachable, hence the proxy. Secrets come from an untracked `.env.endo`.

## Privacy zones
1. **Private zone:** the original DICOM and any identity map. Never leaves the host.
2. **Case zone:** de-identified images and JSON under `endo_data/` (git-ignored).
3. **Outside:** nothing patient-related. Gemini is development only on synthetic or extracted-tooth text.

## Storage
Pseudonymous case id, JSON plus PNG only, no pickle anywhere.

```mermaid
flowchart LR
  B["Browser"] -->|HTTPS 8443| X["Caddy proxy"]
  X --> A["api: FastAPI + graph + models"]
  A --> V[("endo_data volume")]
  M["Model weights, read-only"] --> A
  A -.->|no outbound network| N["Internet"]
```

```mermaid
erDiagram
  CASE ||--o{ VIEW : has
  CASE ||--o| FINDINGS : produces
  CASE ||--o| OUTCOME : logs
  VIEW { string sha256 string shift string path }
  CASE { string id string source string fdi }
  FINDINGS { string level string sequence string risk }
  OUTCOME { int canals_found float wl_mm }
```

## As built (2026-11-22)
- `POST /api/cases` also takes `fdi` (required) and `shift`, because the graph needs the tooth number. Extra read-only routes: `/overlay`, `/crop`. `#case=<id>` in the page address reopens a case, also after a service restart (checked).
- Security checked by test: no login means no start; Basic auth on every route except `/healthz`; `X-Requested-With` required for POST; bad ids give 404; bodies over 31 MB give 413 even without a Content-Length; non-DICOM gives 400; the uploaded DICOM is deleted after ingest; responses carry no file paths; the page's script and style are allowed by hash (no `unsafe-inline` for scripts); the report is served with its own restrictive policy and escapes notes.
- Browser check (built-in browser, synthetic case, test-only credentials): three real clicks, confirmation, findings form, report page, no console errors, no horizontal overflow at 375 px, upload error path shows "not a DICOM file". Chromium refuses `fetch` when the page URL contains credentials, so a real login must use the browser prompt.
- **Containers: built and tested on 2026-11-22.** The image is 11 GB (CUDA PyTorch). Through the HTTPS proxy on 127.0.0.1:8443: login enforced, a full two-view synthetic case completed, the model ran on the RTX 4050 inside the container (GPU memory 132 to 940 MiB), the `api` container could not reach the internet, ran as a non-root user on a read-only filesystem with the model mounted read-only, held no Gemini key or LangChain package, survived a restart through its named volume, and its logs held no identifiers or errors. 18 of 19 scripted checks passed; the 19th was a test-design flaw (the model was already loaded) and passed on a clean re-check. Not tested: real clinic hardware, certificates beyond Caddy's local CA, backups of the data volume.

## UI rebuild (2026-11-22)
The page was rebuilt as a professional single-page app. This replaces the original plan's "no front-end framework" rule, at the owner's request.

**Stack (exact versions in `endo_agent/web/package.json`, lockfile committed):** React 19.3.1, Vite 8.3.8, TypeScript 7.0.2 in strict mode, Vitest 5.1.1 with Testing Library. No router, no state library, no CSS framework. The IBM Plex Sans font is bundled, so the page works offline (`@fontsource/ibm-plex-sans`). Production bundle: about 81 KB of script and 4 KB of CSS, gzipped.

**Screens:** progress stepper (tooth and X-ray, mark points, review findings, report); viewer with wheel and button zoom, drag to pan, click to place points, and toggles for the segmentation overlay, enhanced contrast, canal tracks and the magnified root view; findings with an evidence badge, length table, risk card and suggestion; confirmation form with separate Accept and Reject actions; report panel and a second-view upload.

**Teeth chart widget (`ToothChart`):** all 32 permanent teeth in FDI notation, drawn as schematic SVG teeth, patient's right on the viewer's left. Premolars are marked supported, molars exploratory (dashed crown), the rest unavailable (faded). The selected tooth shows its canal lines (1 for a premolar, 3 for an upper molar, 2 for a lower molar). It is one radio group with a single tab stop, arrow-key, Home, End, Enter and Space movement, and a native "choose from a list" select under it because teeth are small on a phone. The tooth lists come from the service (`GET /api/config`), so the page cannot drift from `graph.py`.

**Accessibility and design:** WCAG AA colour pairs, visible focus, labelled controls, `aria-live` status, no colour-only meaning, reduced-motion respected, checked at 375 px and 1280 px. A bug found by the tests: moving from one coordinate field to the next used to wipe the half-typed value; fixed and pinned by a regression test.

**Service changes:** `/api/config`, `/assets/*` (login required, content-hashed names, path traversal refused), and a Content-Security-Policy of `script-src 'self'; style-src 'self'; font-src 'self'` with no inline scripts or styles. The Docker image builds and tests the front end in a Node stage and copies only `dist` into the Python image.

**Checks (2026-11-22):** 57 front-end tests (tooth model, keyboard movement, point validation, chart, points panel, findings form, and the whole flow through `App` with `fetch` mocked); 44 Python tests; type-check clean; manual walkthrough in the built-in browser at desktop and phone widths.

**Commands:** `cd endo_agent/web`, then `npm ci`, `npm run dev` (proxies `/api` to `ENDO_API`, default http://127.0.0.1:8000), `npm test`, `npm run build`.

**Skills installed for this work (project level, `.claude/skills/`, pinned in `skills-lock.json`):** `anthropics/skills@frontend-design` (1.2M installs), `vercel-labs/agent-skills@vercel-react-best-practices` (922.9K installs) and `google-labs-code/stitch-skills@react-vite-dashboard` (7.1K installs). All three are Markdown only; no scripts. Source: https://skills.sh/ (as of 2026-11-22). The Stitch and Web3 parts of the last skill were not used.

## Current workspace implementation (`cv_agent/`, 2026-12-19)

This page documents the earlier `endo_agent/` design and deployment checks. The newer `cv_agent/` UI is a distinct current implementation; see [[Architecture - Clinician workspace]] for its source map and diagram. It uses a React + TypeScript + Vite frontend with Cornerstone and a FastAPI service in `cv_agent/server.py`.

Current front-end interactions: shared Analysis/Annotation canvas; grouped annotation tool rail; reviewer workflow stack; clinician side tabs for Tools, Segmentation, Canals, Roots and Diagnosis; and a dismissible animated Findings popup with SVG icons. Clinician annotations retain Cornerstone geometry and per-item metadata on save/reopen. The current frontend commands are `npm.cmd --prefix cv_agent/web run build` and `npm.cmd --prefix cv_agent/web test` (3 frontend checks).

Verification boundary: a prior disposable-DICOM walkthrough checked mode switching. The newer popup and side tabs passed the production build, but no browser session could load API case data in the sandbox. The Python doctor-session test timed out at 30 seconds. A full upload/annotation/mask/save/reopen trial and endodontist review remain open. Do not carry forward the 2026-11-22 container test as evidence that the newer `cv_agent/` service was container-tested.
