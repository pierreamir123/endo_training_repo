# Folder structure

Done **last** (task 9), as moves only, so logic changes and file moves never mix. Until then new files sit flat in
`cv_agent/`.

```text
cv_agent/
  server.py  paths.py
  app/       sessions  report  feedback
  team/      agent  team  roles  workspace  run_budget  orchestrator  agent_tools
             llm  model_output  classify  sandbox  Dockerfile.sandbox
  tracing/   review  review_checks
  masks/     segment  refine  denpar  fuse  sam  medsam  mask_review  mask_code  mask_evidence  mask_flood  mask_search
  metrics/   measure  export  plan
  skills/ memory/ web/ tests/ scripts/ eval/ docs/ cases/ training_data/ models/
```

`skills/`, `memory/`, `web/`, `cases/`, `training_data/`, `models/` do not move. The DenPAR weights go in
`models/denpar/` (git-ignored).

```mermaid
flowchart TD
  server --> app
  server --> team
  server --> masks
  team --> tracing
  team --> metrics
  app --> metrics
  metrics --> tracing
  tracing --> masks
```

`paths.py` holds `CV, REPO, SKILLS, MEMORY, CASES, TRAINING, MODELS, WEB_DIST`.
