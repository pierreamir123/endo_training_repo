# cv_agent plan: masks, traces, measurements

**Goal:** every run delivers masks, canal traces and measurements, worked out by one agent team per root,
with notes and images saved in the case folder and reused.

**Mask decision (December 2026):** tooth outlines come from the **DenPAR** model, pulp and every other class
from **PRNet**. See [04-masks.md](04-masks.md).

| File | Content |
|---|---|
| [01-architecture.md](01-architecture.md) | orchestrator, roles, tools, limits |
| [02-workflow.md](02-workflow.md) | two phases, states, gates |
| [03-folder-structure.md](03-folder-structure.md) | where code lives |
| [04-masks.md](04-masks.md) | DenPAR tooth + PRNet pulp fusion |
| [05-case-workspace.md](05-case-workspace.md) | notes, images, access rules |
| [06-measurements-exports.md](06-measurements-exports.md) | numbers and export files |
| [07-literature-and-skills.md](07-literature-and-skills.md) | evidence and skill text |
| [08-tasks.md](08-tasks.md) | build order with tests |
| [09-testing-risks.md](09-testing-risks.md) | checks and open risks |
| [10-frontend-rebuild.md](10-frontend-rebuild.md) | new dentist UI: problems, screen, tokens, tasks |

```mermaid
flowchart LR
  T0[0 save state] --> T1[1 mask fusion]
  T1 --> T2[2 measure] --> T3[3 export]
  T3 --> T4[4 gates] --> T5[5 skills] --> T6[6 workspace] --> T7[7 team] --> T8[8 wire run]
  T8 --> T9[9 folders] --> T10[10 docs]
```

## Limits that apply to everything here

- One film per tooth. Buccal and lingual cannot be told apart from it.
- No dentist and no ground truth for the shifted premolar films, so **accuracy on them cannot be measured**.
  Output is a draft for a dentist to check, never a validated result.
- This replaces the earlier single-file plan.
