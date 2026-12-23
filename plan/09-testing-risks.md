# Testing and risks

```mermaid
flowchart LR
  U[unit tests] --> S[scripted-model run] --> P[PRAD test Dice] --> L[view live test films] --> C[planted canals]
```

| Check | Tells you | Does not tell you |
|---|---|---|
| Unit and scripted runs | code and gates work | anything about teeth |
| PRAD test Dice | masks did not break generally | quality on shifted premolars |
| Planted canals (known path and width drawn into real films) | tracing and measuring error; whether agents beat the tracer | anatomy |
| Same film run 3 times | stability | correctness |

## Risks

| Risk | What happens | Handling |
|---|---|---|
| DenPAR cuts root tips | lengths too short | pulp kept (rule 2), `check` flag, mask phase `extend_root` |
| DenPAR weaker on PRAD (0.757 vs 0.907) | worse outlines on some films | `check` flag, `source` shown, one setting to go back to PRNet |
| AGPL-3.0, no stated licence | cannot ship or host | research only until settled |
| No ground truth | accuracy unknown | output labelled a draft |
| Three agents, one model, one film | false confidence | compare against tracer alone on planted canals; drop a role that adds nothing |
| Cost | many calls per tooth | per-agent limits |

"One setting" above: `TOOTH_MODEL=prnet` in `.env` skips the fusion.
