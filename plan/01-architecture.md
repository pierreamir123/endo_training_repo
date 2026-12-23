# Architecture

```mermaid
flowchart TB
  U[Upload] --> P[PRNet + GMM refine<br/>pulp and other classes]
  U --> D[DenPAR ONNX<br/>one mask per tooth]
  P --> F[fuse] 
  D --> F
  F --> S[dentist or user picks a tooth] --> TR[tracer]
  TR --> O((Orchestrator<br/>deep agent))
  O --> E[engineer-root-N]
  O --> N[endodontist-root-N]
  O --> A[anatomy-root-N]
  E & N & A <--> W[(case workspace)]
  O --> M[measure + export<br/>code only]
```

| Agent | Does | Edits | Tools (all also `read_file`, `ls`) | Skills |
|---|---|---|---|---|
| orchestrator | starts subagents, follows state | nothing | `task`, `write_todos`, `case_status`, `look` | none |
| `engineer-root-N` | fixes outline, draws canals | masks near its tooth; traces of root N | `edit_mask`, `extend_root`, `retrace`, `record_mask`, canal tools, `record_report`, `execute`, `save_image`, `write_file` | cv-engineer, canal-trace, trace-lab, trace-edit, root-measurement |
| `endodontist-root-N` | critiques traces, judges paired canals | nothing | `look`, `evidence`, `check_two_canals`, `judge_two_canals`, `record_review`, `save_image`, `write_file` | endo-critique, two-canals, apical-radiograph, periapical-reading |
| `anatomy-root-N` | checks mask, traces, numbers | nothing | `look`, `evidence`, `measurements`, `record_mask_review`, `record_anatomy`, `save_image`, `write_file` | root-anatomy, root-measurement, dental-radiology, periapical-reading |

## Cost bounds

No run time limit. Each subagent at most 4 calls per phase. Orchestrator 40 turns. Turns per call: engineer 20,
endodontist 10, anatomy 8; the last three are kept for handing in.

The three agents share one model and one film, so their agreement is weak evidence, not three opinions.
