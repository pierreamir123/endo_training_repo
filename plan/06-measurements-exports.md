# Measurements and exports

Code computes every number. A canal the agent redraws today loses its working length and width; this fixes that.

```mermaid
flowchart LR
  A[final traces] --> M[measure.py]
  B[final masks] --> M
  P[mm per pixel] --> M
  M --> C[export.py]
  C --> F[(export/)]
```

| Field | How | Null when |
|---|---|---|
| `length_px`, `length_mm` | along the centreline | mm: no pixel size |
| `working_length_est_mm` | length + crown-to-orifice part taken from the tracer's canals (that value already has 0.5 mm taken off; **subtract nothing more**) | no pixel size or no tracer value |
| `schneider_deg`, `curvature` | `trace.schneider`; `<10` slight, `10-30` moderate, `>30` high | |
| `width_px` / `width_mm` at orifice, middle, apical | dark band at half depth across the trace | faint or under 2 px |
| `narrow` | width under about 8% of root width | width null |
| `support_pct`, `outline_gap_px` | `Reviewer.support`, `outline_gap` | |
| canal count, Vertucci, orifice distances | from canals and roots | |

| Export file | Content |
|---|---|
| `tooth_mask.png`, `pulp_mask.png` | final masks; originals untouched |
| `canal_mask.png` | one palette index per canal; widths are estimates |
| `traces.json` | per canal: root, points, status `reviewed` / `flagged` / `unreviewed`, why |
| `measurements.csv`, `.json` | the table above |

`decision.md` becomes a code-written report: flags, then the tables. `GET /api/cases/{id}/export.zip` downloads
`export/` and `agent/`.

One 2-D film: no number here is a clinical measurement.
