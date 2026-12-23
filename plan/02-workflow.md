# Workflow

```mermaid
flowchart TD
  S[fused mask + tracer] --> M1
  subgraph M[Phase 1: masks, one root at a time]
    M1[engineer fixes outline] --> M2[anatomy checks]
    M2 -- redo --> M1
  end
  M2 -- accept --> T1
  subgraph T[Phase 2: traces, roots in parallel]
    T1[engineer draws] --> T2[endodontist critiques]
    T2 -- redo --> T1
    T2 -- accept --> T3[anatomy checks]
    T3 -- redo --> T1
  end
  T3 -- accept --> X[measure + export]
```

Masks come first because a mask change re-runs the tracer and replaces all traces.

## Per-root states

```mermaid
stateDiagram-v2
  [*] --> mask
  mask --> mask_check: record_mask
  mask_check --> engineer: accept or round 3
  mask_check --> mask: redo
  engineer --> endo: record_report
  endo --> anatomy: accept or round 3
  endo --> engineer: redo
  anatomy --> done: accept or round 3
  anatomy --> engineer: redo
  done --> [*]
```

## Gates, enforced in code

- A hand-in out of turn is refused.
- No canal edit while any root is in a mask state.
- Mask edits only in `mask`, inside the **tooth's** bounding box (a box round the canal ends would block pulp fixes).
- Before each mask edit the mask and tooth are copied. A failed retrace, a lost canal or a changed root count
  restores the copy.
- Mask changes are limited to 10% of the tooth **in total per run**, not per edit.
- From trace round 2 only `redo` canals are editable. A redo that loses more than 0.02 support or gains a check
  flag is restored.
- After round 3 the canal is exported as `flagged` with the open problem.
- Stop pressed: current masks, traces and measurements are still exported, marked `unreviewed`.
