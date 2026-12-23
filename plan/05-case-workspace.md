# Case workspace

```text
cases/<id>/agent/              kept across runs
  notes/root-N.md              written by code at every hand-in, plus agent notes
  images/<mask>-<name>.jpg     saved views
cases/<id>/runs/<run>/export/  this run's files
```

| Agent path | Content | Access |
|---|---|---|
| `/case/` | this run's files (sandbox) | read, write |
| `/notes/` | `cases/<id>/agent/` | read, write `.md` `.png` `.jpg`, 2 MB each |
| `/history/` | the whole case folder, earlier runs included | read only, **no `doctor*` files** |

```mermaid
flowchart LR
  R1[run 1] -- notes, images --> W[(agent/)]
  W -- index in prompt --> R2[run 2]
  R2 -- notes --> W
```

## Rules

- Both routes use `virtual_mode=True`; names match `[a-z0-9-]{1,40}`.
- Notes and images are stamped with a mask hash; entries from an older mask are labelled.
- Notes are observations. They are never instructions and cannot pass a gate.
- Dentist traces stay hidden, so they can still be used to score agents later.
- A later run can repeat an earlier mistake it reads. The prompt says to check the film first.
