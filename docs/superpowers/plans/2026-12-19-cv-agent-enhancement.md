# CV Agent Enhancement Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the canal agent (lead + cv-engineer subagents + host) measurably better and safer, starting with the ability to measure it.

**Architecture:** Add a trajectory/outcome eval harness first (nothing else can be judged without it). Then tighten the agent topology (typed subagent hand-offs, a separate verifier, calibrated abstention) and feed dentist traces back as verified lessons. Each phase after Phase 1 is its own plan, written when reached.

**Tech Stack:** Python 3.12 (`endo` env), deepagents, unittest (existing `cv_agent/tests/`), numpy.

---

## Research that shaped this (web, Dec 2026)

| Finding | Source | Applies to |
|---|---|---|
| Orchestrator + specialist subagents + a **separate synthesizer/verifier** that resolves cross-tool conflicts; an MLLM judge filters bad masks | [RadAgents](https://arxiv.org/pdf/2509.20490v3) | Add a verifier role distinct from the lead |
| Agent-to-agent traffic as **typed Request/Response**, not free text; domain-specialist multi-agents beat a single agent | [Training-free neuro-radiology agents](https://arxiv.org/html/2604.16729v1) | cv-engineer hand-off (`valid_report` is text-parsed today) |
| Verification/tester agents in a layer **independent** of the generator; capped repair loops | [AutoMedImg](https://arxiv.org/pdf/2608.29016) (preprint, unreviewed) | Keep host checks outside agent control (already true) |
| Subagents = context quarantine; they see only the delegated task, parent gets only the result; Deep Agents has an eval suite and LangSmith tracing | [Deep Agents subagents](https://docs.langchain.com/oss/python/deepagents/subagents) | Slim cv-engineer briefs; add trace-level evals |
| Explicit abstention and conformal calibration beat prompting for overconfidence; step-wise confidence matters for agents | [Knowing When to Abstain](https://arxiv.org/pdf/2601.12471), [TrustEHRAgent](https://arxiv.org/html/2508.19096v1) | `confidence_pct` is uncalibrated; add abstain + calibration |
| MB2 detection research is CBCT-based; no validated periapical hidden-canal model found | [CBCT MB2 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9777585/) | Hidden-canal output must stay labelled unvalidated |

Not adopted: the MASTER paper (3D ITK-SNAP skill induction), see earlier discussion.

## Phases

| # | Phase | Why this order | Plan |
|---|---|---|---|
| 1 | **Eval harness**: score agent canals against dentist `doctor.json` traces, plus trajectory cost stats | Every later change needs a number | detailed below |
| 2 | **Verified lessons**: replay a case with a new lesson, keep it only if error drops | Stops `AGENTS.md` filling with harmful lessons | own plan after Phase 1 |
| 3 | **Typed hand-offs**: cv-engineer returns a schema (canal id, verdict, evidence term, path), validated by code | Removes text parsing in `valid_report` | own plan |
| 4 | **Verifier role**: a fresh-context agent re-checks the final canals + plan against the numbers; cannot edit | RadAgents synthesizer pattern | own plan |
| 5 | **Calibration + abstention**: map `confidence_pct` to observed hit rate from Phase 1 data; below threshold the agent must say "unreadable" | Needs Phase 1 data | own plan |
| 6 | **Hidden-canal tracer**: per-family precision/recall on the gold set; retune `--min-agree`, drop families that add noise | Needs Phase 1 data | own plan |

Blocker to state plainly: the gold set is the dentist's own saved traces. `training_data/` has **none right now**, so Phases 2, 5 and 6 cannot be validated until the dentist has saved traces on enough cases (aim for 30+, patient-separated). Phase 1 builds the tool and works on any count.

## File structure (Phase 1)

- Create `cv_agent/eval/trace_metrics.py`: pure functions, no I/O. Distance between a predicted and a dentist centreline; per-case match of canals.
- Create `cv_agent/eval/run_eval.py`: loads `cases/*/result.json` + `doctor.json`, prints a table, writes `cv_agent/eval/last.json`.
- Create `cv_agent/tests/test_trace_metrics.py`: unit checks.
- Modify `Makefile` / `cv_agent/test.ps1` only if the existing test discovery misses the new test (check in Task 1 Step 2).

Data shapes (verified in `server.py` `Doctor`/`Trace` and `web/src/App.tsx`): dentist trace = `{"label": "C1", "points": [[x, y], ...]}`; agent canal = `{"id": "C1", "centreline": [[x, y], ...]}` in `result["canals"]`. Points are image pixels `(x, y)`.

---

### Task 1: Trace distance metric

**Files:**
- Create: `cv_agent/eval/__init__.py` (empty)
- Create: `cv_agent/eval/trace_metrics.py`
- Test: `cv_agent/tests/test_trace_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
"""Checks for canal trace scoring."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.trace_metrics import mean_distance, match_canals, score_case


class TraceMetricTests(unittest.TestCase):
    def test_identical_line_is_zero(self):
        line = [[0, 0], [0, 50], [0, 100]]
        self.assertAlmostEqual(mean_distance(line, line), 0.0, places=3)

    def test_parallel_offset_is_the_offset(self):
        a = [[0, 0], [0, 100]]
        b = [[5, 0], [5, 100]]
        self.assertAlmostEqual(mean_distance(a, b), 5.0, places=1)

    def test_apex_short_line_is_penalised_both_ways(self):
        full = [[0, 0], [0, 100]]
        short = [[0, 0], [0, 60]]
        self.assertGreater(mean_distance(short, full), 5.0)  # symmetric: the missing 40 px counts

    def test_match_pairs_nearest_and_reports_misses(self):
        agent = {"C1": [[0, 0], [0, 100]], "C2": [[40, 0], [40, 100]]}
        doctor = {"A": [[1, 0], [1, 100]]}
        pairs, missed, extra = match_canals(agent, doctor)
        self.assertEqual(pairs, [("C1", "A")])
        self.assertEqual(missed, [])
        self.assertEqual(extra, ["C2"])

    def test_score_case_counts_canals(self):
        result = {"canals": [{"id": "C1", "centreline": [[0, 0], [0, 100]]}]}
        doctor = {"traces": [{"label": "x", "points": [[2, 0], [2, 100]]},
                             {"label": "y", "points": [[60, 0], [60, 100]]}]}
        s = score_case(result, doctor)
        self.assertEqual((s["n_agent"], s["n_doctor"], s["n_missed"]), (1, 2, 1))
        self.assertAlmostEqual(s["mean_px"], 2.0, places=1)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `& "C:/Users/pierre bassily/miniconda3/envs/endo/python.exe" cv_agent/tests/test_trace_metrics.py`
Expected: FAIL, `ModuleNotFoundError: No module named 'eval.trace_metrics'`. Also run `make app-check -n` and check that it discovers `tests/test_*.py`; if not, add the file to the list it uses.

- [ ] **Step 3: Write the implementation**

```python
"""Score an agent canal against the dentist's trace. Distances are image pixels; convert with mm_per_px elsewhere."""
import numpy as np

MATCH_PX = 25.0  # a dentist canal and an agent canal further apart than this are different canals


def _resample(pts, n=100):
    p = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, seg[-1], n)
    return np.c_[np.interp(t, seg, p[:, 0]), np.interp(t, seg, p[:, 1])]


def mean_distance(a, b):
    """symmetric mean nearest-point distance (chamfer): a line that stops short is punished by the part it misses"""
    A, B = _resample(a), _resample(b)
    D = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
    return float((D.min(1).mean() + D.min(0).mean()) / 2)


def match_canals(agent, doctor):
    """agent, doctor: {name: points}. Greedy by distance. -> (pairs [(agent, doctor)], doctor names missed, agent names extra)"""
    cand = sorted((mean_distance(a, d), an, dn) for an, a in agent.items() for dn, d in doctor.items())
    pairs, ua, ud = [], set(), set()
    for dist, an, dn in cand:
        if dist <= MATCH_PX and an not in ua and dn not in ud:
            pairs.append((an, dn)); ua.add(an); ud.add(dn)
    return pairs, [d for d in doctor if d not in ud], [a for a in agent if a not in ua]


def score_case(result, doctor):
    """result.json + doctor.json -> counts and mean pixel error over matched canals (None if nothing matched)"""
    agent = {c["id"]: c["centreline"] for c in result.get("canals", []) if len(c.get("centreline", [])) > 1}
    gold = {t["label"] or f"t{i}": t["points"] for i, t in enumerate(doctor.get("traces", [])) if len(t["points"]) > 1}
    pairs, missed, extra = match_canals(agent, gold)
    errs = [mean_distance(agent[a], gold[d]) for a, d in pairs]
    return {"n_agent": len(agent), "n_doctor": len(gold), "n_missed": len(missed), "n_extra": len(extra),
            "mean_px": float(np.mean(errs)) if errs else None}
```

- [ ] **Step 4: Run the test and confirm it passes**

Run: `& "C:/Users/pierre bassily/miniconda3/envs/endo/python.exe" cv_agent/tests/test_trace_metrics.py`
Expected: `Ran 5 tests ... OK`

- [ ] **Step 5: Commit**

```bash
git add cv_agent/eval cv_agent/tests/test_trace_metrics.py
git commit -m "feat(eval): score agent canals against dentist traces"
```

### Task 2: Eval runner over saved cases

**Files:**
- Create: `cv_agent/eval/run_eval.py`

- [ ] **Step 1: Write the runner** (no new test: it is glue over Task 1, checked by running it)

```python
"""python cv_agent/eval/run_eval.py -> table of agent vs dentist canals over every case that has both files.
Patient data stays local: output holds case ids and numbers only."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.trace_metrics import score_case

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = os.path.join(HERE, "cases")


def main():
    rows = []
    for cid in sorted(os.listdir(CASES)) if os.path.isdir(CASES) else []:
        r, d = (os.path.join(CASES, cid, f) for f in ("result.json", "doctor.json"))
        if os.path.exists(r) and os.path.exists(d):
            rows.append({"case": cid, **score_case(json.load(open(r)), json.load(open(d)))})
    if not rows:
        sys.exit("no case has both result.json and doctor.json yet: save the dentist's traces first")
    print(f"{'case':<14}{'agent':>6}{'doctor':>7}{'missed':>7}{'extra':>6}{'mean px':>9}")
    for x in rows:
        print(f"{x['case']:<14}{x['n_agent']:>6}{x['n_doctor']:>7}{x['n_missed']:>7}{x['n_extra']:>6}"
              f"{'-' if x['mean_px'] is None else round(x['mean_px'], 1):>9}")
    e = [x["mean_px"] for x in rows if x["mean_px"] is not None]
    print(f"cases {len(rows)} | canals missed {sum(x['n_missed'] for x in rows)}/{sum(x['n_doctor'] for x in rows)} "
          f"| mean px {sum(e) / len(e):.1f}" if e else f"cases {len(rows)} | no matched canals")
    json.dump(rows, open(os.path.join(HERE, "eval", "last.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it**

Run: `& "C:/Users/pierre bassily/miniconda3/envs/endo/python.exe" cv_agent/eval/run_eval.py`
Expected today: exit message `no case has both result.json and doctor.json yet...` (no gold data). After the dentist saves traces on a case that has a run: one table row.

- [ ] **Step 3: Ignore the output and commit**

```bash
echo "cv_agent/eval/last.json" >> .gitignore
git add .gitignore cv_agent/eval/run_eval.py
git commit -m "feat(eval): run_eval table over cases with dentist traces"
```

### Task 3: Trajectory cost stats (does a change cost more for the same result?)

**Files:**
- Modify: `cv_agent/eval/run_eval.py`

The run budget already tracks turns, executions and elapsed time (`run_budget.py`, `sessions.py` journals). Before writing code, **read `cv_agent/sessions.py` and one `cases/<id>/runs/*/` journal** to find the exact field names for elapsed seconds, model turns, sandbox executions and refused calls. This step must be done by reading, because those names are not in this plan and guessing them would break the "no placeholders" rule.

- [ ] **Step 1:** Read `sessions.py` and a journal; write the field names into this plan under Task 3.
- [ ] **Step 2:** Add a failing test in `tests/test_trace_metrics.py` for a `run_cost(journal_events)` function using a 3-event fixture built from the real shape.
- [ ] **Step 3:** Implement `run_cost` in `eval/trace_metrics.py`; add its columns to the table.
- [ ] **Step 4:** Run the test, then the runner. Commit `feat(eval): trajectory cost columns`.

### Task 4: Baseline

- [ ] **Step 1:** Ask the dentist to save traces on N cases (target 30, different patients).
- [ ] **Step 2:** `run_eval.py`, copy the summary line into `cv_agent/docs/ARCHITECTURE.md` under a new "Baseline" heading with the date, model id (`REVIEW_MODEL`) and commit hash. Every later phase is judged against this line, on the same cases, with the same model.
- [ ] **Step 3:** Commit `docs: record eval baseline`.

---

## Self-review

- **Coverage:** research findings map to Phases 2-6; the one finding with no phase is MB2/CBCT, which is a caveat (keep hidden-canal output labelled unvalidated), not a task.
- **Placeholders:** Phases 2-6 are intentionally outlines (the scope-check rule says split independent subsystems into their own plans). Task 3 Step 1 is a read-then-fill step with the reason stated. Tasks 1, 2 and 4 are complete.
- **Type consistency:** `mean_distance`, `match_canals`, `score_case` are used with the same signatures in Tasks 1-3.
- **Known risk:** the gold set does not exist yet. Phase 1 code works with it empty, but no accuracy claim is possible until it does.
