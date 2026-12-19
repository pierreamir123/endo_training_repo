"""python cv_agent/eval/run_eval.py -> table of agent vs dentist canals over every case that has both files,
plus the cost of the case's latest run. Patient data stays local: output holds case ids and numbers only."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from eval.trace_metrics import run_cost, score_case

CASES = os.path.join(HERE, "cases")


def latest_cost(cid):
    logs = sorted(glob.glob(os.path.join(CASES, cid, "runs", "*", "events.jsonl")), key=os.path.getmtime)
    if not logs:
        return {"seconds": None, "calls": None, "steps": None}
    events = []
    for line in open(logs[-1], encoding="utf-8"):
        try:
            events.append(json.loads(line))
        except ValueError:  # a journal cut off mid-line by a restart
            pass
    return run_cost(events)


def main():
    rows = []
    for cid in sorted(os.listdir(CASES)) if os.path.isdir(CASES) else []:
        r, d = (os.path.join(CASES, cid, f) for f in ("result.json", "doctor.json"))
        if os.path.exists(r) and os.path.exists(d):
            rows.append({"case": cid, **score_case(json.load(open(r)), json.load(open(d))), **latest_cost(cid)})
    if not rows:
        sys.exit("no case has both result.json and doctor.json yet: save the dentist's traces first")
    f = lambda v: "-" if v is None else round(v, 1)  # noqa: E731
    print(f"{'case':<14}{'agent':>6}{'doctor':>7}{'missed':>7}{'extra':>6}{'mean px':>9}{'sec':>7}{'calls':>6}")
    for x in rows:
        print(f"{x['case']:<14}{x['n_agent']:>6}{x['n_doctor']:>7}{x['n_missed']:>7}{x['n_extra']:>6}"
              f"{f(x['mean_px']):>9}{f(x['seconds']):>7}{f(x['calls']):>6}")
    e = [x["mean_px"] for x in rows if x["mean_px"] is not None]
    print(f"cases {len(rows)} | canals missed {sum(x['n_missed'] for x in rows)}/{sum(x['n_doctor'] for x in rows)} "
          + (f"| mean px {sum(e) / len(e):.1f}" if e else "| no matched canals"))
    json.dump(rows, open(os.path.join(HERE, "eval", "last.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
