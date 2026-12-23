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


def run_cost(events):
    """events.jsonl rows of one run -> wall seconds (first to last timestamp), tool calls, steps"""
    t = [e["at_ms"] for e in events if "at_ms" in e]
    n = lambda k: sum(e.get("type") == k for e in events)  # noqa: E731
    return {"seconds": (max(t) - min(t)) / 1000 if t else 0.0, "calls": n("call"), "steps": n("step")}
