"""Every number about a canal, computed by code (plan/06-measurements-exports.md). One 2-D film: estimates only."""
import functools
import importlib.util
import os

import numpy as np
from scipy import ndimage as ndi

from paths import SKILLS

MARGIN_MM = 0.5  # the tracer's working-length margin
HALF = 25        # px searched each side of the trace for the canal walls
FAINT = 8        # gray levels: less contrast than this has no measurable width
NARROW = 0.08    # canal / root width under this: possible calcification (trace.canal_ratios)


@functools.cache
def _trace():
    p = os.path.join(SKILLS, "canal-trace", "trace.py")
    spec = importlib.util.spec_from_file_location("canal_trace", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def curve_word(deg):
    return "slight" if deg < 10 else "moderate" if deg <= 30 else "high"


def resample(points, step=1.0):
    p = np.asarray(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], float(s[-1])


def crown_px(qc, mmpp):
    """{root: px from crown to orifice} out of the tracer's own canals, before anyone redraws them"""
    out = {}
    for c in qc["canals"]:
        wl = c.get("working_length_est_mm")
        if mmpp and wl is not None:
            out.setdefault(c["root"], []).append(max(0.0, (wl + MARGIN_MM) / mmpp - c["length_px"]))
    return {k: float(np.median(v)) for k, v in out.items()}


def _profile(img, p, n, offsets, order):
    q = p[:, None] + offsets[None, :, None] * n[:, None]
    return ndi.map_coordinates(img.astype(float), [q[..., 1], q[..., 0]], order=order, mode="nearest")


def canal(gray, tooth, points, mmpp, crown_px=None):
    """points [[x, y], ...] orifice -> apex"""
    p, length = resample(points)
    t = np.gradient(p, axis=0)
    n = np.c_[-t[:, 1], t[:, 0]] / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
    offs = np.arange(-HALF, HALF + 1.0)
    prof = _profile(gray, p, n, offs, 1)
    inside = _profile(tooth, p, n, np.arange(-200.0, 201.0), 0) > 0.5
    widths, ratios = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for i, row in enumerate(prof):
        mid = HALF - 3 + int(np.argmin(row[HALF - 3:HALF + 4]))  # the dark centre next to the drawn line
        left, right = row[:mid + 1], row[mid:]
        wall = min(left.max(), right.max())
        if wall - row[mid] < FAINT:
            continue
        light = row > (wall + row[mid]) / 2
        a = np.flatnonzero(light[:mid])
        b = np.flatnonzero(light[mid:])
        if len(a) and len(b):
            widths[i] = mid + b[0] - a[-1] - 1
            out_l, out_r = np.flatnonzero(~inside[i, :201][::-1]), np.flatnonzero(~inside[i, 200:])
            root = (out_l[0] if len(out_l) else 200) + (out_r[0] if len(out_r) else 200)
            if root:
                ratios[i] = widths[i] / root
    thirds = dict(zip(("orifice", "middle", "apical"), np.array_split(widths, 3)))
    wpx = {k: round(float(np.nanmedian(v)), 1) if np.isfinite(v).mean() >= 0.5 else None for k, v in thirds.items()}
    wpx = {k: None if v is not None and v < 2 else v for k, v in wpx.items()}
    mm = (lambda px: round(px * mmpp, 2)) if mmpp else (lambda px: None)
    deg = round(_trace().schneider(p), 1)
    return {
        "length_px": round(length, 1), "length_mm": mm(length),
        "working_length_est_mm": round(mm(length + crown_px) - MARGIN_MM, 2) if mmpp and crown_px is not None else None,
        "schneider_deg": deg, "curvature": curve_word(deg),
        "width_px": wpx, "width_mm": {k: None if v is None else mm(v) for k, v in wpx.items()},
        "narrow": bool(np.nanmedian(ratios) < NARROW) if any(v is not None for v in wpx.values()) else None,
    }


def sync(review):
    """write the measured numbers into the current result -> the rows of tooth()"""
    rows = tooth(review)
    for c, row in zip(review.result["canals"], rows):
        c.update({k: row[k] for k in ("length_px", "length_mm", "working_length_est_mm", "schneider_deg")})
    return rows


def tooth(review):
    """one row per canal of a Reviewer's current result"""
    rows = []
    for c in review.result["canals"]:
        m = canal(review.gray, review.tooth, c["centreline"], review.mmpp, review.crown_px.get(c["root"]))
        m.update(id=c["id"], root=c["root"], support_pct=round(100 * review.support(c["centreline"])),
                 outline_gap_px=review.outline_gap(c))
        rows.append(m)
    return rows
