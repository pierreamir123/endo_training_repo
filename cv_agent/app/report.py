"""PDF report of one analysed case: HTML built here, printed by headless Edge (nothing leaves the machine).
python cv_agent/report.py <case dir> <out.pdf>"""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from html import escape
from pathlib import Path

import cv2
import numpy as np

VERDICTS = {None: "not reviewed yet", "two": "probably two canals", "one": "probably one wide canal", "unsure": "cannot tell on this view"}
BGR = {"visible": (132, 220, 61), "hidden": (67, 159, 255)}


def _img(bgr):
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


def _pts(p):
    return np.asarray(p, np.float32).round().astype(np.int32)


def _views(d, r):
    """(plain tooth, tooth with traces, {canal id: zoom on its two-canal stretch})"""
    plain = cv2.cvtColor(cv2.imread(os.path.join(d, "image.png"), 0), cv2.COLOR_GRAY2BGR)
    drawn = plain.copy()
    t = max(2, plain.shape[1] // 400)
    band = drawn.copy()
    for c in r["canals"]:
        if c.get("paired"):
            a, b = c["paired"]["edges"]
            cv2.fillPoly(band, [_pts(a + b[::-1])], (214, 43, 255))
    drawn = cv2.addWeighted(band, 0.35, drawn, 0.65, 0)
    for c in r["canals"]:
        p = _pts(c["centreline"])
        col = BGR.get(c["kind"], BGR["hidden"])
        cv2.polylines(drawn, [p], False, col, t, cv2.LINE_AA)
        cv2.putText(drawn, c["id"], tuple(int(x) for x in p[0] - (0, 4 * t)), 0, t * 0.45, col, t, cv2.LINE_AA)
        for line, lc in zip((c.get("paired") or {}).get("proposed") or [], ((255, 92, 255), (255, 229, 0))):
            cv2.polylines(drawn, [_pts(line)], False, lc, t, cv2.LINE_AA)

    def crop(im, pts, pad):
        lo = np.maximum(pts.min(0) - pad, 0).astype(int)
        hi = (pts.max(0) + pad).astype(int)
        return im[lo[1]:hi[1], lo[0]:hi[0]]

    every = np.vstack([np.asarray(c["centreline"]) for c in r["canals"]]) if r["canals"] else np.array([[0, 0], plain.shape[1::-1]])
    zooms = {c["id"]: _img(crop(drawn, np.vstack(c["paired"]["edges"]), 90)) for c in r["canals"] if c.get("paired")}
    return _img(crop(plain, every, 160)), _img(crop(drawn, every, 160)), zooms


def _v(x, unit=""):
    return "&ndash;" if x is None or x == "" else escape(f"{x}{unit}")


def build_html(d):
    r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    plain, drawn, zooms = _views(d, r)
    md = os.path.join(d, "decision.md")
    decision = open(md, encoding="utf-8").read() if os.path.exists(md) else "No agent decision for this case."
    stats = [("Tooth", r.get("tooth") or r.get("fdi") or "number not given"), ("Roots", r.get("root_count")), ("Canals", r.get("canal_count")),
             ("Tooth length", f"{r['tooth_length_mm']} mm" if r.get("tooth_length_mm") else "no pixel spacing"), ("View", r.get("projection"))]
    roots = "".join(f"<tr><td>{_v(x.get('name'))}</td><td>{_v(', '.join(x.get('canals') or []))}</td><td>{_v(x.get('vertucci_type'))}</td>"
                    f"<td>{_v(x.get('form'))}</td><td>{_v(x.get('curvature'))}</td><td>{_v(x.get('shape'))}</td></tr>" for x in r.get("roots") or [])
    canals = "".join(f"<tr><td><b>{_v(c['id'])}</b></td><td>{_v(c.get('kind'))}</td><td>{_v(c.get('length_mm'), ' mm')}</td>"
                     f"<td>{_v(c.get('working_length_est_mm'), ' mm')}</td><td>{_v(c.get('schneider_deg'), '&deg;').replace('&amp;', '&')}</td>"
                     f"<td>{_v(c.get('confidence_pct'), '%')}</td><td>{_v(c.get('confidence_basis'))}</td></tr>" for c in r["canals"])
    two = "".join(f"""<div class="two"><img src="{zooms[c['id']]}"><div><h3>{escape(c['id'])}: {VERDICTS.get(c['paired'].get('verdict'), '?')}</h3>
      <p>{escape(c['paired'].get('reason') or 'Double-width dark band with two darker lines inside.')}</p>
      <p>Confirm with a second film, tube shifted about 20&deg; (SLOB rule), or CBCT if it would change treatment.
      This finding does not change the canal count above.</p></div></div>""" for c in r["canals"] if c.get("paired"))
    found = ["possible apical radiolucency" if k == "apical_periodontitis" else k.replace("_", " ")
             for k, v in (r.get("findings") or {}).items() if v is True]
    breaks = "".join(f"<li>{_v(b.get('kind'))}</li>" for b in r.get("fast_breaks") or [])
    prob = "".join(f"<tr><td>{escape(str(n))}</td><td>{round(100 * p)}%</td></tr>" for n, p in ((r.get("canal_count_probability") or {}).get("distribution") or {}).items())
    cid = os.path.basename(os.path.abspath(d))
    status = {"reviewed": "AI review submitted", "flagged": "AI review finished with flagged canals: check them",
              "pending_retrace": "Mask changed. Traces are from the previous mask."}.get(
        r.get("review_status"), "No completed AI review recorded")
    return f"""<!doctype html><meta charset="utf-8"><title>Canal report {escape(cid)}</title><style>
@page {{ size: A4; margin: 14mm; }}
body {{ font: 10.5pt/1.45 Segoe UI, sans-serif; color: #17202b; margin: 0; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
header {{ border-bottom: 3px solid #1593a5; padding-bottom: 6px; display: flex; justify-content: space-between; align-items: end; }}
h1 {{ font-size: 19pt; margin: 0; }} header span {{ color: #5b6675; font-size: 9pt; }}
h2 {{ font-size: 12pt; color: #0e6d7a; margin: 16px 0 6px; break-after: avoid; }} h3 {{ font-size: 11pt; margin: 0 0 4px; color: #a0108a; }}
.stats {{ display: flex; gap: 8px; margin: 12px 0; }}
.stats div {{ flex: 1; background: #f0f5f7; border-radius: 6px; padding: 6px 9px; font-weight: 600; }}
.stats small {{ display: block; font-weight: 400; color: #5b6675; font-size: 8pt; }}
.views {{ display: flex; gap: 10px; }} figure {{ flex: 1; margin: 0; text-align: center; }}
figure img {{ max-width: 100%; max-height: 105mm; border-radius: 6px; }} figcaption {{ font-size: 8pt; color: #5b6675; }}
table {{ border-collapse: collapse; width: 100%; font-size: 9pt; }}
th, td {{ text-align: left; padding: 5px 6px; border-bottom: 1px solid #dde3e9; vertical-align: top; }} th {{ background: #f0f5f7; }}
.two {{ display: flex; gap: 12px; border: 2px solid #e522c0; border-radius: 8px; padding: 10px; background: #fff3fc; break-inside: avoid; margin-bottom: 8px; }}
.two img {{ width: 58mm; max-height: 85mm; object-fit: contain; border-radius: 5px; }} .two p {{ margin: 5px 0; }}
pre {{ white-space: pre-wrap; font: 9pt/1.45 Segoe UI, sans-serif; background: #f7f9fb; border-radius: 6px; padding: 10px; }}
.warn {{ margin-top: 16px; background: #fff6df; border-left: 4px solid #f0b429; padding: 8px 10px; font-size: 9pt; }}
</style>
<header><h1>Root canal analysis</h1><span>Case {escape(cid)} &middot; {date.today():%d %B %Y}</span></header>
<p><strong>{status}</strong></p>
<div class="stats">{''.join(f'<div><small>{k}</small>{_v(v)}</div>' for k, v in stats)}</div>
<div class="views"><figure><img src="{plain}"><figcaption>X-ray</figcaption></figure>
<figure><img src="{drawn}"><figcaption>Traced canals (green visible, orange hidden{', magenta possible two canals' if two else ''})</figcaption></figure></div>
{'<h2>Possible two canals in one root</h2>' + two if two else ''}
<h2>Roots</h2><table><tr><th>Root</th><th>Canals</th><th>Vertucci</th><th>Form</th><th>Curvature</th><th>Apex</th></tr>{roots}</table>
<h2>Canals</h2><table><tr><th>Canal</th><th>Kind</th><th>Length</th><th>Working length (est.)</th><th>Schneider</th><th>Confidence</th><th>Based on</th></tr>{canals}</table>
{'<h2>Number of canals</h2><table><tr><th>Canals</th><th>Probability</th></tr>' + prob + '</table>' if prob else ''}
<h2>Other findings</h2><p>Seen on the segmentation: {escape(', '.join(found)) or 'nothing flagged'}.</p>{'<ul>' + breaks + '</ul>' if breaks else ''}
<h2>Agent's notes</h2><pre>{escape(decision)}</pre>
<div class="warn">Produced by software and an AI model from one 2-D radiograph. Not clinically validated, and not a diagnosis.
Confidence values are scores, not measured accuracy. A dentist must check every finding.</div>"""


def pdf(d, out):
    edge = shutil.which("msedge") or next((p for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                                                        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe") if os.path.exists(p)), None)
    if not edge:
        raise RuntimeError("Microsoft Edge is needed to print the PDF")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        page = Path(t, "report.html")
        page.write_text(build_html(d), encoding="utf-8")
        subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run", f"--user-data-dir={Path(t, 'edge')}",
                        f"--print-to-pdf={os.path.abspath(out)}", page.as_uri()], capture_output=True, timeout=90)
    if not os.path.exists(out) or os.path.getsize(out) < 1000:
        raise RuntimeError("Edge did not produce the PDF")
    return out


if __name__ == "__main__":
    print(pdf(sys.argv[1], sys.argv[2]))
