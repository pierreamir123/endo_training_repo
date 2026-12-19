"""Measured facts for planning the root canal treatment of one analysed case, as markdown.
Everything here is computed from result.json + the PRNet mask, nothing is guessed:
  python cv_agent/plan.py <case dir>
The endodontist agent gets this text before it writes its plan, and decision.md carries it under the plan.
Typical sizes and the 1 mm safety margin are the usual textbook starting points, not a prescription."""
import json
import os
import sys

import cv2
import numpy as np

CLASS = {3: "root canal filling", 4: "crown / prosthesis", 5: "implant", 6: "filling", 9: "periapical radiolucency"}
NEAR = {3: 0, 4: 0, 5: 0, 6: 0, 9: 60}  # px around the tooth within which a class counts as "on this tooth"


def seen(d, r):
    """what the segmentation shows on or around the selected tooth: {class name: share of the tooth area, or px for lesions}"""
    suffix = "_ai" if r.get("mask_view") else ""
    mask = np.load(os.path.join(d, f"mask{suffix}.npy"))
    tooth = np.load(os.path.join(d, f"tooth{suffix}.npy")).astype(np.uint8)
    out = {}
    for k, name in CLASS.items():
        zone = cv2.dilate(tooth, np.ones((2 * NEAR[k] + 1,) * 2, np.uint8)) > 0 if NEAR[k] else tooth > 0
        n = int(((mask == k) & zone).sum())
        if n > 50:
            out[name] = n
    return out


def start_file(c):
    """typical first K-file for the canal, from what the tracer measured"""
    if c.get("narrow"):
        return "#06-#08 (narrow on the film: expect calcification, negotiate with a pre-curved small file and chelator)"
    return "#10-#15"


def curve_word(deg):
    return "straight" if deg < 5 else "moderate" if deg <= 20 else "severe"


def facts(d):
    with open(os.path.join(d, "result.json"), encoding="utf-8") as result_file:
        r = json.load(result_file)
    mm = r.get("mm_per_px")
    s = seen(d, r)
    lines = ["## Measured facts for the plan", ""]
    roots = ", ".join(f"{x.get('name')}: Vertucci {x.get('vertucci_type') or '-'} ({', '.join(x.get('canals', [])) or 'no canal'})"
                      for x in r.get("roots", []))
    lines.append(f"- Tooth: {'FDI ' + str(r['fdi']) if r.get('fdi') else 'FDI not given'}, {len(r.get('roots', []))} root(s), "
                 f"{len(r['canals'])} canal(s) traced. {roots}."
                 + ("" if mm else " No pixel size in this image, so lengths are in pixels only: calibrate before using them."))
    if "root canal filling" in s:
        lines.append("- An existing ROOT CANAL FILLING is on this tooth: this is probably a retreatment (gutta-percha removal, check for missed canals and for the quality of the old fill).")
    if "crown / prosthesis" in s:
        lines.append("- A CROWN or prosthesis covers the tooth: plan access through it or its removal, and check the margin for leakage.")
    if "filling" in s:
        lines.append("- A FILLING is on the tooth: look for recurrent decay under it and how close it lies to the pulp chamber before cutting access.")
    if "implant" in s:
        lines.append("- The segmentation shows an IMPLANT near this tooth: make sure the selection is a natural tooth.")
    if "periapical radiolucency" in s:
        lines.append("- The segmentation suggests a possible periapical radiolucency near the tooth. Inspect the original image and describe uncertainty. A clinician must assess the cause with the examination and pulp testing; the segmentation does not establish a diagnosis or treatment.")
    # a canal the agent redrew has no working length of its own: borrow the crown-to-orifice part from the others
    delta = [c["working_length_est_mm"] - c["length_mm"] for c in r["canals"] if c.get("working_length_est_mm") and c.get("length_mm")]
    extra = float(np.median(delta)) if delta else None
    wl = lambda c: (f"{c['working_length_est_mm']} mm" if c.get("working_length_est_mm") else  # noqa: E731
                    f"~{c['length_mm'] + extra:.1f} mm (from the other canals)" if extra is not None and c.get("length_mm") else "-")
    lines += ["", "| Canal | Root | Orifice (x, y px) | Length | Working length (est.) | Curve | Start file | Basis |", "|---|---|---|---|---|---|---|---|"]
    for c in r["canals"]:
        o = [int(v) for v in c["centreline"][0]]
        deg = c.get("schneider_deg") or 0
        lines.append(f"| {c['id']} | {c['root']} | {o[0]}, {o[1]} | {c.get('length_mm') or '-'} mm | "
                     f"{wl(c)} | "
                     f"{deg:.0f}° {curve_word(deg)} | {start_file(c)} | {c.get('kind')}, {c.get('confidence_pct')}% |")
    if mm and len(r["canals"]) > 1:
        ors = {c["id"]: np.asarray(c["centreline"][0], float) for c in r["canals"]}
        ids = list(ors)
        gaps = [f"{a}-{b} {np.linalg.norm(ors[a] - ors[b]) * mm:.1f} mm" for i, a in enumerate(ids) for b in ids[i + 1:]]
        lines += ["", "Orifice distances (for the access outline): " + ", ".join(gaps) + "."]
    lines += ["", "Working length is the radiographic length minus a safety margin: confirm it with an electronic apex locator and a "
              "working-length film. These numbers come from one 2-D view and are not clinically validated."]
    return "\n".join(lines)


if __name__ == "__main__":
    print(facts(sys.argv[1]))
