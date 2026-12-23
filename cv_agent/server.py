"""Backend for the dentist UI (React + Cornerstone in web/).   python cv_agent/server.py -> http://127.0.0.1:7861

POST /api/cases                      upload .dcm/.jpg/.png -> segment; returns size, spacing, classes
GET  /api/cases/{id}/image.dcm       anonymous DICOM of the pixels only (what Cornerstone displays)
GET  /api/cases/{id}/mask.png        colour segmentation layer (transparent background)
POST /api/cases/{id}/select          {"teeth": [ids]} -> union outline of the clicked tooth instances
GET  /api/cases/{id}/maps/{file}     the agent's image outputs (one tab each in the UI)
GET  /api/cases/{id}/layers/{file}   RGBA overlays in X-ray space (method maps, canal probability)
POST /api/cases/{id}/run             {"mode": "agent"|"quick", "fdi", "projection"} -> live event stream (SSE)
GET  /api/status                     docker / reviewer model / Gemini key
POST /api/cases/{id}/doctor          the dentist's traces + diagnosis (GET /api/doctor/{id} reads them back)
POST /api/cases/{id}/feedback        {"verdict": "approve"|"correct", "corrections": {...}, "comment"}
Bound to localhost. Configured reviewers can receive image crops and text.
"""
import io
import zipfile
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import functools
import threading
import time
from pathlib import Path
from typing import Literal
from app import sessions
import uuid

import cv2
import numpy as np
import pydicom
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.pixels import apply_modality_lut, apply_voi_lut
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from team import agent
from masks import denpar
from app import feedback
from app import report
from team import workspace
from masks.fuse import fuse
from team.llm import load_env
from masks.refine import refine
from tracing.review import Reviewer
from masks.segment import NAMES, segment_probs

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("canal_trace", os.path.join(agent.SKILLS, "canal-trace", "trace.py"))
canal_trace = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(canal_trace)
PAL = agent.mask_review.PALETTE
MAX_UPLOAD = 30 * 1024 * 1024
_gpu = threading.Lock()  # one PRNet at a time: segment.py reseeds the global RNG per inference, and the GPU has 6 GB
app = FastAPI(title="Endo CV agent")


@app.middleware("http")
async def revalidate_page(request, call_next):
    """A cached index.html keeps serving the old UI after a rebuild."""
    response = await call_next(request)
    if request.url.path == "/":
        response.headers["Cache-Control"] = "no-cache"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _case(cid):
    return str(sessions.resolve(agent.CASES, cid))


def mutable(fn):
    @functools.wraps(fn)
    def guarded(cid, *args, **kwargs):
        with sessions.lock:
            if "-" in cid or cid in sessions.jobs:
                raise HTTPException(409, "Archived or running case. Reopen the current case after analysis.")
            return fn(cid, *args, **kwargs)
    return guarded


def _output(cid):
    folder = sessions.current(Path(_case(cid)))
    if (folder / "expired.json").exists():
        raise HTTPException(409, "Analysis expired before completion")
    if not sessions.has_output(folder):
        raise HTTPException(409, "No analysis for this selection")
    return str(folder)


def _write_mask_png(d, mask):
    rgba = np.dstack([PAL[mask], np.where(mask > 0, 110, 0).astype(np.uint8)])
    cv2.imwrite(os.path.join(d, "mask.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))


def _write_changes(d, mask, model_mask):
    """map of everything that differs from the raw model: green = became pulp, red = lost pulp, yellow = any other class.
    Covers the GMM refinement and the dentist's corrections alike."""
    diff = np.zeros(mask.shape + (4,), np.uint8)
    diff[(mask == 7) & (model_mask != 7)] = (60, 230, 90, 230)
    diff[(mask != 7) & (model_mask == 7)] = (240, 70, 70, 230)
    diff[(mask != model_mask) & ~(diff[..., 3] > 0)] = (250, 210, 60, 200)
    cv2.imwrite(os.path.join(d, "mask_changes.png"), cv2.cvtColor(diff, cv2.COLOR_RGBA2BGRA))


def _teeth_meta(teeth):
    return [{"id": i, "outline": _outline(teeth == i), "area_px": int((teeth == i).sum()),
             "centroid": np.argwhere(teeth == i).mean(0)[::-1].round(1).tolist()}
            for i in range(1, int(teeth.max()) + 1)]


def _write_dicom(pixels, spacing, path):
    """pixels only, no patient data: a fresh Secondary Capture DICOM Cornerstone can always decode"""
    bits = 16 if pixels.max() > 255 else 8
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.Modality, ds.PatientName, ds.PatientID = "IO", "Anonymous", "anon"
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = bits, bits, bits - 1, 0
    if spacing:
        ds.PixelSpacing = [spacing, spacing]
    lo, hi = float(pixels.min()), float(pixels.max())
    ds.WindowCenter, ds.WindowWidth = (lo + hi) / 2, max(hi - lo, 1)
    ds.PixelData = pixels.astype(np.uint16 if bits == 16 else np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)


@app.post("/api/cases")
def create_case(file: UploadFile = File(...)):
    # plain def: FastAPI runs it in its threadpool, so segmentation does not freeze running SSE streams
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file over 30 MB")
    cid = uuid.uuid4().hex[:10]
    d = os.path.join(agent.CASES, cid)
    os.makedirs(d)
    try:
        spacing = None
        if (file.filename or "").lower().endswith(".dcm"):
            src = os.path.join(d, "upload.dcm")
            open(src, "wb").write(data)
            ds = pydicom.dcmread(src)
            px = apply_modality_lut(ds.pixel_array, ds)  # stored values -> real units (RescaleSlope / Intercept)
            if "VOILUTSequence" in ds or "WindowCenter" in ds:  # the sensor's own display window, when it gives one
                px = apply_voi_lut(px, ds)
            px = px.astype(np.float32)
            if ds.get("PhotometricInterpretation") == "MONOCHROME1":
                px = px.max() - px
            lo, hi = np.percentile(px, (0.5, 99.5))  # one hot or dead pixel must not set the dynamic range
            if hi > lo:
                px = np.clip(px, lo, hi)
            px = px - px.min()  # the preview DICOM below is unsigned 16 bit
            sp = ds.get("PixelSpacing") or ds.get("ImagerPixelSpacing")
            spacing = float(sp[0]) if sp else None
            os.remove(src)  # keep only the anonymous copy below
        else:
            px = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if px is None:
                raise ValueError("not an image")
            px = px.astype(np.float32)
        gray8 = ((px - px.min()) / max(float(px.max() - px.min()), 1e-6) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(d, "image.png"), gray8)
        _write_dicom(px.round().astype(np.uint16), spacing, os.path.join(d, "image.dcm"))
        with _gpu:
            model_mask, probs = segment_probs(os.path.join(d, "image.png"))
        mask, refine_stats = refine(gray8, probs)  # GMM fusion beside the model (see refine.py); analysis uses it
        load_env()
        found = [] if os.environ.get("TOOTH_MODEL") == "prnet" else denpar.teeth(gray8)
        mask, teeth, tooth_info = fuse(mask, found, canal_trace.tooth_instances)  # DenPAR outlines, PRNet pulp
        np.save(os.path.join(d, "mask.npy"), mask)
        np.save(os.path.join(d, "mask_model.npy"), model_mask)
        for name, mk in (("mask.png", mask), ("mask_model.png", model_mask)):
            rgba = np.dstack([PAL[mk], np.where(mk > 0, 110, 0).astype(np.uint8)])
            cv2.imwrite(os.path.join(d, name), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        _write_changes(d, mask, model_mask)
        # only a byte-for-byte copy of a dataset image may go to a cloud classifier (see classify.py)
        ref = os.path.join(feedback.REPO, "dataset", "image", os.path.basename(file.filename or "-"))
        if os.path.isfile(ref) and open(ref, "rb").read() == data:
            open(os.path.join(d, "public"), "w").close()
        np.save(os.path.join(d, "teeth.npy"), teeth)
    except Exception as e:  # unreadable upload: say so, keep nothing
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, f"could not read the file: {e}")
    meta = {"id": cid, "width": int(gray8.shape[1]), "height": int(gray8.shape[0]), "mm_per_px": spacing,
            "classes": [NAMES[c] for c in sorted(set(np.unique(mask).tolist()) - {0})],
            "legend": {NAMES[i]: "#%02x%02x%02x" % tuple(PAL[i]) for i in range(1, len(NAMES))},
            "refine": refine_stats, "tooth_info": tooth_info, "public": os.path.exists(os.path.join(d, "public"))}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    return meta | {"teeth": _teeth_meta(teeth)}


def _outline(m):
    """largest outer contour of a binary mask, simplified to ~2 px, as [[x, y], ...]"""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.approxPolyDP(max(cs, key=cv2.contourArea), 2.0, True)[:, 0, :].tolist() if cs else []


@app.get("/api/cases/{cid}/report.pdf")
def report_pdf(cid: str):
    d = _output(cid)
    if not os.path.exists(os.path.join(d, "result.json")):
        raise HTTPException(409, "analyse the tooth first")
    out = os.path.join(d, "report.pdf")
    try:
        report.pdf(d, out)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        raise HTTPException(500, str(e))
    return FileResponse(out, media_type="application/pdf", filename=f"canal-report-{cid}.pdf")


@app.get("/api/cases/{cid}/export.zip")
def export_zip(cid: str):
    """masks, traces and measurements of the run, plus the agents' notes and saved views"""
    d = _output(cid)
    if not os.path.isdir(os.path.join(d, "export")):
        raise HTTPException(409, "run the agent first")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, root in (("export", os.path.join(d, "export")), ("agent", os.path.join(workspace.case_dir(d), "agent"))):
            for path, _, files in os.walk(root):
                for f in files:
                    full = os.path.join(path, f)
                    z.write(full, os.path.join(name, os.path.relpath(full, root)))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="canals-{cid}.zip"'})


@app.get("/api/cases/{cid}/{name}")
def case_file(cid: str, name: str):
    if name not in ("image.dcm", "image.png", "mask.png", "mask_model.png", "mask_changes.png", "mask_ai.png", "overlay.png"):
        raise HTTPException(404)
    p = os.path.join(_output(cid) if name in ("overlay.png", "mask_ai.png") else _case(cid), name)
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="application/dicom" if name.endswith(".dcm") else "image/png")


@app.get("/api/cases/{cid}/{kind}/{file}")
def map_file(cid: str, kind: str, file: str):
    """maps/ = straightened-root images (tabs); layers/ = RGBA overlays in X-ray space. PNG, file name only."""
    if kind not in ("maps", "layers"):
        raise HTTPException(404)
    p = os.path.join(_output(cid), kind, os.path.basename(file))
    if not p.endswith(".png") or not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, media_type="image/png")


class Select(BaseModel):
    teeth: list[int]


@app.post("/api/cases/{cid}/select")
@mutable
def select(cid: str, body: Select):
    """union of the clicked tooth instances (shift+click joins pieces of one tooth)"""
    d = _case(cid)
    if not body.teeth:
        sessions.detach(Path(d))
        for name in ("tooth.npy", "selection.json"):
            (Path(d) / name).unlink(missing_ok=True)
        return {"teeth": [], "outlines": [], "pulp_outlines": []}
    teeth = np.load(os.path.join(d, "teeth.npy"))
    ids = sorted({i for i in body.teeth if 1 <= i <= int(teeth.max())})
    if not ids:
        raise HTTPException(400, "click a tooth")
    tooth = np.isin(teeth, ids)
    sessions.detach(Path(d))
    np.save(os.path.join(d, "tooth.npy"), tooth.astype(np.uint8))
    sessions.write(Path(d) / "selection.json", {"teeth": ids})
    return selection_data(d, ids, tooth)


def selection_data(d, ids, tooth):
    cs, _ = cv2.findContours(tooth.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pulp = tooth & (np.load(os.path.join(d, "mask.npy")) == 7)  # pulp is part of the tooth; drawn on its own too
    pc, _ = cv2.findContours(pulp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    simp = lambda cs_: [cv2.approxPolyDP(c, 2.0, True)[:, 0, :].tolist() for c in cs_ if cv2.contourArea(c) > 20]  # noqa: E731
    return {"teeth": ids, "outlines": simp(cs), "pulp_outlines": simp(pc), "area_px": int(tooth.sum()),
            "pulp_px": int(pulp.sum())}


class Paint(BaseModel):
    label: int                              # class id to paint (0 = background ... 9), as in the dataset
    polygon: list[tuple[float, float]]      # image pixels, closed automatically


def _edits(d):
    p = os.path.join(d, "mask_edits.json")
    return json.load(open(p)) if os.path.exists(p) else []


def _replay(d, edits):
    """mask.npy = the untouched mask (mask_auto.npy) + the dentist's paint edits, in order. Undo/reset just replay fewer.
    Tooth ids can change, so the old selection and its analysis no longer match: the dentist selects again."""
    sessions.detach(Path(d))
    auto = os.path.join(d, "mask_auto.npy")
    if not os.path.exists(auto):
        shutil.copy(os.path.join(d, "mask.npy"), auto)  # first edit: keep the model + GMM mask as it was
    mask = np.load(auto).copy()
    for e in edits:
        cv2.fillPoly(mask, [np.round(e["polygon"]).astype(np.int32)], int(e["label"]))
    np.save(os.path.join(d, "mask.npy"), mask)
    _write_mask_png(d, mask)
    if os.path.exists(os.path.join(d, "mask_model.npy")):
        _write_changes(d, mask, np.load(os.path.join(d, "mask_model.npy")))
    teeth = canal_trace.tooth_instances(mask)
    np.save(os.path.join(d, "teeth.npy"), teeth)
    json.dump(edits, open(os.path.join(d, "mask_edits.json"), "w"))
    for stale in ("tooth.npy", "selection.json"):
        if os.path.exists(os.path.join(d, stale)):
            os.remove(os.path.join(d, stale))
    meta = Path(d) / "meta.json"
    if meta.exists():
        classes = [NAMES[c] for c in sorted(set(np.unique(mask).tolist()) - {0})]
        sessions.write(meta, sessions.read(meta) | {"classes": classes})
    return {"edits": len(edits), "teeth": _teeth_meta(teeth)}


@app.post("/api/cases/{cid}/mask")
@mutable
def paint_mask(cid: str, body: Paint):
    """the dentist paints a class over a polygon: their correction of the segmentation (a real label, unlike the AI's)"""
    d = _case(cid)
    if not 0 <= body.label < len(NAMES):
        raise HTTPException(400, f"label must be 0..{len(NAMES) - 1}")
    if len(body.polygon) < 3:
        raise HTTPException(400, "a region needs at least three points")
    h, w = np.load(os.path.join(d, "mask.npy")).shape
    poly = [[min(max(x, 0), w - 1), min(max(y, 0), h - 1)] for x, y in body.polygon]
    return _replay(d, _edits(d) + [{"label": body.label, "polygon": poly}])


class SamClick(BaseModel):
    points: list[tuple[float, float]]
    labels: list[int]  # 1 = inside the region, 0 = outside


@app.post("/api/cases/{cid}/mask/sam")
def sam_mask(cid: str, body: SamClick):
    """SAM 2.1 proposes a region from the dentist's clicks. Preview only: nothing is saved until Apply -> paint_mask."""
    if not body.points or len(body.points) != len(body.labels) or len(body.points) > 30:
        raise HTTPException(400, "1 to 30 points, one label each")
    from masks import sam  # lazy: loads the model on the first click
    m = sam.predict(os.path.join(_case(cid), "image.png"), body.points, body.labels).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # ponytail: outer contours, holes dropped
    return {"polygons": [cv2.approxPolyDP(c, 1.0, True)[:, 0, :].tolist() for c in cs if cv2.contourArea(c) > 20]}


@app.post("/api/cases/{cid}/mask/{action}")
@mutable
def undo_mask(cid: str, action: str):
    d = _case(cid)
    if action not in ("undo", "reset"):
        raise HTTPException(404)
    return _replay(d, _edits(d)[:-1] if action == "undo" else [])


class Snap(BaseModel):
    points: list[tuple[float, float]]


_snappers = {}  # case id -> (result.json mtime, Reviewer): the cost map is built once, so a dragged vertex answers fast


@app.post("/api/cases/{cid}/trace/snap")
@mutable
def snap_trace(cid: str, body: Snap):
    """live-wire for the dentist's editor: the path through these waypoints along the darkest line (same snap the AI uses)"""
    d = _output(cid)
    rp = os.path.join(d, "result.json")
    if not os.path.exists(rp) or not os.path.exists(os.path.join(d, "tooth.npy")):
        raise HTTPException(409, "run an analysis first: there is no trace to edit")
    if not 2 <= len(body.points) <= 50:
        raise HTTPException(400, "2 to 50 points")
    key = os.path.getmtime(rp)
    if _snappers.get(cid, (None,))[0] != key:
        _snappers[cid] = (key, Reviewer(d, json.load(open(rp)), save=False))
    path = _snappers[cid][1].snap(body.points)
    return {"path": path[np.linspace(0, len(path) - 1, min(61, len(path)), dtype=int)].round(1).tolist()}


class OutlineMark(BaseModel):
    x: StrictInt
    y: StrictInt
    kind: Literal["missing", "excess"]


class OutlineAnswer(BaseModel):
    token: str
    choice: Literal["marked", "clear", "skip"]
    marks: list[OutlineMark] = Field(default_factory=list, max_length=12)


@app.post("/api/replay/{run_id}/outline")
def answer_outline(run_id: str, body: OutlineAnswer):
    with sessions.lock:
        job = sessions.jobs.get(run_id.split("-")[0])
        if not job or job.folder.name != run_id:
            raise HTTPException(409, "This review is no longer active.")
        meta = sessions.read(job.folder / "meta.json")
        if bool(body.marks) != (body.choice == "marked") or any(
                not (0 <= m.x < meta["width"] and 0 <= m.y < meta["height"]) for m in body.marks):
            raise HTTPException(422, "Select an area inside the X-ray.")
        job.answer_outline(body.token, body.model_dump(exclude={"token"}))
        return {"accepted": True}


class Run(BaseModel):
    ask_outline: bool = False
    mode: Literal["quick", "agent"] = "agent"
    fdi: int | None = None
    projection: str = "straight"
    gemini_consent: bool = False  # the dentist agrees to send a crop of this tooth to Google for THIS run (see classify.py)


def final_event(folder, stopped=False):
    def content(path):
        return path.read_text(encoding="utf-8") if path.exists() else ""
    return {"type": "final", "result": sessions.read(folder / "result.json"),
            "script": content(Path(agent.latest_skill_script(str(folder)))),
            "search_log": content(folder / "search_log.md"), "plan": content(folder / "decision.md"),
            "stopped": stopped, "run_id": folder.name, "export": (folder / "export").is_dir()}


@app.get("/api/history")
def history():
    rows = []
    for d in Path(agent.CASES).glob("*"):
        if not sessions.ID.fullmatch(d.name) or not (d / "meta.json").exists():
            continue
        try:
            active = sessions.current(d)
            info = sessions.read(active / "run.json", {})
            rows.append({"id": d.name, "started": info.get("started", int(d.stat().st_mtime * 1000)),
                         "mode": "running" if d.name in sessions.jobs else info.get("mode", "case")})
            for f in (d / "runs").glob("*/run.json"):
                if f.parent != active:
                    rows.append({"id": f.parent.name, **sessions.read(f)})
        except (OSError, ValueError, HTTPException):
            continue
    return sorted(rows, key=lambda r: r["started"], reverse=True)


@app.get("/api/history/{cid}")
def reopen(cid: str):
    with sessions.lock:
        d = Path(_case(cid))
        folder = sessions.current(d)
        meta = sessions.read(d / "meta.json")
        if not meta or not (d / "teeth.npy").exists():
            raise HTTPException(404, "Incomplete case")
        ids = sessions.read(d / "selection.json", {}).get("teeth")
        selection = selection_data(d, ids, np.load(d / "tooth.npy").astype(bool)) if ids and (d / "tooth.npy").exists() else None
        info = sessions.read(folder / "run.json", {})
        roi = sessions.read(folder / "roi.json", {}) if sessions.has_output(folder) else {}
        legacy = sessions.has_output(folder) and info.get("mode", "legacy") == "legacy" and (folder / "result.json").exists()
        return {"meta": meta | {"id": cid, "teeth": _teeth_meta(np.load(d / "teeth.npy"))},
                "selection": selection, "doctor": get_doctor(cid), "edits": len(_edits(d)),
                "fdi": roi.get("fdi"), "projection": roi.get("projection", "straight"),
                "legacy": final_event(folder) if legacy else None,
                "run": folder.name if info and not legacy else None, "started": info.get("started")}


@app.get("/api/replay/{cid}")
def replay(cid: str):
    with sessions.lock:
        folder = Path(_case(cid))
        if not (folder / "run.json").exists():
            raise HTTPException(404)
        job = sessions.jobs.get(cid.split("-")[0])
        return sessions.stream(folder, job if job and job.folder == folder else None)


@app.post("/api/cases/{cid}/run")
@mutable
def run(cid: str, body: Run):
    started = time.monotonic()
    d = Path(_case(cid))
    if not (d / "tooth.npy").exists():
        raise HTTPException(400, "click a tooth first")
    meta = sessions.read(d / "meta.json")
    folder = sessions.snapshot(d)
    sessions.write(folder / "roi.json", {"tooth_mask": "tooth.npy", "fdi": body.fdi, "projection": body.projection,
                   "mm_per_px": meta["mm_per_px"], "public": (d / "public").exists(),
                   "gemini_consent": body.gemini_consent})
    if not (d / "current.json").exists():
        sessions.detach(d)

    def produce(stop):
        if body.mode == "quick":
            yield from agent.quick_case(str(folder))
        else:
            options = {"ask_outline": job.ask_outline} if body.ask_outline else {}
            yield from agent.run_case(str(folder), stop=stop.is_set, **options)
        yield final_event(folder, stop.is_set())

    job = sessions.Job(folder, body.mode)
    if body.mode == "quick":
        job.deadline = started + sessions.LIMIT - 1
    job.start(produce)
    return sessions.stream(folder, job)


@app.post("/api/cases/{cid}/stop")
def stop(cid: str):
    with sessions.lock:
        job = sessions.jobs.get(cid)
        if job:
            job.stop.set()
        return {"stopping": bool(job)}


class Feedback(BaseModel):
    run_id: str | None = None
    verdict: str
    corrections: dict = {}
    comment: str = ""


@app.post("/api/cases/{cid}/feedback")
@mutable
def give_feedback(cid: str, body: Feedback):
    d = _output(cid)
    if body.run_id and body.run_id != Path(d).name:
        raise HTTPException(409, "The analysis changed. Reopen it before giving feedback.")
    if body.verdict not in ("approve", "correct"):
        raise HTTPException(400, "verdict = approve | correct")
    if not os.path.exists(os.path.join(d, "result.json")):
        raise HTTPException(400, "no result to give feedback on")
    if body.verdict == "correct" and not (body.corrections or body.comment.strip()):
        raise HTTPException(400, "say what is wrong (a field or a comment)")  # an empty lesson teaches nothing
    if sessions.read(Path(d) / "result.json").get("review_status") == "pending_retrace":
        raise HTTPException(409, "Retrace the changed mask before using this result for feedback.")
    return {"message": feedback.record(d, body.verdict, body.corrections, body.comment)}


def _quiet(*cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return p.stdout if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


@app.get("/api/status")
def status():
    """what is up right now (nothing here calls the model, so it costs nothing)."""
    load_env()
    llm = os.environ.get("REVIEW_MODEL") or ("modal-api" if os.environ.get("MODAL_API_URL") else "")
    return {"analysis_limit_seconds": None, "docker": _quiet("docker", "version", "--format", "{{.Server.Version}}") is not None, "llm": llm,
            "gemini": bool(os.environ.get("GEMINI_API_KEY"))}


class Trace(BaseModel):
    points: list[tuple[float, float]]
    label: str = ""
    root: str = ""
    canal_type: str = ""


class RootAnnotation(BaseModel):
    name: str = ""
    root_type: str = ""
    canal_type: str = ""
    notes: str = ""


class Doctor(BaseModel):
    traces: list[Trace] = []
    roots: list[RootAnnotation] = []
    annotations: list[dict] = []
    pulpal: str = ""
    apical: str = ""
    notes: str = ""


@app.get("/api/doctor/{cid}")
def get_doctor(cid: str):
    p = os.path.join(_case(cid), "doctor.json")
    return json.load(open(p)) if os.path.exists(p) else Doctor().model_dump()


@app.post("/api/cases/{cid}/doctor")
@mutable
def save_doctor(cid: str, body: Doctor):
    """the dentist's own canals and diagnosis: kept with the case and in training_data/ (the ground truth we lack)"""
    d = _case(cid)
    if any(len(t.points) < 2 for t in body.traces):
        raise HTTPException(400, "a trace needs at least two points")
    edits = _edits(d)
    if not (body.traces or body.roots or body.annotations or body.pulpal or body.apical or body.notes.strip() or edits):
        if feedback.clear_doctor(d):
            return {"message": "Saved: the record is empty now."}
        raise HTTPException(400, "draw a canal, correct the mask or enter a diagnosis first")
    feedback.save_doctor(d, body.model_dump() | {"mask_edits": len(edits)})
    return {"message": f"Saved: {len(body.traces)} canal(s) and your notes" + (f", plus the corrected mask ({len(edits)} edits)." if edits else ".")}


DIST = os.path.join(HERE, "web", "dist")
if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("ENDO_PORT", 7861)))
