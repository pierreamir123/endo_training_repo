"""The agent's hands: look at the tooth, redraw / delete canal traces, edit the masks, re-run, decide.

State lives on the host in the case folder: result.json (what the UI shows), result_standard.json (the untouched
standard run), mask_ai.npy / tooth_ai.npy (only after a mask edit - the originals are never overwritten).
`python review.py` = self-check without a model or Docker."""
import base64
import copy
import functools
import re
import importlib.util
from metrics import measure
import io
import json
import os
import threading

import cv2
import numpy as np
from langchain_core.tools import tool
from skimage.graph import route_through_array

from paths import CV as HERE
_spec = importlib.util.spec_from_file_location("lab", os.path.join(HERE, "skills", "trace-lab", "lab.py"))
lab = importlib.util.module_from_spec(_spec)  # the filter lab: same file the agent imports in the sandbox
_spec.loader.exec_module(lab)
VERTUCCI = {(1,): "I", (2, 1): "II", (1, 2, 1): "III", (2,): "IV", (1, 2): "V", (2, 1, 2): "VI",
            (1, 2, 1, 2): "VII", (3,): "VIII", (1, 3): "IX"}
RGB = {"visible": (0, 200, 0), "hidden": (255, 140, 0)}


def _dense(points, step=3.0):
    p = np.asarray(points, float)
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def _kink_xy(path, step=40.0, limit=35.0):
    """where (x, y) the path turns sharply between consecutive ~40 px chords; a canal bends smoothly, a bad snap zigzags"""
    p = _dense(path, 2.0)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, s[-1], step)
    c = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    a = np.degrees(np.diff(np.unwrap(np.arctan2(*np.diff(c, axis=0).T[::-1]))))
    return c[1:-1][np.abs(a) > limit]


def _kinks(path, step=40.0, limit=35.0):
    return len(_kink_xy(path, step, limit))


def _smooth(path, sigma=25):
    """the path without its small jumps; both ends stay where they are"""
    p = np.asarray(path, float)
    out = np.column_stack([np.convolve(np.pad(v, 3 * sigma, mode="reflect", reflect_type="odd"), _gauss(sigma), "valid") for v in p.T])
    out[0], out[-1] = p[0], p[-1]
    return out


def _gauss(sigma):
    k = np.exp(-0.5 * (np.arange(-3 * sigma, 3 * sigma + 1) / sigma) ** 2)
    return k / k.sum()


def _dist(a, b, q):
    """q-th percentile of the distance from line a to line b"""
    return float(np.percentile(np.linalg.norm(_dense(a)[:, None] - _dense(b)[None], axis=2).min(1), q))


class Reviewer:
    def __init__(self, d, qc, sb=None, quick="", save=True, refresh_layers=None):
        self.d, self.sb, self.quick = d, sb, quick
        self.gray = cv2.imread(os.path.join(d, "image.png"), cv2.IMREAD_GRAYSCALE)
        self.mask = np.load(os.path.join(d, "mask.npy")).copy()
        self.tooth = np.load(os.path.join(d, "tooth.npy")).astype(bool)
        if not save and qc.get("mask_view"):
            self.mask = np.load(os.path.join(d, "mask_ai.npy"))
            self.tooth = np.load(os.path.join(d, "tooth_ai.npy")).astype(bool)
        with open(os.path.join(d, "roi.json"), encoding="utf-8") as roi:
            self.mmpp = json.load(roi).get("mm_per_px")
        g = cv2.GaussianBlur(cv2.createCLAHE(2.0, (8, 8)).apply(self.gray), (0, 0), 1.5).astype(np.float32)
        self.g = g
        dark = g - cv2.GaussianBlur(g, (0, 0), 15)  # negative where darker than the surroundings
        self.cost = np.exp(np.clip(1.5 * dark / (dark.std() + 1e-6), -6, 6)) + 0.02
        self.base_cost = self.cost
        self.refresh_layers = refresh_layers
        self.revision = qc.get("layer_revision", 0)
        prior = self._prior(qc)  # the tracer's canal probability makes the snap prefer lines the methods agree on
        if prior is not None:
            self.cost = self.cost * (1.3 - prior)
        self.result = qc
        self.crown_px = measure.crown_px(qc, self.mmpp)  # crown-to-orifice, from the canals as traced
        self.changes, self.decision = [], None
        self.staging = False
        self.pending_mask = self.trace_edited = False
        self.calls = 0  # tool calls used so far
        self.board = None  # states.Board gates for the agent team
        self._caller = threading.local()  # acting = root of the calling agent, who = its name; roots run in parallel threads
        self.mask_changed, self.tooth_px0, self.backup = 0, int(self.tooth.sum()), None
        self.mask_open = False  # True = phase 0 (fix the tooth outline at every apex) is not done: no canal edit, no decision yet
        self.looks = 0  # new look pictures so far; before the first cv-engineer job only LOOK_PHASE are allowed
        self.notes = []  # what the agents wrote down with note(): the history keeps only the newest pictures
        self.delegated, self.need_delegate, self.deleg_refused = 0, False, 0  # cv-engineer jobs sent (agent.py turns the gate on)
        self.fails, self.tried = {}, set()  # canal id -> (root, round, refusals in a row), and the refused calls themselves
        self.attempt = 0
        self.snapshots = []
        self.events, self.kinks, self.rejected_path = [], [], None  # for the live UI: one dict per edit call
        self.shown, self.nstack = [], 0  # filter_stack runs, for the UI: overlay layer, picture, candidates
        self.stack_cands = {}  # S1, S2 ... from filter_stack: paths the model's own filter stack found
        self.pairs = {}  # canal id -> what check_two_canals measured
        if save:
            self._save()

    def _layer(self, layer):
        prefix = f"areview{self.revision}_" if self.revision else "a1_"
        path = os.path.join(self.d, "layers", prefix + os.path.basename(layer["file"]))
        return cv2.imread(path, cv2.IMREAD_UNCHANGED) if os.path.isfile(path) else None

    def _prior(self, qc):
        """canal probability (0..1, image size) from the tracer's probability layer, None if there is none"""
        x = next((x for x in qc.get("layers", []) if x.get("name") == "probability" and x.get("bbox")), None)
        rgba = x and self._layer(x)
        if x is None or rgba is None or rgba.ndim < 3 or rgba.shape[2] < 4:
            return None
        h, w = self.gray.shape
        x0, y0, x1, y1 = (int(v) for v in x["bbox"])
        out = np.zeros((h, w), np.float32)
        out[y0:y1, x0:x1] = cv2.resize(rgba[..., 3], (x1 - x0, y1 - y0)).astype(np.float32)[:h - y0, :w - x0] / 255
        return out

    # ---- state -------------------------------------------------------------------------------------------------
    def track_attempts(self, number):
        self.attempt = number
        self.last_canals = copy.deepcopy(self.result["canals"])

    def _save(self):
        r = self.result
        measure.sync(self)  # one set of numbers for the agents, the UI and the export
        # filter runs and two-canal verdicts change no trace, so the tracer's counts and types stay as they are
        edited = self.trace_edited
        for root in r["roots"]:
            cs = [c for c in r["canals"] if c["root"] == root["root"]]
            seq = self._configuration([c["centreline"] for c in cs])
            root["canals"] = [c["id"] for c in cs]
            if edited:
                root["configuration"] = "-".join(map(str, seq))
                root["vertucci_type"] = VERTUCCI.get(seq)
                root["max_schneider_deg"] = max([c["schneider_deg"] for c in cs], default=0)
        if edited:
            r["canal_count"] = sum(max(self._configuration([c["centreline"] for c in r["canals"]
                                                            if c["root"] == x["root"]])) for x in r["roots"])
            if len(r["roots"]) == 1:
                r["configuration"], r["vertucci_type"] = r["roots"][0]["configuration"], r["roots"][0]["vertucci_type"]
            else:
                r["configuration"], r["vertucci_type"] = str(r["canal_count"]), None
            r["canal_count_probability"] = None  # measured for the standard traces only
        if self.attempt and r["canals"] != self.last_canals:
            # Mutations are serialized by exclusive(). Capture immediately, before another tool runs.
            self.attempt += 1
            snapshot = copy.deepcopy(r)
            self.last_canals = snapshot["canals"]
            self.snapshots.append({"type": "attempt", "n": self.attempt, "result": snapshot})
        with open(os.path.join(self.d, "result.json"), "w") as output:
            json.dump(r, output, indent=1)
        cv2.imwrite(os.path.join(self.d, "overlay.png"), cv2.cvtColor(self._draw(), cv2.COLOR_RGB2BGR))

    def _configuration(self, lines):
        """canal count along the root, crown -> apex, runs compressed: two canals that join = (2, 1)"""
        if not lines:
            return (0,)
        ax = self.result["axis"]
        o = np.asarray(ax["crown_xy"], float)
        a = np.asarray(ax["apex_xy"], float) - o
        a /= np.linalg.norm(a) + 1e-9
        tracks = []
        for line in lines:
            p = _dense(line) - o
            t, u = p @ a, p @ np.array([-a[1], a[0]])
            k = np.argsort(t)
            tracks.append((t[k], u[k]))
        counts = []
        for lv in np.linspace(min(t[0] for t, _ in tracks), max(t[-1] for t, _ in tracks), 30):
            us = sorted(np.interp(lv, t, u) for t, u in tracks if t[0] <= lv <= t[-1])
            if us:
                counts.append(1 + int(sum(b - a_ > 14 for a_, b in zip(us, us[1:]))))  # closer than 14 px = one canal
        runs = []  # [count, length]; runs shorter than 3 levels are noise
        for c in counts:
            if runs and runs[-1][0] == c:
                runs[-1][1] += 1
            else:
                runs.append([c, 1])
        seq = []
        for c, n in runs:
            if n >= 3 and (not seq or seq[-1] != c):
                seq.append(c)
        return tuple(seq) or (max(counts),)

    # ---- pictures ----------------------------------------------------------------------------------------------
    def _draw(self):
        im = cv2.cvtColor(self.gray, cv2.COLOR_GRAY2RGB)
        for m, col in ((self.tooth, (0, 160, 255)), ((self.mask == 7) & self.tooth, (255, 60, 60))):
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, col, 1)
        for c in self.result["canals"]:
            p = np.asarray(c["centreline"], np.int32)
            cv2.polylines(im, [p], False, RGB[c["kind"]], 2)
            cv2.putText(im, c["id"], tuple(int(v) for v in p[-1] + 6), 0, 0.8, RGB[c["kind"]], 2)
        for name, c in self.candidates().items():
            p = np.asarray(c["centreline"], np.int32)
            cv2.polylines(im, [p], False, (255, 255, 0), 1)
            cv2.putText(im, name, tuple(int(v) for v in p[len(p) // 2] + 4), 0, 0.6, (255, 255, 0), 1)
        return im

    def picture(self, box=None, blind=False, negative=False):
        """-> base64 jpg: the plain X-ray crop beside the same crop with traces and a coordinate grid"""
        h, w = self.gray.shape
        if not box:
            ys, xs = np.nonzero(self.tooth)
            box = [xs.min() - 30, ys.min() - 30, xs.max() + 30, ys.max() + 30]
        x0, y0, x1, y1 = (int(v) for v in box)
        x0, x1 = sorted((max(0, min(w - 40, x0)), max(40, min(w, x1))))
        y0, y1 = sorted((max(0, min(h - 40, y0)), max(40, min(h, y1))))
        k = min(900 / (y1 - y0), 700 / (x1 - x0))
        size = (int((x1 - x0) * k), int((y1 - y0) * k))
        plain = cv2.resize(cv2.createCLAHE(2.0, (8, 8)).apply(self.gray)[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC)
        plain = 255 - plain if negative else plain
        drawn = (cv2.cvtColor(cv2.resize(self.gray[y0:y1, x0:x1], size), cv2.COLOR_GRAY2RGB)
                 if blind else cv2.resize(self._draw()[y0:y1, x0:x1], size))
        step = next(s for s in (20, 50, 100, 200, 500) if max(x1 - x0, y1 - y0) / s <= 10)
        for x in range((x0 // step + 1) * step, x1, step):
            px = int((x - x0) * k)
            cv2.line(drawn, (px, 0), (px, size[1]), (90, 90, 90), 1)
            cv2.putText(drawn, str(x), (px + 2, 14), 0, 0.45, (255, 255, 0), 1)
        for y in range((y0 // step + 1) * step, y1, step):
            py = int((y - y0) * k)
            cv2.line(drawn, (0, py), (size[0], py), (90, 90, 90), 1)
            cv2.putText(drawn, str(y), (2, py - 3), 0, 0.45, (255, 255, 0), 1)
        both = np.hstack([cv2.cvtColor(plain, cv2.COLOR_GRAY2RGB), np.zeros((size[1], 8, 3), np.uint8), drawn])
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(both, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf).decode()

    def evidence_picture(self, box=None):
        """the processing images on ONE sheet, same crop for all: where each method sees a canal-like dark line.
        -> base64 jpg, or None when the tracer wrote no overlays"""
        layers = {x["name"]: x for x in self.result.get("layers", [])}
        base = cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(self.gray), cv2.COLOR_GRAY2BGR)
        h, w = self.gray.shape
        if not box:
            ys, xs = np.nonzero(self.tooth)
            box = [xs.min() - 20, ys.min() - 20, xs.max() + 20, ys.max() + 20]
        x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        cands = base.copy()
        for name, c in self.candidates().items():
            pts = np.asarray(c["centreline"], np.int32)
            cv2.polylines(cands, [pts], False, (0, 255, 255), 2)
            cv2.putText(cands, name, tuple(int(v) for v in pts[len(pts) // 2] + (6, 0)), 0, 1.0, (0, 255, 255), 2)
        tiles = [("candidates", cands)]
        for name, x in layers.items():
            rgba = self._layer(x)
            if rgba is None:
                continue
            bx0, by0, bx1, by1 = (int(v) for v in x["bbox"])
            img = base.copy()
            part = img[by0:by1, bx0:bx1]
            rgba = cv2.resize(rgba, (part.shape[1], part.shape[0]))
            a = rgba[..., 3:] / 255 * 0.7
            img[by0:by1, bx0:bx1] = (part * (1 - a) + rgba[..., :3] * a).astype(np.uint8)
            tiles.append((name, img))
        if len(tiles) == 1:
            return None
        cols = min(5, len(tiles))
        rows = -(-len(tiles) // cols)
        k = min(330 / (x1 - x0), 520 / (y1 - y0))
        tw, th = int((x1 - x0) * k), int((y1 - y0) * k)
        sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
        for i, (name, img) in enumerate(tiles):
            t = cv2.resize(img[y0:y1, x0:x1], (tw, th))
            cv2.putText(t, name, (6, 18), 0, 0.55, (255, 255, 255), 2)
            sheet[i // cols * th:(i // cols + 1) * th, i % cols * tw:(i % cols + 1) * tw] = t
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf).decode()

    def _seen(self, text, box=None, negative=False):
        return [{"type": "text", "text": text}, {"type": "image", "base64": self.picture(box, negative=negative), "mime_type": "image/jpeg"}]

    # ---- edits -------------------------------------------------------------------------------------------------
    BUDGET, MAX_STACKS = 24, 16  # stacks are shared by every agent of the team
    LOOK_PHASE = 6  # includes three supplied apical views
    MAX_FAILS = 3  # per canal and round: a weak model resent the same refused set_trace 80 times, so it must decide at some point

    acting = property(lambda self: getattr(self._caller, "acting", None), lambda self, v: setattr(self._caller, "acting", v))
    who = property(lambda self: getattr(self._caller, "who", None), lambda self, v: setattr(self._caller, "who", v))

    def guarded(self, key, fn, cid=None, root=None):
        """run an edit; refuse a resend of a refused call, and close a canal for this round after MAX_FAILS refusals in a row.
        Every call also leaves one event (what was tried, what happened) for the live UI."""
        line = lambda: next((x["centreline"] for x in self.result["canals"] if x["id"] == cid), None)  # noqa: E731
        before, self.kinks, self.rejected_path = line(), [], None
        out = self.board and self.board.refuse(key[0], cid, root, self.acting)
        if not out:
            redo = self.board is not None and cid is not None and before is not None and self.board.is_redo(cid)
            old = copy.deepcopy(self.result["canals"]) if redo else None
            out = self._guarded(key, fn, cid, root)
            if redo and not out.startswith("Rejected"):
                out = self._keep_if_better(cid, old, out)
        rej = out.startswith("Rejected") or (cid is not None and line() == before)  # "No candidate R9" etc. changed nothing either
        names = {"set": "set_trace", "acc": "accept_candidate", "del": "delete_trace", "mask": "edit_mask", "move": "move_point",
                 "ext": "extend_trace", "trim": "trim_trace"}
        self.events.append({"attempt": self.attempt, "agent": self.who, "tool": names.get(key[0], key[0]), "canal_id": cid, "status": "rejected" if rej else "ok", "text": out[:300],
                            "before": before, "after": None if rej else line(), "kinks": self.kinks,
                            "tried": self.rejected_path})
        return out

    PHASE0 = ("Rejected: PHASE 0 first. The tooth outline (blue) must be checked at every root apex before any canal work. Look at each apical "
              "third; where the root continues past the outline, call extend_root(canal_id, to_x, to_y) with the real apex point (the code draws "
              "the missing root tip and re-runs the tracer); where it already reaches the tip, call mask_ok(reason). Then trace.")

    def _keep_if_better(self, cid, old, out):
        """a redo that shows less dark line or raises a new check flag is undone"""
        was, now = next(c for c in old if c["id"] == cid), self._canal(cid)
        if now and (self.support(now["centreline"]) < self.support(was["centreline"]) - 0.02
                    or len(self.check_flags(now)) > len(self.check_flags(was))):
            self.result["canals"] = old
            self._save()
            return f"Rejected: the redrawn {cid} was worse than before (less dark line or a new check), so the old one is kept."
        return out

    def _round(self, root):
        return self.board.rounds.get((root, "trace"), 0) if self.board else 0

    def closed(self):
        """canals whose edits were refused MAX_FAILS times in a row in their root's current round"""
        return {cid for cid, (root, rnd, n) in self.fails.items() if n >= self.MAX_FAILS and rnd == self._round(root)}

    def _guarded(self, key, fn, cid=None, root=None):
        if self.pending_mask and key[0] not in ("mask", "extend_root"):
            return "Rejected: retrace the corrected mask first."
        if self.mask_open and key[0] in ("set", "acc", "del", "move", "ext", "trim"):
            return self.PHASE0
        root = (self._canal(cid) or {}).get("root", root)
        if cid in self.closed():
            return (f"Rejected: {self.MAX_FAILS} edits in a row were refused, so editing {cid or 'this'} is closed for this round. "
                    "Go on with your other canals, then report what you could not fix, so the dentist can.")
        rnd = self._round(root)
        last = self.fails.get(cid)
        refused = (root, rnd, (last[2] if last and last[:2] == (root, rnd) else 0) + 1)
        if key in self.tried:
            self.fails[cid] = refused
            return ("Rejected: you already sent exactly this and it was refused. Sending it again changes nothing. Change "
                    "the waypoints, use accept_candidate, or leave this canal as the tracer drew it and go on.")
        out = fn()
        if out.startswith("Rejected"):
            self.fails[cid] = refused
            self.tried.add(key)
        else:  # the state changed, so an earlier refusal may no longer apply
            self.fails.pop(cid, None)
            self.tried.clear()
        return out

    def snap(self, points, corridor=25):
        """follow the darkest line between consecutive waypoints, staying within `corridor` px of the straight leg"""
        h, w = self.gray.shape
        pts = [(int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))) for x, y in points]
        path = []
        for a, b in zip(pts[:-1], pts[1:]):
            y0, x0 = max(0, min(a[0], b[0]) - corridor), max(0, min(a[1], b[1]) - corridor)
            y1, x1 = min(h, max(a[0], b[0]) + corridor + 1), min(w, max(a[1], b[1]) + corridor + 1)
            line = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.line(line, (a[1] - x0, a[0] - y0), (b[1] - x0, b[0] - y0), 1, 2 * corridor)
            cost = np.where(line > 0, self.cost[y0:y1, x0:x1], 1e6)
            leg, _ = route_through_array(cost, (a[0] - y0, a[1] - x0), (b[0] - y0, b[1] - x0), geometric=True)
            path += [(x + x0, y + y0) for y, x in leg][1 if path else 0:]
        return np.asarray(path, float)

    def support(self, path, off=12):
        """share of the path that is darker than BOTH sides: how much of it the image really shows"""
        h, w = self.gray.shape
        p = _dense(path, 2.0)
        t = np.gradient(p, axis=0)
        n = np.c_[-t[:, 1], t[:, 0]] / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)
        val = lambda q: self.g[np.clip(q[:, 1], 0, h - 1).astype(int), np.clip(q[:, 0], 0, w - 1).astype(int)]  # noqa: E731
        return float((val(p) < np.minimum(val(p + off * n), val(p - off * n)) - 1).mean())

    def set_trace(self, canal_id, root, points, reason, snap=True):
        import importlib.util
        if len(points) < 2 or any(len(p) != 2 for p in points):
            return "points must be [[x, y], ...] from orifice to apex, at least 2."
        if not re.fullmatch(r"C[1-9][0-9]*", canal_id):
            return "Rejected: use a canal ID such as C1 or C2."
        if root not in {x["root"] for x in self.result["roots"]}:
            return f"root must be one of {[x['root'] for x in self.result['roots']]}."
        pts = np.asarray(points, float)
        if not np.isfinite(pts).all() or (pts < 0).any() or (pts >= self.gray.shape[::-1]).any():
            return "Rejected: a waypoint is outside the image."
        if np.array_equal(pts[0].astype(int), pts[-1].astype(int)):
            return "Rejected: the orifice and apex must be distinct."
        path = raw = self.snap(points) if snap else _dense(points, 1.0)
        for sigma in (8, 16, 25) if snap else ():  # our own snap jumps between dark pixels: that is not the caller's zigzag
            if _kinks(path) < 3:
                break
            path = _smooth(raw, sigma)
        path = np.clip(path, 0, np.array(self.gray.shape[::-1]) - 1)
        spec = importlib.util.spec_from_file_location("canal_trace", os.path.join(HERE, "skills", "canal-trace", "trace.py"))
        ct = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ct)
        sup = self.support(path)
        inside = float(self.tooth[path[:, 1].astype(int), path[:, 0].astype(int)].mean())
        self.rejected_path = path[:: max(1, len(path) // 40)].round(1).tolist()  # shown as a ghost if refused
        if inside < 0.8:
            h_, w_ = self.tooth.shape
            ty, tx = np.nonzero(self.tooth)  # nearest tooth pixel of the first waypoint that lies outside
            out = [(i, p) for i, p in enumerate(points) if not self.tooth[min(max(int(p[1]), 0), h_ - 1), min(max(int(p[0]), 0), w_ - 1)]]
            where = ""
            if out and len(tx):
                i, p = out[0]
                k = np.argmin((tx - p[0]) ** 2 + (ty - p[1]) ** 2)
                where = f" Waypoint {i} ({p[0]},{p[1]}) is outside; the nearest tooth pixel is ({tx[k]},{ty[k]})."
            return f"Rejected: only {inside:.0%} of that path is inside the tooth.{where} Move the outside waypoints onto the root."
        keep = path[:: max(1, len(path) // 30)]
        keep = np.vstack([keep, path[-1:]]).round(1)
        length = measure.resample(keep)[1]
        edge = cv2.distanceTransform(self.tooth.astype(np.uint8), cv2.DIST_L2, 5)
        # 168 of 170 tracer canals (87 saved cases) have at most 12% of their length this close to the outline
        if (edge[path[:, 1].astype(int), path[:, 0].astype(int)] < 20).mean() > 0.25:
            return "Rejected: that path runs along the outer edge of the root (ligament space), which is not a canal."
        if _kinks(path) >= 3:
            self.kinks = [[round(x), round(y)] for x, y in _kink_xy(path)[:4]]
            at = "; ".join(f"({x},{y})" for x, y in self.kinks)
            return (f"Rejected: that path zigzags (sharp turns near {at}). The snap left your waypoints to follow other dark "
                    "lines. Use fewer, closer waypoints exactly on ONE canal, or call accept_candidate for a yellow path.")
        if sup < 0.4:
            return f"Rejected: only {sup:.0%} of that path is a dark line in the image. Look closer, or leave it out."
        for o in self.result["canals"]:
            # a clearly better line may leave a wrong one, but only as far as its neighbour: further is another canal or the root wall
            if o["id"] == canal_id and _dist(o["centreline"], keep, 75) > (60 if sup >= self.support(o["centreline"]) + 0.05 else 30):
                return (f"Rejected: that is somewhere else than {canal_id}. To correct it, follow it; a different "
                        "canal needs a new id.")
            if o["id"] != canal_id and _dist(keep, o["centreline"], 50) < 12:
                return f"Rejected: that path is already {o['id']}."
        pct = int(round(min(85, 100 * sup)))
        mm = lambda px: round(px * self.mmpp, 2) if self.mmpp else None  # noqa: E731
        c = {"id": canal_id, "root": root, "kind": "hidden", "confidence": pct / 100, "confidence_pct": pct,
             "confidence_basis": f"drawn by the AI; {sup:.0%} of the path is darker than both sides",
             "methods": ["ai-edit"], "length_px": round(length, 1), "length_mm": mm(length),
             "working_length_est_mm": None, "schneider_deg": round(ct.schneider(keep), 1), "dilaceration": None,
             "length_ratio": None, "width_ratio": None, "width_ratio_apical": None, "narrow": None,
             "centreline": keep.tolist()}
        old = [x for x in self.result["canals"] if x["id"] == canal_id]
        if old:
            if old[0]["root"] != root:
                return "Rejected: a redraw cannot move an existing canal to another root."
            was = self.support(np.asarray(old[0]["centreline"], float))
            if sup < was - 0.05:  # a redraw must be at least as good as what it replaces
                return (f"Rejected: your redraw of {canal_id} has {sup:.0%} dark-line support, the current one {was:.0%}. "
                        "Keep it (say so in your report) or put the waypoints closer to the dark line.")
            c["kind"] = old[0]["kind"]
            c["tracer_origin"] = old[0].get("tracer_origin", old[0]["methods"] != ["ai-edit"])
        # The old edges, measurements and verdict belonged to the previous geometry.
        c["paired"] = ct.paired_check(self.gray, path, self.tooth, ct.CANAL_MM / (self.mmpp or 0.02))
        self.pairs.pop(canal_id, None)
        self.trace_edited = True
        self.result["canals"] = [x for x in self.result["canals"] if x["id"] != canal_id] + [c]
        self.changes.append(f"{'redrew' if old else 'added'} {canal_id} (root {root}, {sup:.0%} dark-line support): {reason}")
        self._save()
        return (f"{canal_id} drawn: {length:.0f} px, dark-line support {sup:.0%} (a real canal is usually over 55%, "
                "a line drawn across plain dentin under 30%). Check it on the picture.")

    def _canal(self, canal_id):
        return next((x for x in self.result["canals"] if x["id"] == canal_id), None)

    def move_point(self, canal_id, index, x, y, reason):
        """move ONE waypoint of a trace; only the two legs around it are re-snapped"""
        c = self._canal(canal_id)
        if not c:
            return f"Rejected: no canal {canal_id}."
        pts = [list(p) for p in c["centreline"]]
        if not 0 <= index < len(pts):
            return f"Rejected: {canal_id} has points 0..{len(pts) - 1}."
        a, b = max(0, index - 1), min(len(pts) - 1, index + 1)
        leg = self.snap([pts[a], [x, y], pts[b]]) if a < index < b else self.snap([[x, y], pts[b]] if index == a else [pts[a], [x, y]])
        path = pts[:a] + leg.tolist() + pts[b + 1:] if a < index < b else (leg.tolist() + pts[b + 1:] if index == a else pts[:a] + leg.tolist())
        return self.set_trace(canal_id, c["root"], path, f"moved point {index} to ({x},{y}): {reason}", snap=False)

    def extend_trace(self, canal_id, end, x, y, reason):
        """grow a trace at its apex or orifice end towards (x, y), following the dark line"""
        c = self._canal(canal_id)
        if not c or end not in ("apex", "orifice"):
            return f'Rejected: no canal {canal_id}, or end is not "apex" / "orifice".'
        pts = [list(p) for p in c["centreline"]]
        path = pts + self.snap([pts[-1], [x, y]]).tolist()[1:] if end == "apex" else self.snap([[x, y], pts[0]]).tolist()[:-1] + pts
        return self.set_trace(canal_id, c["root"], path, f"extended the {end} to ({x},{y}): {reason}", snap=False)

    def trim_trace(self, canal_id, end, length_px, reason):
        """cut length_px off the apex or orifice end"""
        c = self._canal(canal_id)
        if not c or end not in ("apex", "orifice") or length_px <= 0:
            return f'Rejected: no canal {canal_id}, or end is not "apex" / "orifice", or length is not positive.'
        p = _dense(c["centreline"], 1.0)
        n = int(length_px)
        p = p[:-n] if end == "apex" else p[n:]
        if len(p) < 20:
            return f"Rejected: that would leave {canal_id} shorter than 20 px. Use delete_trace instead."
        return self.set_trace(canal_id, c["root"], p[:: max(1, len(p) // 30)].tolist() + [p[-1].tolist()],
                              f"trimmed {length_px} px off the {end}: {reason}", snap=False)

    def _show(self, st, found, title, ctx, skipped=0, names=(), mode=""):
        """one filter-stack run -> files + the UI event + the model's text; -> (text, base64 jpg)"""
        self.nstack += 1
        k_, cid = self.nstack, os.path.basename(self.d)
        for sub in ("layers", "maps"):
            os.makedirs(os.path.join(self.d, sub), exist_ok=True)
        rgba = np.dstack([cv2.applyColorMap((st * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1],
                          (np.clip(st, 0, 1) * 230).astype(np.uint8)])  # transparent where the stack is 0
        cv2.imwrite(os.path.join(self.d, "layers", f"stack{k_}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        sheet = lab.sheet(ctx, st, found, title)
        cv2.imwrite(os.path.join(self.d, "maps", f"stack{k_}.png"), sheet)
        text = (f"{title}: {len(found)} new candidate line(s)" + (f" ({skipped} more lie on canals already traced)" if skipped else "")
                + " " + ", ".join(f"{n} (stack {c['stack']})" for n, c in found.items()) + ". Accept one with accept_candidate.")
        self.shown.append({"agent": self.who, "names": list(names), "mode": mode, "text": text, "cands": found,
                           "layer": {"name": f"stack{k_}", "caption": f"filter stack {k_}: {title}", "url": f"/api/cases/{cid}/layers/stack{k_}.png",
                                     "bbox": [int(ctx.x0), int(ctx.y0), int(ctx.x1), int(ctx.y1)]},
                           "sheet": f"/api/cases/{cid}/maps/stack{k_}.png"})
        self.stack_cands = found
        self.changes.append(f"filter stack {title}: {len(found)} candidate(s)")
        return text, base64.b64encode(cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode()

    def filter_stack(self, names, mode="mean", weights=None, top_pct=92.0, k=3):
        """run the chosen dark-line filters on the tooth, stack them (mean / min / k-means / GMM on the per-pixel filter
        responses), keep long thin lines along the root as candidates S1, S2 ... -> (text, base64 jpg or None)"""
        if (not names or any(n not in lab.FILTERS for n in names) or mode not in ("mean", "min", "kmeans", "gmm")
                or not 50 <= top_pct <= 99.5 or (weights and len(weights) != len(names)) or not 2 <= k <= 5):
            return f"filters must be from {list(lab.FILTERS)}; mode mean|min|kmeans|gmm; one weight per filter; top_pct 50-99.5; k 2-5.", None
        ctx = lab.context(self.gray, self.tooth, self.result["axis"], self.g)
        ctx.canals = [c["centreline"] for c in self.result["canals"]]
        st = lab.stack(ctx, lab.maps(ctx, names), mode, weights, k)
        found = lab.lines(ctx, st, top_pct)
        return self._show(st, found, f"{'+'.join(names)} ({mode}{f' k={k}' if mode in ('kmeans', 'gmm') else ''})", ctx,
                          lab.lines.skipped, names, mode)

    def lab_candidates(self):
        """lines the agent's OWN code saved in the sandbox (lab.save -> /case/lab.json): check them, register as L1, L2 ...
        -> (text, base64 jpg or None)"""
        r = self.sb.download_files(["/case/lab.json", "/case/maps/lab.png"]) if self.sb else []
        if not r or r[0].content is None:
            return "No /case/lab.json: run your code in the sandbox and finish with lab.save(ctx, st, lines, title).", None
        data, ok = json.loads(r[0].content), {}
        for name, c in (data.get("lines") or {}).items():
            p = np.asarray(c.get("centreline", []), float)
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
                continue
            xi, yi = np.clip(p[:, 0], 0, self.tooth.shape[1] - 1).astype(int), np.clip(p[:, 1], 0, self.tooth.shape[0] - 1).astype(int)
            if self.tooth[yi, xi].mean() < 0.8 or any(_dist(p, o["centreline"], 50) < 12 for o in self.result["canals"]):
                continue  # outside the tooth, or already a canal
            ok[f"L{len(ok) + 1}"] = {"centreline": p.round(1).tolist(), "stack": c.get("stack")}
        self.stack_cands = ok
        self.nstack += 1
        cid, k_ = os.path.basename(self.d), self.nstack
        sheet = r[1].content if len(r) > 1 and r[1].content else None
        if sheet:
            os.makedirs(os.path.join(self.d, "maps"), exist_ok=True)
            open(os.path.join(self.d, "maps", f"stack{k_}.png"), "wb").write(sheet)
        text = f"Your code ({data.get('title', '')}): {len(ok)} of {len(data.get('lines') or {})} line(s) usable " + ", ".join(ok) + ". Accept one with accept_candidate."
        self.shown.append({"agent": self.who, "names": [], "mode": "code", "text": text, "cands": ok, "layer": None,
                           "sheet": f"/api/cases/{cid}/maps/stack{k_}.png" if sheet else ""})
        self.changes.append(f"own filter code '{data.get('title', '')}': {len(ok)} candidate(s)")
        return text, (base64.b64encode(sheet).decode() if sheet else None)

    def candidates(self):
        """the tracer's rejected (single-method) paths, numbered so the model can pick one by name"""
        return {f"R{i + 1}": c for i, c in enumerate(self.result.get("hidden_search", {}).get("rejected", []))}

    def accept_candidate(self, name, canal_id, root, reason):
        c = self.candidates().get(name) or self.stack_cands.get(name)
        if not c:
            return f"No candidate {name}. Available: {list(self.candidates()) + list(self.stack_cands) or 'none'}."
        return self.set_trace(canal_id, root, c["centreline"], f"accepted candidate {name}: {reason}", snap=False)

    def delete_trace(self, canal_id, reason):
        c = next((x for x in self.result["canals"] if x["id"] == canal_id), None)
        if not c:
            return f"No canal {canal_id}."
        if sum(x["root"] == c["root"] for x in self.result["canals"]) == 1:
            return f"Rejected: {canal_id} is the only canal of root {c['root']}. Every root has a canal."
        # a faint canal is easy to dismiss and often real: only the model's own lines and provable mistakes may go
        edge = cv2.distanceTransform(self.tooth.astype(np.uint8), cv2.DIST_L2, 5)
        p = _dense(c["centreline"]).astype(int)
        if ((c.get("tracer_origin") or c["methods"] != ["ai-edit"]) and np.median(edge[p[:, 1], p[:, 0]]) >= 12
                and not any(_dist(c["centreline"], o["centreline"], 50) < 12 for o in self.result["canals"] if o is not c)):
            return (f"Rejected: {canal_id} was found by the tracer, lies inside the root and copies no other trace. "
                    "It stays; say in your decision if you doubt it.")
        self.result["canals"] = [c for c in self.result["canals"] if c["id"] != canal_id]
        self.trace_edited = True
        self.pairs.pop(canal_id, None)
        self.changes.append(f"deleted {canal_id}: {reason}")
        self._save()
        return f"{canal_id} deleted."

    def edit_mask(self, op, label, polygon, reason):
        if op not in ("add", "erase") or label not in ("tooth", "pulp") or len(polygon) < 3:
            return 'Rejected: op is "add" or "erase", label is "tooth" or "pulp", polygon needs 3+ [x, y] points.'
        h, w = self.mask.shape
        if any(len(p) != 2 or not (0 <= p[0] < w and 0 <= p[1] < h) for p in polygon):
            return "Rejected: polygon outside the image."
        ys, xs = np.nonzero(self.tooth)
        pad = 260  # extend_root's reach: a missing root tip lies outside the present outline
        if len(xs) and any(not (xs.min() - pad <= x <= xs.max() + pad and ys.min() - pad <= y <= ys.max() + pad) for x, y in polygon):
            return "Rejected: polygon outside the tooth's surroundings."
        area = np.zeros(self.gray.shape, np.uint8)
        cv2.fillPoly(area, [np.asarray(polygon, np.int32)], 1)
        a = area.astype(bool)
        if label == "tooth":
            hit = (a & ~self.tooth & np.isin(self.mask, (0, 2))) if op == "add" else (a & self.tooth & (self.mask == 1))
            if op == "add" and not np.any(cv2.dilate(self.tooth.astype(np.uint8), np.ones((3, 3), np.uint8)) & hit):
                return "Rejected: the added region must touch the selected tooth."
        else:
            hit = a & self.tooth & (self.mask == (1 if op == "add" else 7))
        n = int(hit.sum())
        if not n:
            return "Rejected: no eligible pixels changed."
        if self.mask_changed + n > 0.1 * self.tooth_px0:
            return "Rejected: that changes over 10% of the tooth in total. Draw a tight polygon around the wrong part only."
        if not self.pending_mask:
            self.backup = (self.mask.copy(), self.tooth.copy(), self.mask_changed)
        self.mask_changed += n
        if label == "tooth":
            self.tooth[hit] = op == "add"
            self.mask[hit] = 1 if op == "add" else 0
        else:
            self.mask[hit] = 7 if op == "add" else 1
        self.pending_mask = True
        self.changes.append(f"mask: {op} {label}, {n} px: {reason}")
        if self.staging:
            return f"{op} {label}: {n} px changed."
        np.save(os.path.join(self.d, "mask_ai.npy"), self.mask)
        np.save(os.path.join(self.d, "tooth_ai.npy"), self.tooth.astype(np.uint8))
        pal = np.array([[0, 0, 0], [66, 135, 245], [76, 175, 80], [244, 67, 54], [255, 193, 7], [156, 39, 176],
                        [0, 188, 212], [255, 87, 34], [121, 85, 72], [233, 30, 99]], np.uint8)
        rgba = np.dstack([pal[self.mask % 10], np.where(self.mask > 0, 110, 0).astype(np.uint8)])
        cv2.imwrite(os.path.join(self.d, "mask_ai.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        self.result["ai_mask"] = True
        self._save()
        return f"{op} {label}: {n} px changed. Call retrace() to run the tracer again on the corrected mask."

    def extend_root(self, canal_id, to_x, to_y, reason):
        """add the missing root tip: a tapered capsule from the canal end to the apex point the model saw, as wide as the root there"""
        c = self._canal(canal_id)
        if not c:
            return f"Rejected: no canal {canal_id}."
        h, w = self.gray.shape
        pts = np.asarray(c["centreline"], float)
        end = pts[-1]
        t = end - pts[max(0, len(pts) - 30)]
        t /= np.linalg.norm(t) or 1.0
        to = np.array([to_x, to_y], float)
        L = float(np.linalg.norm(to - end))
        if not (0 <= to_x < w and 0 <= to_y < h) or not 8 <= L <= 260 or (to - end) @ t < 0:
            return (f"Rejected: the apex point must be 8-260 px from the end of {canal_id} ({end[0]:.0f}, {end[1]:.0f}), further down the root, "
                    f"inside the image (it is {L:.0f} px away).")
        n = np.array([-t[1], t[0]])

        def reach(s):
            for k in range(121):
                x, y = (int(round(v)) for v in end + s * n * k)
                if not (0 <= x < w and 0 <= y < h) or not self.tooth[y, x]:
                    return k
            return 120
        half = float(np.clip((reach(1) + reach(-1)) / 2, 8, 60))
        # the root is brighter than bone: the new tip must be too, or the root does not continue there
        yy, xx = np.ogrid[:h, :w]
        near = (xx - end[0]) ** 2 + (yy - end[1]) ** 2
        t_ref, b_ref = self.gray[self.tooth & (near < 40 ** 2)], self.gray[~self.tooth & (near > 30 ** 2) & (near < 70 ** 2)]
        line = [self.gray[int(round(p[1])), int(round(p[0]))] for p in (end + (to - end) * k / 20 for k in range(1, 21))]
        if len(t_ref) and len(b_ref) and np.mean(line) < (t_ref.mean() + b_ref.mean()) / 2 - 5:
            return (f"Rejected: the picture along that line ({np.mean(line):.0f}) is as dark as bone (bone {b_ref.mean():.0f}, root {t_ref.mean():.0f}): "
                    "the root does not seem to continue there. Look again at the apical third and give the real tip.")
        d = (to - end) / L
        poly = [end - t * 12 + n * half, to + n * half * 0.35, to + d * half * 0.3, to - n * half * 0.35, end - t * 12 - n * half]
        out = self.edit_mask("add", "tooth", [[int(round(x)), int(round(y))] for x, y in poly], f"extend root of {canal_id} to ({to_x}, {to_y}): {reason}")
        if self.staging or out.startswith("Rejected"):
            return out
        outcome = self.retrace()
        if outcome.startswith("Rejected"):
            return outcome
        self.mask_open = False
        return out.replace("Call retrace() to run the tracer again on the corrected mask.", "") + outcome

    def retrace(self):
        out = self._retrace()
        if out.startswith("Rejected") and self.backup:
            self._restore_mask()
            out += " The previous outline is restored."
        return out

    def _restore_mask(self):
        self.mask, self.tooth, self.mask_changed = self.backup
        self.backup, self.pending_mask = None, False
        files = []
        for name, a in (("mask", self.mask), ("tooth", self.tooth.astype(np.uint8))):
            np.save(os.path.join(self.d, f"{name}_ai.npy"), a)
            buf = io.BytesIO()
            np.save(buf, a)
            files.append((f"/case/{name}.npy", buf.getvalue()))
        if self.sb:
            self.sb.upload_files(files)

    def _retrace(self):
        files = []
        for src, dst in (("mask_ai.npy", "mask.npy"), ("tooth_ai.npy", "tooth.npy")):
            p = os.path.join(self.d, src)
            if self.staging:
                buf = io.BytesIO()
                np.save(buf, self.mask if dst == "mask.npy" else self.tooth.astype(np.uint8))
                files.append((f"/case/{dst}", buf.getvalue()))
            elif os.path.exists(p):
                files.append((f"/case/{dst}", open(p, "rb").read()))
        if not files:
            return "No mask edit yet - nothing to re-run."
        if any(r.error for r in self.sb.upload_files(files)):
            return "Rejected: could not upload the corrected mask. Retry retrace."
        # Never accept the previous execution's result after a failed or empty trace.
        run = self.sb.execute("rm -f /case/result.json && " + self.quick)
        if run.exit_code != 0:
            return "Rejected: tracer failed on the corrected mask. Retry retrace."
        r = self.sb.download_files(["/case/result.json"])[0]
        if not r.content:
            return "Rejected: the tracer failed on this mask; the previous traces are kept."
        new = json.loads(r.content)
        if len(new["canals"]) < len(self.result["canals"]):
            return "Rejected: the re-run lost a canal, so the previous traces are kept."
        if self.staging or self.board:
            if len(new["roots"]) != len(self.result["roots"]):
                return "Rejected: root count changed. Previous mask retained."
            for root in self.result["roots"]:
                if sum(c["root"] == root["root"] for c in new["canals"]) < len(root["canals"]):
                    return "Rejected: the re-run lost a canal on a root."
        revision = self.revision + 1
        if self.refresh_layers:
            self.refresh_layers(revision, new)
        self.revision = revision
        new["layer_revision"] = revision
        prior = self._prior(new)
        self.cost = self.base_cost if prior is None else self.base_cost * (1.3 - prior)
        self.pending_mask = self.trace_edited = self.mask_open = False
        self.pairs.clear()
        self.stack_cands.clear()
        self.tried.clear()
        self.fails, self.backup = {}, None
        self.result = new | {"ai_mask": True}
        self.changes.append("re-ran the tracer on the edited mask (earlier trace edits replaced)")
        if not self.staging:
            self._save()
        return "Tracer re-run: " + self.summary()

    # ---- two canals pressed together ----------------------------------------------------------------------------
    def check_two_canals(self, canal_id):
        """the two best dark lines inside a flagged canal's wide band, found by code -> (text, base64 jpg or None)"""
        c = self._canal(canal_id)
        if not c or not c.get("paired"):
            flagged = [x["id"] for x in self.result["canals"] if x.get("paired")]
            return f"Rejected: {canal_id} is not marked possible_two_canals. Marked: {flagged or 'none'}.", None
        e = [np.asarray(x, float) for x in c["paired"]["edges"]]
        arc = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))] for x in e]
        N, M = max(10, int(arc[0][-1] / 3)), 25
        f = np.linspace(0, 1, N)
        L, R = (np.c_[[np.interp(f * a[-1], a, x[:, k]) for k in (0, 1)]].T for x, a in zip(e, arc))
        frac = np.linspace(-0.05, 1.05, M)
        G = L[:, None] + frac[None, :, None] * (R - L)[:, None]  # N levels x M positions across the band, (x, y)
        S = cv2.remap(cv2.GaussianBlur(self.gray.astype(np.float32), (0, 0), 1.5), G[..., 0].astype(np.float32),
                      G[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = min(N, 7) | 1
        S = cv2.blur(S, (1, k), borderType=cv2.BORDER_REPLICATE)
        # dynamic programming over (left line, right line) pairs: darkest total, each moves at most one step per level
        sep = int(0.28 * M)
        ok = np.subtract.outer(np.arange(M), np.arange(M)).T >= sep
        cost = np.where(ok, S[0][:, None] + S[0][None, :], np.inf)
        back = []
        for i in range(1, N):
            pad = np.pad(cost, 1, constant_values=np.inf)
            opts = np.stack([pad[1 + a:1 + a + M, 1 + b:1 + b + M] for a in (-1, 0, 1) for b in (-1, 0, 1)])
            back.append(opts.argmin(0))
            cost = opts.min(0) + np.where(ok, S[i][:, None] + S[i][None, :], np.inf)
        a, b = np.unravel_index(cost.argmin(), cost.shape)
        path = [(a, b)]
        for bk in back[::-1]:
            m = bk[a, b]
            a, b = a + m // 3 - 1, b + m % 3 - 1
            path.append((a, b))
        path = np.array(path[::-1])
        strip = np.array([S[i, p:q + 1].max() - (S[i, p] + S[i, q]) / 2 for i, (p, q) in enumerate(path)])
        lines = [G[np.arange(N), path[:, j]] for j in (0, 1)]
        gap = float(np.median(np.linalg.norm(lines[1] - lines[0], axis=1)))
        step = max(1, N // 25)
        m = {"lines": [x[::step].round(1).tolist() for x in lines], "gap_px": round(gap, 1),
             "gap_mm": round(gap * self.mmpp, 2) if self.mmpp else None,
             "two_lines_pct": int(round(100 * float((strip >= 2).mean()))), "lighter_strip": round(float(np.median(strip)), 1)}
        self.pairs[canal_id] = m
        allp = np.vstack(e)
        h, w = self.gray.shape
        (x0, y0), (x1, y1) = np.maximum(allp.min(0) - 70, 0).astype(int), np.minimum(allp.max(0) + 70, [w, h]).astype(int)
        z = min(850 / (y1 - y0), 520 / (x1 - x0))
        size = (int((x1 - x0) * z), int((y1 - y0) * z))
        plain = cv2.cvtColor(cv2.resize(cv2.createCLAHE(3.0, (8, 8)).apply(self.gray)[y0:y1, x0:x1], size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        drawn = plain.copy()
        for x, col, tag in zip(lines, ((255, 60, 255), (255, 230, 0)), "ab"):
            q = ((x - [x0, y0]) * z).astype(np.int32)
            cv2.polylines(drawn, [q], False, col, 2, cv2.LINE_AA)
            cv2.putText(drawn, canal_id + tag, tuple(int(v) for v in q[-1] + (-10, 24)), 0, 0.7, col, 2)
        both = np.hstack([plain, np.zeros((size[1], 8, 3), np.uint8), drawn])
        pic = base64.b64encode(cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
        mm = f" ({m['gap_mm']} mm)" if m["gap_mm"] else ""
        return (f"{canal_id}: left = the wide stretch as it is, right = the two darkest lines code found inside it. "
                f"They are {m['gap_px']} px{mm} apart; {m['two_lines_pct']}% of the stretch has a lighter strip between them "
                f"(median {m['lighter_strip']} grey levels). Code always finds two lines, so they prove nothing by themselves: "
                f"look at the LEFT picture. Then call judge_two_canals({canal_id}, two | one | unsure, reason)."), pic

    def judge_two_canals(self, canal_id, verdict, reason):
        c = self._canal(canal_id)
        if not c or not c.get("paired"):
            out = f"Rejected: {canal_id} is not marked possible_two_canals."
        elif verdict not in ("two", "one", "unsure"):
            out = 'Rejected: verdict is "two", "one" or "unsure".'
        elif canal_id not in self.pairs:
            out = f"Rejected: call check_two_canals({canal_id}) first and look at its picture."
        else:
            m = self.pairs[canal_id]
            c["paired"] = {x: v for x, v in c["paired"].items() if x != "proposed"} | {"verdict": verdict, "reason": reason} | (
                {"proposed": m["lines"]} if verdict == "two" else {})
            said = {"two": "probably two canals", "one": "probably one wide canal", "unsure": "cannot tell on this view"}[verdict]
            self.changes.append(f"two-canal check {canal_id}: {said}: {reason}")
            self._save()
            out = f"Recorded for {canal_id}: {said}. " + (
                "Both lines are shown to the dentist as a proposal; the canal count is unchanged." if verdict == "two" else "")
        rej = out.startswith("Rejected")
        self.events.append({"attempt": self.attempt, "agent": self.who, "tool": "judge_two_canals", "canal_id": canal_id, "status": "rejected" if rej else "ok", "text": out[:300],
                            "before": None, "after": None, "kinks": [], "tried": None})
        return out

    def twins(self, c):
        """{id: how far apart} for the other canals of the same root that start and end where c does (orifice and apex
        within 25 px): two canals that join apically, or one drawn twice. The widest gap between the paths tells which."""
        e = lambda x: (np.asarray(x["centreline"][0], float), np.asarray(x["centreline"][-1], float))  # noqa: E731
        a = e(c)
        out = {}
        for o in self.result["canals"]:
            if o is not c and o["root"] == c["root"] and all(np.linalg.norm(p - q) < 25 for p, q in zip(a, e(o))):
                gap = _dist(c["centreline"], o["centreline"], 100)
                out[o["id"]] = f"up to {gap:.0f} px apart between the ends, " + ("not a duplicate" if gap >= 12 else "same path")
        return out

    def outline_gap(self, c):
        """px between the canal's apical end and where the tooth outline ends, going on in the canal's own direction.
        A canal cannot leave the outline, so a big gap means the canal stops short or the outline is cut off short"""
        p = _dense(c["centreline"], 1.0)
        if len(p) < 8:
            return 0
        d = p[-1] - p[-6]
        d = d / (np.linalg.norm(d) + 1e-9)
        h, w = self.tooth.shape
        n = 0
        while n < 400:
            x, y = (p[-1] + d * (n + 1)).astype(int)
            if not (0 <= x < w and 0 <= y < h and self.tooth[y, x]):
                break
            n += 1
        return n

    def check_flags(self, c):
        """what code found worth a second look on this canal"""
        out = []
        if self.support(c["centreline"]) < 0.55:
            out.append("low dark-line support: redraw it or move its points onto the dark line")
        gap = self.outline_gap(c)
        if gap > 45 and (self.board is None or self.board.outline):  # the tracer normally stops ~29 px short of the outline (measured on 5 cases), so only more than that is a finding
            out.append(f"{gap} px of tooth outline continue past its end (about 30 is normal): extend it, or the outline is wrong there")
        return out

    def summary(self):
        return json.dumps([{k: c.get(k) for k in ("id", "root", "kind", "confidence_pct", "length_px")}
                           | {"dark_line_support_pct": round(100 * self.support(c["centreline"]))}
                           | ({"check": self.check_flags(c)} if self.check_flags(c) else {})
                           | ({"same_ends_as": self.twins(c)} if self.twins(c) else {})
                           | ({"possible_two_canals": True} if c.get("paired") else {})
                           | {"from": [int(v) for v in c["centreline"][0]], "to": [int(v) for v in c["centreline"][-1]]}
                           for c in self.result["canals"]]) + " roots: " + json.dumps(
            [{"root": x["root"], "name": x.get("name")} for x in self.result["roots"]])

    # ---- what the model can call -------------------------------------------------------------------------------
    def tools(self):
        me = self
        # the model may send several calls in one reply and LangGraph runs them in threads: anything that changes the
        # result, the loop guard or the UI events takes `edits`; look / evidence only read and stay parallel
        edits, count = threading.Lock(), threading.Lock()

        def exclusive(fn):
            @functools.wraps(fn)
            def run(*a, **k):
                with edits:
                    if me.decision:
                        return "Decision already recorded." if fn.__name__ in ("note", "submit_decision") else me._seen("Rejected: decision already recorded.")
                    return fn(*a, **k)
            return run

        def metered(fn):
            """count a tool call against BUDGET: warn when few are left, refuse past it (submit_decision is never refused)"""
            @functools.wraps(fn)
            def run(*a, **k):
                with count:
                    me.calls += 1
                    n = me.calls
                flexible = getattr(getattr(me, "budget", None), "open_ended", False)
                if not flexible and n > me.BUDGET:
                    return [{"type": "text", "text": f"Rejected: the {me.BUDGET}-call budget is used up. Finish with your report now: "
                             "the canals you stand behind, what you changed, what is unsure."}]
                out = fn(*a, **k)
                if me.notes:  # old pictures leave the model's history, its notes must not
                    out = list(out) + [{"type": "text", "text": "Your notes so far:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(me.notes[-15:]))}]
                left = me.BUDGET - n
                if not flexible and left <= 4:
                    out = list(out) + [{"type": "text", "text": f"[Budget: {left} tool call(s) left. Settle what is open, then finish with your report.]"}]
                return out
            return run

        def dedupe(fn):
            """a look / evidence of the same box when nothing changed since the last one shows the same picture: answer
            in text and do not charge the budget (a model that re-checks what it already saw wastes its calls)"""
            seen = set()

            @functools.wraps(fn)
            def run(box=None, *a, **k):
                key = (me.who, fn.__name__, me.revision, me.pending_mask, tuple(box or ()), a, tuple(sorted(k.items())), json.dumps(me.result["canals"], default=str), tuple(me.candidates()))
                if key in seen:
                    return [{"type": "text", "text": "Same view as your last " + fn.__name__ + " of this box: nothing has changed since, "
                             "so no new picture (not counted). Act on what you saw, or zoom into a different box."}]
                if me.need_delegate and me.delegated == 0 and me.looks >= me.LOOK_PHASE:
                    return [{"type": "text", "text": f"Rejected: the looking phase is over ({me.looks} looks). Now ACT on your notes: call "
                             "task(subagent_type=\"cv-engineer\", description=...) with one job per root (apex outline + redraw), in ONE reply, "
                             "or edit a trace yourself. You can look again once a job has been sent."}]
                seen.add(key)
                me.looks += 1
                return fn(box, *a, **k)
            return run

        @tool
        @dedupe
        @metered
        def look(box: list[int] | None = None, negative: bool = False) -> list:
            """See the tooth (plain X-ray left, current traces + coordinate grid right). box=[x0,y0,x1,y1] zooms.
            negative=True shows the left film as a negative (canals bright)."""
            return me._seen("Current traces: " + me.summary(), box, negative)

        @tool
        @dedupe
        @metered
        def evidence(box: list[int] | None = None) -> list:
            """The processing images side by side (canal probability, ridge, frangi, tophat ...), for finding HIDDEN
            canals. box=[x0,y0,x1,y1] in image pixels zooms into one root."""
            pic = me.evidence_picture(box)
            if not pic:
                return [{"type": "text", "text": "No processing images for this case."}]
            return [{"type": "text", "text": "Processing images. Candidates: " + (", ".join(me.candidates()) or "none")},
                    {"type": "image", "base64": pic, "mime_type": "image/jpeg"}]

        @tool
        @metered
        @exclusive
        def set_trace(canal_id: str, root: int, points: list[list[int]], reason: str, snap: bool = True) -> list:
            """Draw a new canal (next unused C number, e.g. C3) or redraw an existing one. points = [x,y] waypoints (grid numbers) from orifice to
            apex, 4-8 of them on the dark canal line; the path snaps to the darkest line between them."""
            return me._seen(me.guarded(('set', canal_id, root, str(points), snap), lambda: me.set_trace(canal_id, root, points, reason, snap), canal_id, root))

        @tool
        @metered
        @exclusive
        def accept_candidate(candidate: str, canal_id: str, root: int, reason: str) -> list:
            """Make a numbered yellow candidate (R1, R2 ...) a canal. Prefer this to drawing coordinates yourself."""
            return me._seen(me.guarded(('acc', candidate, canal_id, root), lambda: me.accept_candidate(candidate, canal_id, root, reason), canal_id, root))

        @tool
        @metered
        @exclusive
        def delete_trace(canal_id: str, reason: str) -> list:
            """Remove a trace that is not a canal (on the root wall, the ligament space, a neighbour tooth)."""
            return me._seen(me.guarded(('del', canal_id), lambda: me.delete_trace(canal_id, reason), canal_id))

        @tool
        @metered
        @exclusive
        def filter_stack(filters: list[str], mode: str = "mean", weights: list[float] | None = None, top_pct: float = 92.0, k: int = 3) -> list:
            """Run dark-line filters on this tooth and STACK them into one canal map. filters from: sato, frangi,
            meijering, tophat, lcr, gabor, negative (the inverted film), dog, objectness (SimpleITK). mode: "mean", "min" (every filter must agree), or
            "kmeans" / "gmm" = cluster the per-pixel filter responses into k groups (2-5) and take the canal group.
            Lines found along the root become candidates S1, S2 ... (accept_candidate). Try different stacks and modes;
            lower top_pct = more lines, higher = stricter."""
            if me.nstack >= me.MAX_STACKS:
                return [{"type": "text", "text": f"Rejected: {me.MAX_STACKS} filter stacks already run. Use what they showed (S candidates, evidence) or submit."}]
            text, pic = me.filter_stack(filters, mode, weights, top_pct, k)
            return [{"type": "text", "text": text}] + ([{"type": "image", "base64": pic, "mime_type": "image/jpeg"}] if pic else [])

        @tool
        @metered
        @exclusive
        def lab_candidates() -> list:
            """After YOU wrote and ran Python in the sandbox (import lab from /skills/trace-lab, see its SKILL.md: any
            skimage / OpenCV / SimpleITK filters, k-means / GMM on a stack of them) and finished with lab.save(...):
            load your lines as candidates L1, L2 ... and see your picture. Then accept_candidate."""
            if me.nstack >= me.MAX_STACKS + 2:
                return [{"type": "text", "text": "Rejected: enough lab runs. Use what they showed or submit."}]
            text, pic = me.lab_candidates()
            return [{"type": "text", "text": text}] + ([{"type": "image", "base64": pic, "mime_type": "image/png"}] if pic else [])

        @tool
        @metered
        @exclusive
        def move_point(canal_id: str, index: int, x: int, y: int, reason: str) -> list:
            """Fix ONE wrong waypoint of an existing trace (index counts from 0 at the orifice; see the list in the
            last answer). Better than set_trace when most of the trace is right."""
            return me._seen(me.guarded(('move', canal_id, index, x, y), lambda: me.move_point(canal_id, index, x, y, reason), canal_id))

        @tool
        @metered
        @exclusive
        def extend_trace(canal_id: str, end: str, x: int, y: int, reason: str) -> list:
            """Make a too-short trace longer: end is "apex" or "orifice", (x, y) the grid point it should reach."""
            return me._seen(me.guarded(('ext', canal_id, end, x, y), lambda: me.extend_trace(canal_id, end, x, y, reason), canal_id))

        @tool
        @metered
        @exclusive
        def trim_trace(canal_id: str, end: str, length_px: int, reason: str) -> list:
            """Cut length_px off the "apex" or "orifice" end of a trace that runs too far (into bone, past the apex)."""
            return me._seen(me.guarded(('trim', canal_id, end, length_px), lambda: me.trim_trace(canal_id, end, length_px, reason), canal_id))

        @tool
        @metered
        @exclusive
        def edit_mask(op: str, label: str, polygon: list[list[int]], reason: str) -> list:
            """Correct the segmentation: op "add"/"erase", label "tooth"/"pulp", polygon of [x,y] grid points."""
            return me._seen(me.guarded(('mask', op, label, str(polygon)), lambda: me.edit_mask(op, label, polygon, reason)))

        @tool
        @metered
        @exclusive
        def extend_root(canal_id: str, to_x: int, to_y: int, reason: str) -> list:
            """PHASE 0, the easy way to fix a tooth outline that stops short of the real apex: give the canal whose end is too short
            and the x, y (grid pixels) of the REAL root tip. The code adds the missing root tip (as wide as the root there; refused
            if the picture there is as dark as bone) and re-runs the tracer."""
            return me._seen(me.guarded(('extend_root', canal_id, to_x, to_y), lambda: me.extend_root(canal_id, to_x, to_y, reason), canal_id))

        @tool
        @metered
        @exclusive
        def mask_ok(reason: str) -> list:
            """PHASE 0: you looked at every apical third and the blue outline already reaches the root tips: say why (per root)."""
            if me.pending_mask:
                return me._seen("Rejected: retrace the changed mask first.")
            if not reason.strip():
                return me._seen("Rejected: state the visible outline evidence for each root.")
            if me.looks < 3:
                return me._seen("Rejected: look at the apical third of each root first (3 looks at least).")
            me.changes.append(f"mask: outline checked at every apex, left as it was: {reason[:200]}")
            me.mask_open = False
            return me._seen("Outline accepted. Phase 0 is done: trace the canals now.")

        @tool
        @metered
        @exclusive
        def retrace() -> list:
            """After edit_mask: run the standard tracer again on the corrected mask."""
            return me._seen(me.retrace())

        @tool
        @metered
        def check_two_canals(canal_id: str) -> list:
            """For a canal marked possible_two_canals: zoom on its double-width stretch and see the two darkest lines
            inside it, with measurements. Call it before judge_two_canals."""
            text, pic = me.check_two_canals(canal_id)
            return [{"type": "text", "text": text}] + ([{"type": "image", "base64": pic, "mime_type": "image/jpeg"}] if pic else [])

        @tool
        @metered
        @exclusive
        def judge_two_canals(canal_id: str, verdict: str, reason: str) -> list:
            """Your verdict on a possible_two_canals canal after check_two_canals. verdict: "two" (two canals pressed
            together), "one" (a single oval or wide canal), "unsure" (this view cannot tell). reason = what you saw."""
            return [{"type": "text", "text": me.judge_two_canals(canal_id, verdict, reason)}]

        @tool
        @exclusive
        def note(finding: str) -> str:
            """Write down ONE finding in a line (box or canal, what you saw, coordinates). Older pictures are dropped from your history, your notes are shown again with every look; free, use it after each look."""
            me.notes.append(finding.strip()[:240])
            return f"Noted ({len(me.notes)}). Do not look at the same box again: use your notes."

        @tool
        @exclusive
        def submit_decision(decision: str) -> str:
            """Your final decision: per root the canals you stand behind, what you changed and why, what is unsure."""
            if not me.result["canals"]:
                return "Not recorded: no supported canal trace to review."
            if me.pending_mask:
                return "Not recorded: corrected outline has no successful retrace. Call retrace first."
            if me.mask_open:
                return "Not recorded: " + me.PHASE0[len("Rejected: "):]
            mentioned = set(re.findall(r"\b[A-Za-z]+[0-9]+\b", decision))
            missed = [c for c in me.candidates() if c not in mentioned]
            if missed:
                return (f"Not recorded: say for each of {', '.join(missed)} whether it is a hidden canal (accept_candidate) "
                        "or not, and why, after checking it against the processing images. Then submit again.")
            open_ = [c["id"] for c in me.result["canals"] if c.get("paired") and not c["paired"].get("verdict")]
            if open_:
                return (f"Not recorded: {', '.join(open_)} is marked possible_two_canals and has no verdict. Call "
                        "check_two_canals, then judge_two_canals, then submit again.")
            need = min(len(me.result.get("roots") or [1]), 2)
            if me.need_delegate and me.delegated < need:
                me.deleg_refused += 1
                return (f"Not recorded: you have sent {me.delegated} job(s) to the computer-vision engineer, and this film needs {need}. "
                        "Call task(subagent_type=\"cv-engineer\", description=...) now, one job per root (the apex outline check and an accurate "
                        "redraw of that root's canals). Several roots in ONE reply run in parallel. Read each report, look again, then submit.")
            flagged = [c["id"] for c in me.result["canals"] if me.check_flags(c) and c["id"] not in mentioned]
            if flagged:
                return (f"Not recorded: {', '.join(flagged)} still carries a \"check\" note in the traces list. Fix it (move_point / extend_trace / "
                        "set_trace), or name it in the decision with the image evidence for why it stands as drawn, and what the dentist should "
                        "verify. Then submit again.")
            if "outline" not in decision.lower():
                return ("Not recorded: for each root say whether the blue tooth outline reaches the real root tip (apex) and what "
                        "you did about it (edit_mask + retrace if the outline is too short or spills past the root). Look at "
                        "the apical third first. Then submit again.")
            low = decision.lower()
            lacking = [w for w in ("operation plan", "access", "working length") if w not in low]
            if lacking:
                return ("Not recorded: the decision has no operation plan part (missing: " + ", ".join(lacking) + "). After the per-root "
                        "canals, add the section headed \"Operation plan\": access, canals to find, working length per canal, shaping, "
                        "irrigation, obturation, risks, questions for the clinical exam. Then submit again.")
            missing = [c["id"] for c in me.result["canals"] if c["id"] not in mentioned]
            if missing:
                return "Not recorded: review every current canal by ID. Missing " + ", ".join(missing)
            me.decision = decision
            return "Recorded. Reply with a two-line summary and stop."

        return [look, evidence, check_two_canals, judge_two_canals, filter_stack, lab_candidates, set_trace, move_point, extend_trace, trim_trace, accept_candidate, delete_trace, edit_mask,
                retrace, extend_root, mask_ok, note, submit_decision]


def demo():
    import tempfile
    d = tempfile.mkdtemp()
    img = np.full((400, 300), 160, np.uint8)
    cv2.polylines(img, [np.array([[150, 60], [170, 180], [150, 340]], np.int32)], False, 90, 7)
    cv2.imwrite(os.path.join(d, "image.png"), img)
    tooth = np.zeros(img.shape, np.uint8)
    tooth[30:370, 80:230] = 1
    np.save(os.path.join(d, "mask.npy"), tooth)
    np.save(os.path.join(d, "tooth.npy"), tooth)
    json.dump({"mm_per_px": 0.02}, open(os.path.join(d, "roi.json"), "w"))
    base = {"canals": [], "roots": [{"root": 1, "name": "single root"}], "axis": {"crown_xy": [150, 30], "apex_xy": [150, 370]}}
    r = Reviewer(d, copy.deepcopy(base))
    r.set_trace("C1", 1, [[150, 60], [165, 190], [150, 340]], "test")  # rough waypoints
    assert r.set_trace("C2", 1, [[-1, 80], [150, 250]], "out", snap=False).startswith("Rejected")
    assert r.set_trace("C2", 1, [[150, 80], [150, 80]], "same").startswith("Rejected")
    assert r.support(r.result["canals"][0]["centreline"]) > 0.8, "snap did not follow the dark line"
    assert r.set_trace("C2", 1, [[110, 60], [110, 340]], "plain dentin").startswith("Rejected")
    assert r.set_trace("C2", 1, [[150, 60], [165, 190], [150, 340]], "copy").startswith("Rejected: that path is already")
    assert r.set_trace("C1", 1, [[110, 60], [110, 340]], "moved", snap=False).startswith("Rejected")
    assert r.delete_trace("C1", "only canal").startswith("Rejected")
    n0 = len(r.result["canals"][0]["centreline"])
    mid = r.result["canals"][0]["centreline"][n0 // 2]
    assert r.move_point("C1", n0 // 2, mid[0] + 2, mid[1], "nudge").startswith("C1 drawn")
    assert r.move_point("C1", n0 // 2, 10, 10, "off the tooth").startswith("Rejected") and r.move_point("C1", 999, 1, 1, "x").startswith("Rejected")
    L0 = r.result["canals"][0]["length_px"]
    assert r.trim_trace("C1", "apex", 40, "too long").startswith("C1 drawn") and r.result["canals"][0]["length_px"] < L0 - 30
    assert r.extend_trace("C1", "apex", 150, 340, "to apex").startswith("C1 drawn") and r.result["canals"][0]["length_px"] > L0 - 30
    assert r.trim_trace("C1", "apex", 5000, "x").startswith("Rejected") and r.extend_trace("C1", "side", 1, 1, "x").startswith("Rejected")
    r.events.clear()
    r.guarded(("move", "C1", 0), lambda: r.move_point("C1", 0, 10, 10, "x"), "C1")
    ev = r.events[-1]
    assert ev["status"] == "rejected" and ev["tool"] == "move_point" and ev["before"] and ev["after"] is None, ev
    assert _kinks([[0, 0], [60, 60], [0, 120], [60, 180], [0, 240]]) >= 3 and _kinks([[0, 0], [20, 100], [60, 200]]) == 0
    m3 = r.set_trace("C3", 1, [[10, 10], [10, 390]], "outside")
    assert m3.startswith("Rejected") and "Waypoint 0 (10,10) is outside; the nearest tooth pixel is (80," in m3, m3
    cv2.line(r.g, (190, 60), (190, 340), 0, 5)  # a second dark line for the candidate
    msg, pic = r.filter_stack(["sato", "tophat", "lcr"], "mean")
    assert pic and r.stack_cands and abs(np.mean([p[0] for p in r.stack_cands["S1"]["centreline"]]) - 190) < 8, msg
    assert r.accept_candidate("S1", "C6", 1, "stack").startswith("C6 drawn"), "stack candidate not acceptable"
    r.delete_trace("C6", "test")
    m_, p_ = r.filter_stack(["sato", "objectness", "lcr"], "min", None, 90, 3)
    assert p_ and abs(np.mean([q[0] for q in r.stack_cands["S1"]["centreline"]]) - 190) < 8, m_
    for mode in ("kmeans", "gmm"):  # the cluster modes run through the tool path (their accuracy is checked in lab.py)
        assert r.filter_stack(["sato", "objectness", "lcr"], mode, None, 90, 3)[1], mode
    assert r.filter_stack(["sato"], "bogus")[1] is None and r.filter_stack(["sato"], "gmm", None, 90, 9)[1] is None
    r.nstack -= 3
    r.filter_stack(["sato", "tophat", "lcr"], "mean")
    sh = r.shown[-1]
    assert os.path.exists(os.path.join(d, "layers", "stack1.png")) and os.path.exists(os.path.join(d, "maps", "stack1.png")) and sh["cands"] and sh["layer"]["bbox"][2] > sh["layer"]["bbox"][0]
    assert r.filter_stack(["nope"])[1] is None and r.filter_stack(["sato"], "mean", [1, 2])[1] is None
    r.result["hidden_search"] = {"rejected": [{"centreline": [[190, 60], [190, 340]]}]}
    assert r.accept_candidate("R1", "C4", 1, "x").startswith("C4 drawn") and r.accept_candidate("R9", "C5", 1, "x").startswith("No")
    r.result["canals"][-1]["methods"] = ["lcr", "root-completion"]  # faint tracer canal: not the model's to delete
    assert r.delete_trace("C4", "x").startswith("Rejected")
    r.result["canals"][-1]["methods"] = ["ai-edit"]
    r.delete_trace("C4", "x")
    assert r.result["canal_count"] == 1 and r.result["vertucci_type"] == "I"
    r.edit_mask("add", "pulp", [[140, 60], [180, 60], [180, 100], [140, 100]], "chamber")
    assert (r.mask == 7).sum() > 1000 and (np.load(os.path.join(d, "mask.npy")) == 7).sum() == 0
    assert r.edit_mask("erase", "tooth", [[0, 0], [299, 0], [299, 399], [0, 399]], "x").startswith("Rejected")
    assert len(r.picture()) > 1000
    assert r.pending_mask and "retrace" in r.guarded(("set",), lambda: "ok")
    from unittest.mock import Mock
    r.sb = Mock()
    r.sb.upload_files.return_value = []
    r.sb.execute.return_value.exit_code = 1
    assert r.retrace().startswith("Rejected") and not r.pending_mask and (r.mask == 7).sum() == 0  # failed retrace restores
    r.sb.download_files.assert_not_called()
    r.edit_mask("add", "pulp", [[140, 60], [180, 60], [180, 100], [140, 100]], "chamber again")
    r.sb.execute.return_value.exit_code = 0
    r.sb.download_files.return_value = [Mock(content=json.dumps(r.result))]
    assert r.retrace().startswith("Tracer re-run") and not r.pending_mask and not r.stack_cands
    # loop guard: a refused call resent is refused as a repeat, MAX_FAILS refusals in a row close editing, a good edit resets it
    r.fails, r.tried = {}, set()
    bad = lambda: r.guarded(("set", "C9", 1, "x", True), lambda: "Rejected: test")  # noqa: E731
    assert bad() == "Rejected: test" and "already sent" in bad()
    for _ in range(4):
        bad()
    assert "is closed" in r.guarded(("other",), lambda: "ok")
    r.fails.clear()
    assert r.guarded(("good",), lambda: "ok") == "ok" and not r.fails and not r.tried
    t = {x.name: x for x in r.tools()}
    r.calls = r.BUDGET - 2
    assert "Budget: 1 tool call" in t["look"].invoke({"box": [0, 0, 9, 9]})[-1]["text"]
    assert "not counted" in t["look"].invoke({"box": [0, 0, 9, 9]})[0]["text"] and r.calls == r.BUDGET - 1  # same view, same state: free
    r.calls = r.BUDGET
    assert t["look"].invoke({"box": [1, 2, 3, 4]})[0]["text"].startswith(f"Rejected: the {r.BUDGET}-call budget")
    assert t["submit_decision"].invoke({"decision": "ok"}).startswith("Not recorded") or r.decision
    # two canals pressed together: code finds both lines, a verdict is required, the canal count does not change
    d2 = tempfile.mkdtemp()
    im2 = np.full((400, 300), 180, np.uint8)
    im2[50:350, 133:168] = 140
    im2[50:350, 137:144] = 100
    im2[50:350, 157:164] = 100
    cv2.imwrite(os.path.join(d2, "image.png"), cv2.GaussianBlur(im2, (0, 0), 1))
    np.save(os.path.join(d2, "mask.npy"), tooth)
    np.save(os.path.join(d2, "tooth.npy"), tooth)
    json.dump({"mm_per_px": 0.02}, open(os.path.join(d2, "roi.json"), "w"))
    edges = [[[x, y] for y in range(90, 311, 20)] for x in (133, 168)]
    q = Reviewer(d2, {"canal_count": 1, "roots": [{"root": 1, "name": "single root", "configuration": "1", "vertucci_type": "I"}],
                      "axis": {"crown_xy": [150, 30], "apex_xy": [150, 370]},
                      "canals": [{"id": "C1", "root": 1, "kind": "visible", "centreline": [[150, 60], [150, 340]], "schneider_deg": 0,
                                  "paired": {"edges": edges}},
                                 {"id": "C2", "root": 1, "kind": "visible", "centreline": [[200, 60], [200, 340]], "schneider_deg": 0}]})
    q.result["canal_count"] = 1
    tq = {x.name: x for x in q.tools()}
    q.calls = q.BUDGET
    assert tq["submit_decision"].invoke({"decision": "done"}).startswith("Not recorded: C1")
    q.calls = 0
    assert q.check_two_canals("C2")[0].startswith("Rejected") and q.judge_two_canals("C1", "two", "x").startswith("Rejected: call check")
    msg, pic = q.check_two_canals("C1")
    xs = [float(np.mean([v[0] for v in ln])) for ln in q.pairs["C1"]["lines"]]
    assert pic and abs(xs[0] - 140) < 4 and abs(xs[1] - 160) < 4, (xs, msg)
    assert q.judge_two_canals("C1", "maybe", "x").startswith("Rejected")
    assert q.judge_two_canals("C1", "two", "two lines all the way").startswith("Recorded")
    c1 = q._canal("C1")
    assert c1["paired"]["verdict"] == "two" and len(c1["paired"]["proposed"]) == 2
    assert q.result["canal_count"] == 1 and q.result["roots"][0]["vertucci_type"] == "I"
    assert q.judge_two_canals("C1", "one", "oval").startswith("Recorded") and "proposed" not in q._canal("C1")["paired"]
    assert tq["submit_decision"].invoke({"decision": "done"}).startswith("Not recorded: C1, C2 still carries")  # flagged canals must be named
    assert tq["submit_decision"].invoke({"decision": "done C10 C2"}).startswith("Not recorded: C1 still")
    assert tq["submit_decision"].invoke({"decision": "done C1 C2"}).startswith("Not recorded: for each root")
    assert tq["submit_decision"].invoke({"decision": "done C1 C2, outline reaches the apex. Operation plan: access, working length"}).startswith("Recorded")

    # parallel tool calls (LangGraph runs them in threads): the budget stays exact and edits never overlap
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    r.calls, r.fails, r._seen = 0, {}, lambda text, box=None, negative=False: (time.sleep(0.01), [{"type": "text", "text": text}])[1]
    with ThreadPoolExecutor(16) as ex:
        outs = list(ex.map(lambda i: t["look"].invoke({"box": [0, 0, 10, 10 + i]})[0]["text"], range(r.BUDGET + 4)))
    assert sum(o.startswith("Rejected") for o in outs) == 4 and r.calls == r.BUDGET + 4, (r.calls, outs)
    busy, peak, mu = [0], [0], threading.Lock()
    def slow(cid, *a):
        with mu:
            busy[0] += 1; peak[0] = max(peak[0], busy[0])
        time.sleep(0.2)
        with mu:
            busy[0] -= 1
        return f"{cid} drawn"
    r.set_trace, r.calls = slow, 0
    r.events.clear()
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda c: t["set_trace"].invoke({"canal_id": c, "root": 1, "points": [[1, 1], [2, 2]], "reason": "x"}), ["C7", "C8"]))
    assert peak[0] == 1, "two edits ran at the same time"
    assert sorted(e["canal_id"] for e in r.events) == ["C7", "C8"], r.events
    # phase 0: no canal edit until the outline is checked; extend_root draws the missing tip
    r.mask_open = True
    assert r.guarded(("set", "C1"), lambda: "ok", "C1").startswith("Rejected: PHASE 0")
    r.retrace = lambda: "retraced"
    end = r.result["canals"][0]["centreline"][-1]
    assert r.extend_root("C1", end[0], end[1] - 50, "x").startswith("Rejected")  # points back up the canal
    before = int(r.tooth.sum())
    assert r.extend_root("C1", end[0], min(end[1] + 40, 395), "tip").endswith("retraced") and r.tooth.sum() > before and not r.mask_open
    print("review tools ok")


if __name__ == "__main__":
    demo()
