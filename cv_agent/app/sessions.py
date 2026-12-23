"""Local single-process run registry. A browser subscribes to a job, never owns it."""
import asyncio
import json
import re
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

from team.run_budget import LIMIT
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

lock = threading.RLock()
jobs = {}
ID = re.compile(r"[a-z0-9_]+")
INPUTS = ("image.png", "image.dcm", "mask.npy", "mask.png", "mask_model.png", "mask_changes.png",
          "selection.json", "teeth.npy", "tooth.npy", "meta.json", "mask_edits.json", "doctor.json", "public")


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
    tmp.replace(path)


def resolve(root, cid):
    case, _, rid = cid.partition("-")
    if not ID.fullmatch(case) or ("-" in cid and not re.fullmatch("[0-9a-f]{12}", rid)):
        raise HTTPException(404, "unknown case")
    d = Path(root) / case
    if rid:
        d = d / "runs" / cid
    if not d.is_dir():
        raise HTTPException(404, "unknown case")
    return d


def current(d):
    name = read(d / "current.json")
    if not name or "-" in d.name:
        return d
    if not isinstance(name, str) or not name.startswith(d.name + "-"):
        raise HTTPException(409, "Invalid run reference")
    return resolve(d.parent, name)


def snapshot(d, legacy=False):
    target = d / "runs" / (d.name + "-" + uuid.uuid4().hex[:12])
    target.mkdir(parents=True)
    for name in INPUTS:
        if (d / name).is_file():
            shutil.copy2(d / name, target / name)
    if legacy:
        for name in ("roi.json", "result.json", "decision.md", "trace.py", "search_log.md", "mask_ai.png", "overlay.png"):
            if (d / name).is_file():
                shutil.copy2(d / name, target / name)
        for name in ("layers", "maps"):
            if (d / name).is_dir():
                shutil.copytree(d / name, target / name)
        write(target / "run.json", {"mode": "legacy", "started": int((d / "result.json").stat().st_mtime * 1000)})
    return target


def detach(d):
    # Preserve pre-session installations once. The null pointer hides stale root-level outputs.
    if not (d / "current.json").exists() and (d / "result.json").exists():
        snapshot(d, legacy=True)
    write(d / "current.json", None)


def has_output(d):
    return "-" in d.name or not (d / "current.json").exists()


class Job:
    def __init__(self, folder, mode):
        self.folder = folder
        self.stop = threading.Event()
        self.done = False
        self.lines = []
        self.info = {"mode": mode, "started": int(time.time() * 1000)}
        self.limit = 600 if mode == "agent" else LIMIT
        self.deadline = None if mode == "agent" else time.monotonic() + self.limit - 1  # agent runs: no time limit

        self.answer_ready = threading.Event()
        self.question = None
        self.answer = None
        self.answer_by = 0.0

    def ask_outline(self):
        """Interrupt only this run. Refreshing the SSE stream replays the pending question."""
        with lock:
            seconds = 30 if self.deadline is None else min(30, self.deadline - time.monotonic() - 120)
            if seconds < 1 or self.stop.is_set():
                return None
            token = uuid.uuid4().hex
            self.answer_ready.clear()
            self.answer = None
            self.question = token
            self.answer_by = time.monotonic() + seconds
        yield {"type":"outline_question", "run_id":self.folder.name, "token":token,
               "expires":int((time.time()+seconds)*1000)}
        while not self.stop.is_set() and time.monotonic() < self.answer_by:
            if self.answer_ready.wait(0.1):
                break
        with lock:
            self.question = None
            reply = self.answer or {"marks":[], "choice":"stopped" if self.stop.is_set() else "timeout"}
        yield {"type":"outline_answer", "run_id":self.folder.name, **reply}
        return reply

    def answer_outline(self, token, reply):
        with lock:
            if (not self.question or token != self.question or self.answer_ready.is_set()
                    or self.done or self.stop.is_set() or time.monotonic() >= self.answer_by):
                raise HTTPException(409, "The agent has already resumed.")
            self.answer = reply
            self.answer_ready.set()

    def start(self, produce):
        with lock:
            case = self.folder.parent.parent
            write(self.folder / "run.json", self.info)
            write(case / "current.json", self.folder.name)
            jobs[case.name] = self
            try:
                threading.Thread(target=self.work, args=(produce,), daemon=True).start()
            except Exception:
                jobs.pop(case.name)
                raise

    def bounded(self, produce):
        """Only this consumer publishes events. A blocked provider cannot keep the UI open."""
        messages = queue.Queue()

        def run():
            try:
                for event in produce(self.stop):
                    messages.put(event)
            except Exception as exc:
                messages.put(exc)
            finally:
                messages.put(None)

        threading.Thread(target=run, daemon=True).start()
        while True:
            remaining = None if self.deadline is None else self.deadline - time.monotonic()
            try:
                if remaining is not None and remaining <= 0:
                    raise queue.Empty
                item = messages.get(timeout=remaining)
            except queue.Empty:
                self.stop.set()
                write(self.folder / "expired.json", {"limit": self.limit})
                yield {"type": "error", "message": f"{self.limit // 60}-minute limit reached. Review incomplete. Do not use partial traces as a plan."}
                return
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def work(self, produce):
        try:
            with (self.folder / "events.jsonl").open("w", encoding="utf-8") as log:
                for event in self.bounded(produce):
                    line = encode(event)
                    log.write(line + "\n")
                    log.flush()
                    self.lines.append(line)
                    if event["type"] in ("error", "final"):
                        break
        except Exception as exc:
            line = encode({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            self.lines.append(line)
            with (self.folder / "events.jsonl").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
        finally:
            with lock:
                self.done = True
                jobs.pop(self.folder.parent.parent.name, None)

    async def follow(self):
        i = 0
        while True:
            if i < len(self.lines):
                yield self.lines[i]
                i += 1
            elif self.done:
                break
            else:
                await asyncio.sleep(0.12)


def encode(event):
    return json.dumps(event | {"at_ms": int(time.time() * 1000)}, default=str, allow_nan=False)


def stream(folder, job=None):
    async def events():
        terminal = False
        if job:
            async for line in job.follow():
                terminal = json.loads(line)["type"] in ("error", "final")
                yield f"data: {line}\n\n"
        elif (folder / "events.jsonl").exists():
            with (folder / "events.jsonl").open(encoding="utf-8") as log:
                for line in log:
                    try:
                        terminal = json.loads(line)["type"] in ("error", "final")
                    except json.JSONDecodeError:
                        break
                    yield f"data: {line.strip()}\n\n"
        if not terminal:
            error = encode({"type": "error", "message": "Run interrupted. Earlier steps are available for review."})
            yield f"data: {error}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
