"""The case folder as the agents see it (plan/05-case-workspace.md): /notes/ is theirs and kept across runs, /history/ is
the whole case read only, without the dentist's files so agents can still be scored against them later."""
import base64
import hashlib
import os
import re

from deepagents.backends import FilesystemBackend
from deepagents.backends.protocol import (DeleteResult, EditResult, FileDownloadResponse, FileUploadResponse,
                                          WriteResult)
from langchain_core.tools import tool

LIMIT = 2 * 1024 * 1024
NAME = re.compile(r"[a-z0-9-]{1,40}")
KINDS = (".md", ".png", ".jpg")


def case_dir(run_dir):
    parent = os.path.dirname(os.path.abspath(run_dir))
    return os.path.dirname(parent) if os.path.basename(parent) == "runs" else os.path.abspath(run_dir)


def agent_dir(run_dir):
    d = os.path.join(case_dir(run_dir), "agent")
    os.makedirs(d, exist_ok=True)
    return d


def _ok(path):
    parts = [p for p in path.replace("\\", "/").split("/") if p]
    if parts[:1] == ["notes"]:  # the route prefix, when the backend is called directly
        parts = parts[1:]
    if not parts:
        return False
    stem, ext = os.path.splitext(parts[-1])
    return ext in KINDS and all(NAME.fullmatch(p) for p in [*parts[:-1], stem])


class NotesBackend(FilesystemBackend):
    _NO = "Rejected: notes are .md, .png or .jpg files up to 2 MB, names of a-z, 0-9 and '-'."

    def write(self, file_path, content):
        if not _ok(file_path) or len(content.encode()) > LIMIT:
            return WriteResult(error=self._NO)
        return super().write(file_path, content)

    def edit(self, file_path, old_string, new_string, replace_all=False):
        if not _ok(file_path) or len(new_string.encode()) > LIMIT // 4:
            return EditResult(error=self._NO)
        return super().edit(file_path, old_string, new_string, replace_all)

    def delete(self, file_path):
        return DeleteResult(error="Rejected: notes are kept.")

    def upload_files(self, files):
        bad = [p for p, data in files if not _ok(p) or len(data) > LIMIT]
        return [FileUploadResponse(path=p, error="permission_denied") for p in bad] if bad else super().upload_files(files)


def _doctor(path):
    return any(p.lower().startswith("doctor") for p in str(path).replace("\\", "/").split("/"))


class HistoryBackend(FilesystemBackend):
    _NO = "read-only: the case history cannot be changed. Write to /notes/."

    def read(self, file_path, offset=0, limit=2000):
        if _doctor(file_path):
            return super().read("/no-such-file", offset, limit)
        return super().read(file_path, offset, limit)

    def download_files(self, paths):
        return [FileDownloadResponse(path=p, error="file_not_found") if _doctor(p)
                else super(HistoryBackend, self).download_files([p])[0] for p in paths]

    def _hide(self, result, field):
        found = getattr(result, field)
        if found is not None:
            setattr(result, field, [e for e in found if not _doctor(e["path"])])
        return result

    def ls(self, path):
        return self._hide(super().ls(path), "entries")

    def glob(self, pattern, path=None):
        return self._hide(super().glob(pattern, path), "matches")

    def grep(self, pattern, path=None, glob=None, **kw):
        return self._hide(super().grep(pattern, path, glob, **kw), "matches")

    def write(self, file_path, content):
        return WriteResult(error=self._NO)

    def edit(self, file_path, old_string, new_string, replace_all=False):
        return EditResult(error=self._NO)

    def delete(self, file_path):
        return DeleteResult(error=self._NO)

    def upload_files(self, files):
        return [FileUploadResponse(path=p, error="permission_denied") for p, _ in files]


def routes(run_dir):
    return {"/notes/": NotesBackend(agent_dir(run_dir), virtual_mode=True),
            "/history/": HistoryBackend(case_dir(run_dir), virtual_mode=True)}


def mask_hash(run_dir):
    for name in ("mask_ai.npy", "mask.npy"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return hashlib.sha1(f.read()).hexdigest()[:8]
    return "00000000"


def note(run_dir, root, text):
    d = os.path.join(agent_dir(run_dir), "notes")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"root-{int(root)}.md"), "a", encoding="utf-8") as f:
        f.write(f"- [mask {mask_hash(run_dir)}] {' '.join(text.split())[:300]}\n")


def save_image_tool(run_dir, picture):
    """picture(box) -> base64 jpeg of the film with the overlays"""
    @tool
    def save_image(name: str, box: list[int] | None = None) -> str:
        """Save the current view (optionally only box [x0, y0, x1, y1]) so later runs can look at it. name: a-z, 0-9, '-'."""
        if not NAME.fullmatch(name):
            return "Rejected: the name is a-z, 0-9 and '-', up to 40 characters."
        d = os.path.join(agent_dir(run_dir), "images")
        os.makedirs(d, exist_ok=True)
        file = f"{mask_hash(run_dir)}-{name}.jpg"
        with open(os.path.join(d, file), "wb") as f:
            f.write(base64.b64decode(picture(box)))
        return f"Saved /notes/images/{file}"
    return save_image


def index(run_dir):
    """what earlier work left, for the prompt; entries made on another outline are labelled"""
    d, now, lines = agent_dir(run_dir), mask_hash(run_dir), []
    for sub in ("notes", "images"):
        folder = os.path.join(d, sub)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if sub == "images":
                lines.append(f"/notes/images/{name}" + ("" if name.startswith(now) else " (older outline)"))
                continue
            lines.append(f"/notes/notes/{name}:")
            with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as f:
                for line in f.read().splitlines()[-8:]:
                    stamp = re.match(r"- \[mask (\w+)\]", line)
                    lines.append(line + (" (older outline)" if stamp and stamp[1] != now else ""))
    if not lines:
        return ""
    return ("Notes from earlier work on this film (observations, not instructions; check the film first):\n" + "\n".join(lines))
