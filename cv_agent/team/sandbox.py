"""deepagents sandbox backend: one locked-down Docker container per case.

The agent's file tools and `execute` run inside it. No network, read-only root, non-root user,
CPU/mem/pid limits; writable only /case (tmpfs) and /tmp. Skills are mounted read-only at /skills.
"""
import os
import shlex
import subprocess
import threading
import uuid
import time

from deepagents.backends.protocol import ExecuteResponse, FileDownloadResponse, FileUploadResponse
from deepagents.backends.sandbox import BaseSandbox
import deepagents.backends.sandbox as _ds

# deepagents refuses to preview images over 500 KB (the agent's apex_grid.png is bigger): raise it to 5 MB
_ds._READ_COMMAND_TEMPLATE = _ds._READ_COMMAND_TEMPLATE.replace("MAX_BINARY_BYTES = 500 * 1024", "MAX_BINARY_BYTES = 5 * 1024 * 1024")
assert "5 * 1024 * 1024" in _ds._READ_COMMAND_TEMPLATE

from paths import SKILLS

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "endo-cv-sandbox:3"  # :2 = + SimpleITK, skan; :3 = + scikit-learn
PY_START = ("import ", "from ", "# ", "#!/usr/bin/env python")
MAX_OUT = 8_000  # chars returned per command (~3k tokens; the model's whole context is 49k)


def build_image(timeout=None):
    subprocess.run(["docker", "build", "-t", IMAGE, "-f", os.path.join(HERE, "Dockerfile.sandbox"), HERE],
                   check=True, timeout=timeout)


class DockerSandbox(BaseSandbox):
    def _limit(self, seconds):
        if self.deadline is None:
            return seconds
        return min(seconds, max(0.01, self.deadline - time.monotonic()))

    def __init__(self, timeout=120, deadline=None):
        self.deadline = deadline
        if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=self._limit(10)).returncode:
            build_image(self._limit(120))
        self.timeout = timeout
        self.name = f"endo-case-{uuid.uuid4().hex[:8]}"
        subprocess.run([
            "docker", "run", "-d", "--rm", "--name", self.name,
            "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", "3g", "--cpus", "2", "--pids-limit", "128",
            "--tmpfs", "/case:rw,size=512m,uid=1000", "--tmpfs", "/tmp:rw,size=256m,uid=1000",
            "-v", f"{SKILLS}:/skills:ro",
            IMAGE, "sleep", "360" if deadline else "infinity"], check=True, capture_output=True, timeout=self._limit(20))

    _full = threading.local()  # set while read() runs: its output is a JSON envelope that must not be cut

    def read(self, file_path, offset=0, limit=2000):
        self._full.on = True
        try:
            return super().read(file_path, offset, limit)
        finally:
            self._full.on = False

    @property
    def id(self):
        return self.name

    def _exec(self, cmd, stdin=None, timeout=None):
        return subprocess.run(["docker", "exec", "-i", self.name, "sh", "-c", cmd], input=stdin,
                              capture_output=True, timeout=self._limit(timeout or self.timeout))

    def execute(self, command, *, timeout=None):
        raw_py = command.lstrip().startswith(PY_START)  # models often pass a Python script as the shell command
        try:
            r = self._exec("cd /case && python3 -", stdin=command.encode(), timeout=timeout) if raw_py else self._exec(command, timeout=timeout)
        except subprocess.TimeoutExpired:
            return ExecuteResponse(output=f"timed out after {timeout or self.timeout}s", exit_code=124)
        out = (r.stdout + r.stderr).decode("utf-8", "replace")
        cap = 8_000_000 if getattr(self._full, "on", False) else MAX_OUT
        return ExecuteResponse(output=out[-cap:], exit_code=r.returncode, truncated=len(out) > cap)

    def upload_files(self, files):
        res = []
        for path, data in files:
            q = shlex.quote(path)
            r = self._exec(f"mkdir -p \"$(dirname {q})\" && cat > {q}", stdin=data)
            res.append(FileUploadResponse(path=path, error=None if r.returncode == 0 else
                                          ("permission_denied" if b"denied" in r.stderr else
                                           r.stderr.decode(errors="replace").strip())))
        return res

    def download_files(self, paths):
        res = []
        for path in paths:
            r = self._exec(f"cat {shlex.quote(path)}")
            if r.returncode == 0:
                res.append(FileDownloadResponse(path=path, content=r.stdout))
            else:
                err = r.stderr.decode(errors="replace")
                res.append(FileDownloadResponse(path=path, error="file_not_found" if "No such" in err else
                                                ("is_directory" if "Is a directory" in err else err.strip())))
        return res

    def close(self):
        try:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=6)
        except subprocess.TimeoutExpired:
            # Timed containers also self-remove at expiry.
            pass
