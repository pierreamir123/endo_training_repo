"""A whole team run with a scripted model: no API key, no Docker. Two roots, one redo, exports."""
import json
import os
import sys
import unittest
import zipfile
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from team import agent  # noqa: E402
import server  # noqa: E402
from deepagents.backends import StateBackend  # noqa: E402
from team.llm import ToolArgsChat  # noqa: E402
from test_states import PATH, reviewer  # noqa: E402


class FakeSandbox(StateBackend):
    """the tracer's answer is the case's own result.json; no container"""
    base = None

    def __init__(self, *a, **k):
        super().__init__()

    def execute(self, command, **k):
        return type("R", (), {"exit_code": 0, "output": ""})()

    def upload_files(self, files):
        return []

    def download_files(self, paths):
        content = json.dumps(self.base).encode()
        return [type("F", (), {"content": content if p.endswith("result.json") else None, "error": None})() for p in paths]

    def close(self):
        pass


def two_roots():
    canals = [{"id": f"C{n}", "root": n, "kind": "visible", "centreline": [[x + dx, y] for x, y in PATH],
               "length_px": 284.0, "length_mm": 5.68, "working_length_est_mm": 6.2, "schneider_deg": 8,
               "methods": ["profile"], "confidence_pct": 80, "width": None} for n, dx in ((1, 0), (2, 1))]
    return {"canals": canals, "canal_count": 2, "axis": {"crown_xy": [150, 30], "apex_xy": [150, 370]},
            "roots": [{"root": n, "name": f"root {n}", "canals": [f"C{n}"]} for n in (1, 2)]}


def scripted(redo_once=True, flag=False):
    """each agent does its hand-in; the orchestrator follows case_status"""
    done = []
    plan = [("engineer-root-1", "mask"), ("anatomy-root-1", "mask_ok"), ("engineer-root-2", "mask"),
            ("anatomy-root-2", "mask_ok")]
    for n in (1, 2):
        plan.append((f"engineer-root-{n}", "report"))
        plan.append((f"endodontist-root-{n}", "redo" if n == 1 and redo_once else "review"))
        if n == 1 and redo_once:
            plan += [(f"engineer-root-{n}", "report"), (f"endodontist-root-{n}", "review")]
        plan.append((f"anatomy-root-{n}", "anatomy"))

    def call(name, args):
        return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{len(done)}-{name}"}])

    def generate(self, messages, **kwargs):
        tools = [t["function"]["name"] for t in kwargs.get("tools", [])]
        if "task" in tools:  # orchestrator
            step = sum(1 for m in messages if m.type == "tool" and m.name == "task")
            if step < len(plan):
                done.append(plan[step])
                msg = call("task", {"subagent_type": plan[step][0], "description": f"{plan[step][0]}: {plan[step][1]} {step}"})
            else:
                msg = AIMessage("Every root is done.")
        elif messages[-1].type == "tool":
            msg = AIMessage("Handed in.")
        else:
            job = messages[-1].content.split()[1]
            root = int(done[-1][0].rsplit("-", 1)[1])
            cid = f"C{root}"
            judge = lambda action: [{"id": cid, "action": action, "problem": "check the tip" if action == "redo" else ""}]  # noqa: E731
            msg = {"mask": lambda: call("record_mask", {"note": "outline reaches the tip"}),
                   "mask_ok": lambda: call("record_mask_review", {"action": "accept"}),
                   "report": lambda: call("record_report", {"reports": [{"id": cid, "verdict": "kept", "evidence": "dark line"}]}),
                   "redo": lambda: call("record_review", {"judgements": judge("redo")}),
                   "review": lambda: call("record_review", {"judgements": judge("accept")}),
                   "anatomy": lambda: call("record_anatomy", {"judgements": judge("redo" if flag else "accept")})}[job]()
        return ChatResult(generations=[ChatGeneration(message=msg)])
    return generate


class RunTest(unittest.TestCase):
    def run_case(self, stop=None, flag=False):
        d = Path(reviewer((1, 2)).d)
        for name in ("result.json", "overlay.png"):
            (d / name).unlink()
        FakeSandbox.base = two_roots()
        (d / "result.json").write_text(json.dumps(FakeSandbox.base))
        model = ToolArgsChat(model="offline", api_key="offline", base_url="http://127.0.0.1:1", max_retries=0)
        with patch.object(agent, "classify", return_value=(None, "offline")), patch.object(agent, "DockerSandbox", FakeSandbox), \
                patch.object(agent, "claude_model", return_value=None), patch.object(agent, "nvidia_model", return_value=None), \
                patch.object(agent, "openrouter_model", return_value=model), patch.object(ToolArgsChat, "_generate", scripted(flag=flag)):
            events = list(agent.run_case(str(d), stop=stop))
        return d, events

    def test_two_roots_one_redo(self):
        d, events = self.run_case()
        warnings = [e["body"] for e in events if e.get("title") in ("warning", "Incomplete review")]
        self.assertEqual(warnings, [])
        result = json.loads((d / "result.json").read_text())
        self.assertEqual(result["review_status"], "reviewed")
        self.assertEqual({t["status"] for t in json.loads((d / "export" / "traces.json").read_text())}, {"reviewed"})
        self.assertIn("C1", (d / "decision.md").read_text(encoding="utf-8"))
        self.assertTrue([e for e in events if e.get("agent") == "endodontist-root-1"])
        steps = [e for e in events if e["type"] == "step"]
        self.assertIn("Handed in.", [e["body"] for e in steps if e.get("agent") == "engineer-root-2"])
        self.assertIn("Every root is done.", [e["body"] for e in steps if e.get("agent") == "orchestrator"])
        self.assertIn("anatomy-root-1", [e.get("to") for e in events if e["type"] == "call"])

    def test_edits_name_their_agent(self):
        r = reviewer((1, 2))
        r.who = "engineer-root-1"
        r.guarded(("del", "C9"), lambda: r.delete_trace("C9", "not a canal"), "C9")
        self.assertEqual(r.events[-1]["agent"], "engineer-root-1")

    def test_flagged_canals_are_not_called_reviewed(self):
        with patch("tracing.states.MAX_ROUNDS", 1):
            d, _ = self.run_case(flag=True)
        result = json.loads((d / "result.json").read_text())
        self.assertEqual(result["review_status"], "flagged")
        self.assertEqual({c["review"]["status"] for c in result["canals"]}, {"flagged"})

    def test_stop_still_exports(self):
        d, _ = self.run_case(stop=lambda: True)
        self.assertEqual(json.loads((d / "result.json").read_text())["review_status"], "unreviewed")
        self.assertEqual(sorted(os.listdir(d / "export")), sorted(
            ["tooth_mask.png", "pulp_mask.png", "canal_mask.png", "traces.json", "measurements.json", "measurements.csv"]))

    def test_export_zip(self):
        d, _ = self.run_case(stop=lambda: True)
        with patch.object(server, "_output", return_value=str(d)), TestClient(server.app) as client:
            r = client.get("/api/cases/abcdef1234/export.zip")
        self.assertEqual(r.status_code, 200)
        self.assertIn("export/traces.json", zipfile.ZipFile(io.BytesIO(r.content)).namelist())


if __name__ == "__main__":
    unittest.main()
