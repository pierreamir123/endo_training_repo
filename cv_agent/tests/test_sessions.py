"""No Docker or API key. Exercise live reconnect, repeat runs, archives and restart recovery."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from team import agent
from app import feedback
import server
from app import sessions
from PIL import Image


def events(response):
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


class HistoryTest(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(agent, "CASES", root))
        self.client = self.enterContext(TestClient(server.app))
        self.d = Path(root) / "abcdef1234"
        self.d.mkdir()
        self.url = "/api/cases/" + self.d.name
        self.state = "/api/history/" + self.d.name
        sessions.write(self.d / "meta.json", {"id": self.d.name, "mm_per_px": None})
        teeth = np.ones((40, 40), np.uint8)
        teeth[:, 20:] = 2
        np.save(self.d / "teeth.npy", teeth)
        np.save(self.d / "mask.npy", teeth)
        self.assertEqual(self.client.post(self.url + "/select", json={"teeth": [1]}).status_code, 200)

    def test_doctor_annotations_round_trip(self):
        Image.new("L", (40, 40)).save(self.d / "image.png")
        training = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(feedback, "TRAINING", training))
        record = {
            "traces": [{"points": [[1, 2], [3, 4]], "label": "C1", "root": "Mesial", "canal_type": "IV"}],
            "roots": [{"name": "Mesial", "root_type": "Curved", "canal_type": "IV", "notes": "Review"}],
            "annotations": [
                {"annotationUID": "legacy", "metadata": {"toolName": "Length"}, "data": {"handles": {"points": [[1, 2, 0], [3, 4, 0]]}}},
                {"version": 1, "recordId": "cornerstone:test", "annotationUID": "test", "type": "ArrowAnnotate", "source": "clinician", "label": "MB orifice", "tooth": 36, "root": "Mesial", "canal": "MB", "visible": False, "reviewState": "uncertain", "metadata": {"toolName": "ArrowAnnotate"}, "data": {"handles": {"points": [[5, 6, 0], [7, 8, 0]]}}, "extension": {"preserve": True}},
            ],
        }
        self.assertEqual(self.client.post(self.url + "/doctor", json=record).status_code, 200)
        saved = self.client.get("/api/doctor/" + self.d.name).json()
        for key in record:
            self.assertEqual(saved[key], record[key])
        self.assertTrue((Path(training) / self.d.name / "doctor.json").exists())
        self.assertEqual(self.client.post(self.url + "/doctor", json={"annotations": record["annotations"]}).status_code, 200)

    def test_clear_saved_record(self):
        Image.new("L", (40, 40)).save(self.d / "image.png")
        training = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(feedback, "TRAINING", training))
        self.assertEqual(self.client.post(self.url + "/doctor", json={}).status_code, 400)
        self.client.post(self.url + "/doctor", json={"traces": [{"points": [[1, 2], [3, 4]], "label": "C1"}]})
        self.assertEqual(self.client.post(self.url + "/doctor", json={}).status_code, 200)
        self.assertEqual(self.client.get("/api/doctor/" + self.d.name).json()["traces"], [])
        self.assertFalse((Path(training) / self.d.name / "doctor.json").exists())  # an empty record is not ground truth

    def test_canvas_interrupt(self):
        sessions.write(self.d / "meta.json", {"id":self.d.name, "mm_per_px":None, "width":40, "height":40})
        waiting = threading.Event()
        captured = []
        def fake(folder, stop, ask_outline):
            stream = ask_outline()
            event = next(stream)
            captured.append(event)
            yield event
            waiting.set()
            reply = yield from stream
            captured.append(reply)

        with patch.object(agent, "run_case", fake):
            server.run(self.d.name, server.Run(ask_outline=True))
            self.assertTrue(waiting.wait(4))
            question = captured[0]
            url = "/api/replay/" + question["run_id"]
            answer = {"choice":"marked", "token":question["token"], "marks":[{"x":11,"y":14,"kind":"missing"}]}
            self.assertEqual(self.client.post(url+"/outline",json=answer | {"token":"old"}).status_code,409)
            self.assertEqual(self.client.post(url+"/outline",json=answer | {"marks":[]}).status_code,422)
            self.assertEqual(self.client.post(url+"/outline",json=answer).status_code,200)
            self.assertEqual(self.client.post(url+"/outline",json=answer).status_code,409)
            saved = events(self.client.get(url))
            self.assertEqual([e["type"] for e in saved],["outline_question","outline_answer","final"])
            self.assertEqual(captured[1]["marks"],answer["marks"])
            self.assertEqual(events(self.client.get(url)),saved)

    def test_canvas_timeout(self):
        job = sessions.Job(self.d, "agent")
        stream = job.ask_outline()
        self.assertEqual(next(stream)["type"],"outline_question")
        job.answer_by = 0
        self.assertEqual(next(stream)["choice"],"timeout")

    def test_reconnect(self):
        waiting = threading.Event()

        def fake(folder, stop):
            yield {"type": "step", "title": "first"}
            waiting.set()
            self.assertTrue(stop.__self__.wait(5))
            sessions.write(Path(folder) / "result.json", {"canals": []})

        with patch.object(agent, "run_case", fake):
            # Do not subscribe to the original response. The job must progress independently.
            server.run(self.d.name, server.Run(fdi=36, gemini_consent=True))
            self.assertTrue(waiting.wait(5))
            state = self.client.get(self.state).json()
            self.assertNotIn("gemini_consent", state)
            self.assertEqual(state["fdi"], 36)
            for op in ("run", "select", "mask/reset"):
                self.assertEqual(self.client.post(self.url + "/" + op, json={"teeth": [2]}).status_code, 409)
            self.assertTrue(self.client.post(self.url + "/stop").json()["stopping"])
            url = "/api/replay/" + state["run"]
            saved = events(self.client.get(url))
            self.assertEqual([e["type"] for e in saved], ["step", "final"])
            self.assertTrue(saved[-1]["stopped"])
            self.assertFalse(saved[-1]["export"])  # nothing written: the UI hides the ZIP link
            self.assertEqual(events(self.client.get(url)), saved)
        with patch.object(agent, "quick_case", side_effect=RuntimeError("failed")):
            self.assertEqual(events(self.client.post(self.url + "/run", json={"mode": "quick"}))[0]["type"], "error")
        self.assertEqual(len(self.client.get("/api/history").json()), 2)
        self.assertEqual(self.client.post(self.url + "/select", json={"teeth": [2]}).status_code, 200)
        self.assertIsNone(self.client.get(self.state).json()["run"])
        self.assertEqual(self.client.get("/api/history/" + state["run"]).json()["selection"]["teeth"], [1])
        self.assertEqual(self.client.post("/api/cases/" + state["run"] + "/select", json={"teeth": [2]}).status_code, 409)
        self.assertEqual(events(self.client.get(url)), saved)
        self.assertEqual(self.client.get(self.url + "/report.pdf").status_code, 409)

    def test_legacy(self):
        (self.d / "current.json").unlink()
        sessions.write(self.d / "result.json", {"canals": []})
        self.assertTrue(self.client.get(self.state).json()["legacy"])
        self.client.post(self.url + "/select", json={"teeth": []})
        state = self.client.get(self.state).json()
        self.assertIsNone(state["selection"])
        self.assertIsNone(state["legacy"])
        self.assertEqual(len(self.client.get("/api/history").json()), 2)

    def test_interrupted(self):
        d = sessions.snapshot(self.d)
        sessions.write(d / "run.json", {"mode": "quick", "started": 1})
        (d / "events.jsonl").write_text('{"type":"step"}\n{"type":')
        self.assertEqual([e["type"] for e in events(self.client.get("/api/replay/" + d.name))], ["step", "error"])


if __name__ == "__main__":
    unittest.main()
