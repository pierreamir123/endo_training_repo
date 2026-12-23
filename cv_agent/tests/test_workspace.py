"""The agents' case folder: notes and images kept across runs, history read only and blind to the dentist."""
import base64
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from team import workspace  # noqa: E402


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.case = self.enterContext(tempfile.TemporaryDirectory())
        self.run = self.new_run("r1", 0)
        with open(os.path.join(self.case, "doctor.json"), "w") as f:
            f.write('{"diagnosis": "secret-finding"}')

    def new_run(self, name, value):
        d = os.path.join(self.case, "runs", name)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "mask.npy"), np.full((4, 4), value, np.uint8))
        return d

    def test_write_stays_inside(self):
        notes = workspace.routes(self.run)["/notes/"]
        self.assertIsNone(notes.write("/notes/root-1.md", "x").error)
        for bad in ("/../escape.md", "/x.py", "/Bad Name.md", "/big.md"):
            body = "x" * (2 * 1024 * 1024 + 1) if "big" in bad else "x"
            self.assertIsNotNone(notes.write(bad, body).error, bad)
        self.assertEqual(sorted(os.listdir(os.path.join(self.case, "agent"))), ["notes"])
        self.assertFalse(os.path.exists(os.path.join(self.case, "escape.md")))

    def test_doctor_files_hidden(self):
        history = workspace.routes(self.run)["/history/"]
        self.assertNotIn("doctor", str(history.ls("/").entries).lower())
        self.assertNotIn("doctor", str(history.glob("**/*.json").matches).lower())
        self.assertNotIn("doctor", str(history.grep("secret-finding").matches or []).lower())
        self.assertNotIn("secret-finding", str(history.read("/doctor.json")))
        self.assertIsNone(history.download_files(["/doctor.json"])[0].content)
        self.assertIsNotNone(history.write("/a.md", "x").error)

    def test_note_survives_new_run(self):
        workspace.note(self.run, 1, "canal fades at 200,300")
        self.assertIn("canal fades", workspace.index(self.new_run("r2", 0)))

    def test_stale_note_labelled(self):
        workspace.note(self.run, 1, "tip short")
        self.assertNotIn("older outline", workspace.index(self.run))
        self.assertIn("older outline", workspace.index(self.new_run("r2", 1)))

    def test_save_image(self):
        jpg = base64.b64encode(b"\xff\xd8fake").decode()
        tool = workspace.save_image_tool(self.run, lambda box: jpg)
        self.assertIn("/notes/images/", tool.invoke({"name": "apex-1"}))
        self.assertIn("Rejected", tool.invoke({"name": "../x"}))
        self.assertIn("apex-1", workspace.index(self.run))


if __name__ == "__main__":
    unittest.main()
