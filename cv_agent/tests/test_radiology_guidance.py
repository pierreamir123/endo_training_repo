"""Check that an automatic finding is described as a finding for clinical review."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from metrics import plan


class RadiologyGuidanceTests(unittest.TestCase):
    def test_apical_segmentation_is_not_a_treatment_decision(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "result.json").write_text(json.dumps({"canals": [], "roots": [], "mm_per_px": None}))
            with patch.object(plan, "seen", return_value={"periapical radiolucency": 100}):
                facts = plan.facts(root)
        self.assertIn("possible periapical radiolucency", facts)
        self.assertIn("does not establish a diagnosis or treatment", facts)
        self.assertNotIn("plan an interappointment dressing", facts)


if __name__ == "__main__":
    unittest.main()
