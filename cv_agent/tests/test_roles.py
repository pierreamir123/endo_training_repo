"""Skills per role and the curvature words."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import plan  # noqa: E402
from team import roles  # noqa: E402


class RolesTest(unittest.TestCase):
    def test_skill_text_is_in_the_prompt(self):
        block = roles.skill_block("endodontist")
        self.assertIn("Line stops, fades or changes density", block)
        self.assertNotIn("description:", block)

    def test_every_listed_skill_exists(self):
        for role in roles.ROLE_SKILLS:
            for name in roles.ROLE_SKILLS[role]:
                self.assertTrue(os.path.isfile(os.path.join(roles.SKILLS, name, "SKILL.md")), name)
                self.assertIn(f"/skills/{name}/SKILL.md", roles.skill_block(role))

    def test_only_engineers_get_trace_edit(self):
        self.assertEqual([r for r, names in roles.ROLE_SKILLS.items() if "trace-edit" in names], ["engineer"])

    def test_curve_word(self):
        self.assertEqual([plan.curve_word(a) for a in (9, 25, 31)], ["slight", "moderate", "high"])


if __name__ == "__main__":
    unittest.main()
