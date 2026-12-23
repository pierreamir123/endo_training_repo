"""The agent team: who exists, what each may call, and what code refuses. No model."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from team import team  # noqa: E402
from tracing.states import Board  # noqa: E402
from test_states import PATH, reviewer, to_trace  # noqa: E402

EDITS = {"set_trace", "move_point", "extend_trace", "trim_trace", "accept_candidate", "delete_trace", "edit_mask",
         "extend_root", "retrace", "record_mask", "record_report"}


def call(name, kind):
    return SimpleNamespace(tool_call={"name": "task", "id": "t", "args": {"subagent_type": name, "description": kind}})


class TeamTest(unittest.TestCase):
    def setUp(self):
        self.r = reviewer((1, 2))
        self.r.board = Board([1, 2])
        self.specs = {s["name"]: s for s in team.specs(self.r)}

    def names(self, agent):
        return {t.name for t in self.specs[agent]["tools"]}

    def tool(self, agent, name):
        return next(t for t in self.specs[agent]["tools"] if t.name == name)

    def test_three_agents_per_root(self):
        self.assertEqual(sorted(self.specs), sorted(f"{role}-root-{n}" for n in (1, 2)
                                                    for role in ("engineer", "endodontist", "anatomy")))

    def test_only_engineers_edit(self):
        self.assertTrue(EDITS <= self.names("engineer-root-1"))
        for agent in ("endodontist-root-1", "anatomy-root-1"):
            self.assertFalse(EDITS & self.names(agent), agent)
        self.assertNotIn("submit_decision", self.names("engineer-root-1"))

    def test_engineer_cannot_touch_the_other_root(self):
        to_trace(self.r.board)
        self.tool("engineer-root-1", "set_trace").invoke({"canal_id": "C1", "root": 1, "points": PATH, "reason": "x"})
        self.assertEqual([c["id"] for c in self.r.result["canals"]], ["C1"])
        out = self.tool("engineer-root-2", "delete_trace").invoke({"canal_id": "C1", "reason": "x"})
        self.assertIn("root 1", str(out))

    def test_two_agents_see_the_same_box(self):
        for agent in ("engineer-root-1", "anatomy-root-1"):
            out = self.tool(agent, "look").invoke({"box": [50, 30, 250, 370]})
            self.assertTrue(any(x.get("type") == "image" for x in out), agent)

    def test_hand_ins_move_the_root_and_leave_a_note(self):
        self.tool("engineer-root-1", "record_mask").invoke({"note": "outline reaches the tip"})
        self.assertEqual(self.r.board.state, {1: "mask_check", 2: "mask"})
        self.tool("anatomy-root-1", "record_mask_review").invoke({"action": "accept"})
        self.assertEqual(self.r.board.state[1], "engineer")
        self.assertIn("reaches the tip", team.workspace.index(self.r.d))

    def test_lessons_reach_every_agent(self):
        with patch.object(team, "lessons", return_value="LESSON-XYZ"):
            for spec in team.specs(self.r):
                self.assertIn("LESSON-XYZ", spec["system_prompt"])

    def test_unknown_subagent_refused(self):
        guard = team.Delegation(self.r)
        out = guard.wrap_tool_call(call("general-purpose", "x"), lambda _: self.fail("ran"))
        self.assertIn("engineer-root-1", out.content)

    def test_fifth_call_refused(self):
        guard = team.Delegation(self.r)
        for _ in range(4):
            self.assertEqual(guard.wrap_tool_call(call("engineer-root-1", "x"), lambda _: "ran"), "ran")
        self.assertIn("4", guard.wrap_tool_call(call("engineer-root-1", "x"), lambda _: "ran").content)
        to_trace(self.r.board)  # a new phase counts again
        self.assertEqual(guard.wrap_tool_call(call("engineer-root-1", "x"), lambda _: "ran"), "ran")

    def test_last_turns_are_for_handing_in(self):
        guard = team.HandIn(10)
        names = ["look", "execute", "read_file", "record_mask", "record_report"]
        def request(turns):
            return SimpleNamespace(messages=[AIMessage("")] * turns, tools=[SimpleNamespace(name=n) for n in names],
                                   override=lambda **k: SimpleNamespace(**k))
        early = request(3)
        self.assertIs(guard.wrap_model_call(early, lambda r: r), early)
        late = guard.wrap_model_call(request(8), lambda r: r)
        self.assertEqual([t.name for t in late.tools], ["record_mask", "record_report"])
        self.assertIn("Hand in now", late.messages[-1].content)

    def test_every_agent_has_the_hand_in_rule(self):
        for name, spec in self.specs.items():
            self.assertTrue(any(isinstance(m, team.HandIn) for m in spec["middleware"]), name)

    def test_no_outline_tools_when_the_stage_is_off(self):
        self.r.board = Board([1, 2], outline=False)
        for spec in team.specs(self.r):
            names = {t.name for t in spec["tools"]}
            self.assertFalse(names & {"edit_mask", "extend_root", "retrace", "record_mask", "record_mask_review"}, spec["name"])
            self.assertNotIn("Outline phase", spec["system_prompt"])

    def test_filters_and_negative_view_reach_the_tracers(self):
        for agent in ("engineer-root-1", "endodontist-root-1"):
            self.assertIn("filter_stack", self.names(agent))
        look = self.tool("engineer-root-1", "look")
        plain, negative = look.invoke({}), look.invoke({"negative": True})
        self.assertEqual(negative[1]["type"], "image")
        self.assertNotEqual(plain[1]["base64"], negative[1]["base64"])
        self.assertIn("write your own filter", self.specs["engineer-root-1"]["system_prompt"])

    def test_silent_subagent_leaves_root_open(self):
        team.Delegation(self.r).wrap_tool_call(call("engineer-root-1", "x"), lambda _: "I will begin")
        self.assertIn("root 1", self.r.board.done_blocker())


if __name__ == "__main__":
    unittest.main()
