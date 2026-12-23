"""Model-output handling without a provider, GPU or patient data."""
import unittest
from types import SimpleNamespace
from langchain_core.messages import AIMessage

from team.model_output import output_problem
from team.agent_tools import retry_loops
from team.llm import fix_todo_args


class ModelOutputTests(unittest.TestCase):
    def test_incomplete_and_blocked_responses(self):
        for message in (None, AIMessage(""), AIMessage("partial", response_metadata={"finish_reason": "length"}),
                        AIMessage("partial", response_metadata={"stop_reason": "max_tokens"}),
                        AIMessage("", additional_kwargs={"refusal": "Cannot answer"}),
                        SimpleNamespace(text="usable", invalid_tool_calls=[{"name": "bad"}])):
            self.assertIsNotNone(output_problem(message))

    def test_tool_and_multimodal_text(self):
        message = AIMessage("", tool_calls=[{"name": "look", "args": {}, "id": "1"}])
        self.assertIsNone(output_problem(message, allow_tools=True))
        self.assertIsNotNone(output_problem(message))
        self.assertIsNone(output_problem(AIMessage(content=[{"type": "text", "text": "Result"}])))

    def test_truncated_tool_call_is_not_executed(self):
        request = SimpleNamespace(messages=[], override=lambda **kw: SimpleNamespace(**kw))
        truncated = AIMessage("", tool_calls=[{"name": "look", "args": {}, "id": "1"}],
                              response_metadata={"finish_reason": "length"})
        responses = [SimpleNamespace(result=[truncated]), SimpleNamespace(result=[AIMessage("Done")])]
        response = retry_loops.wrap_model_call(request, lambda _: responses.pop(0))
        self.assertEqual(response.result[-1].text, "Done")
        self.assertFalse(responses)

    def test_malformed_provider_tool_payload_does_not_crash_normalization(self):
        response = {"choices": [{"message": {"tool_calls": [{"function": {"name": "write_todos", "arguments": "[bad"}},
                                                               {"function": {"name": "write_todos", "arguments": None}}]}}]}
        self.assertIs(fix_todo_args(response), response)


if __name__ == "__main__":
    unittest.main()
