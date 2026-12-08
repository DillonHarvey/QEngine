"""Contract tests for the CPU-only Responses adapter.

Run: python -m unittest discover -s tests -p test_responses_api.py -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import responses_api as api


class ResponsesTests(unittest.TestCase):
    def test_text_input(self):
        r = api.convert_request({"model": "local", "input": "hello"})
        self.assertEqual(r["messages"], [{"role": "user", "content": "hello"}])

    def test_instructions_and_reasoning(self):
        r = api.convert_request({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "hello"}]}],
            "instructions": "Be concise", "reasoning": {"effort": "high"}})
        self.assertEqual(r["messages"][0]["role"], "system")
        self.assertEqual(r["messages"][1]["content"], [{"type": "text", "text": "hello"}])
        self.assertEqual(r["reasoning"]["effort"], "high")

    def test_tool_roundtrip(self):
        call = {"type": "function_call", "name": "shell_command",
                "call_id": "call_123", "arguments": '{"command":"dir"}'}
        result = {"type": "function_call_output", "call_id": "call_123", "output": "ok"}
        r = api.convert_request({"input": [call, result], "tools": [{
            "type": "function", "name": "shell_command", "parameters": {"type": "object"}}]})
        self.assertEqual(r["messages"][0]["tool_calls"][0]["id"], "call_123")
        self.assertEqual(r["messages"][1]["tool_call_id"], "call_123")
        self.assertEqual(r["tools"][0]["function"]["name"], "shell_command")

    def test_tool_call_id_must_be_string(self):
        for value in (None, 0, 123, {}, ""):
            with self.subTest(value=value), self.assertRaises(api.ResponseInputError):
                api.convert_request({"input": [{"type": "function_call_output",
                                                "call_id": value, "output": "ok"}]})

    def test_hosted_tools_rejected(self):
        with self.assertRaisesRegex(api.ResponseInputError, "hosted tool"):
            api.convert_request({"input": "search", "tools": [{"type": "web_search"}]})

    def test_unknown_input_not_silenced(self):
        with self.assertRaises(api.ResponseInputError):
            api.convert_request({"input": [{"type": "computer_call", "action": {}}]})

    def test_server_state_not_claimed(self):
        with self.assertRaises(api.ResponseInputError):
            api.convert_request({"input": "hello", "previous_response_id": "resp_old"})

    def test_output(self):
        response = api.new_response("qwen")
        items = api.output_items("Done", [{"name": "shell_command", "arguments": {"command": "dir"}}])
        self.assertEqual(items[0]["content"][0]["type"], "output_text")
        self.assertIsInstance(items[1]["call_id"], str)
        self.assertEqual(items[1]["arguments"], '{"command": "dir"}')
        final = api.finish(response, {"prompt_tokens": 12, "cached_tokens": 5,
                                     "completion_tokens": 7, "finish": "stop"}, items)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["usage"]["input_tokens_details"]["cached_tokens"], 5)

    def test_length(self):
        final = api.finish(api.new_response("qwen"), {"prompt_tokens": 1,
                           "completion_tokens": 2, "finish": "length"}, [])
        self.assertEqual(final["status"], "incomplete")
        self.assertEqual(final["incomplete_details"]["reason"], "max_output_tokens")

    def test_stream_format(self):
        wire = api.event("response.completed", {"response": {"status": "completed"}})
        self.assertTrue(wire.startswith("event: response.completed\\ndata: "))
        self.assertEqual(wire.count("\\n\\n"), 1)

    def test_bad_max(self):
        for value in (0, -2, "100", True):
            with self.subTest(value=value), self.assertRaises(api.ResponseInputError):
                api.convert_request({"input": "hello", "max_output_tokens": value})


if __name__ == "__main__":
    unittest.main()
