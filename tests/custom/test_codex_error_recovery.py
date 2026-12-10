"""CPU recovery fixtures for the pinned Codex client formats."""
import copy
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_error_recovery import classify_result, recovery_guidance, validation_recovery
from codex_responses import translate, model_messages
from codex_tool_protocol import ToolRegistry


def tool(content, **state):
    return {"role": "tool", "tool_call_id": "c", "content": content,
            "_qe_codex_result_state": state}


def script(status, output):
    return status + "\nWall time 0.1 seconds\nOutput:\n" + output


def shell(code, output):
    return "Chunk ID: abcd\nWall time: 0.1234 seconds\nProcess exited with code " + str(code) + "\nOutput:\n" + output


class ErrorRecoveryTests(unittest.TestCase):
    def test_categories(self):
        fixtures = [
            ("exec_command", tool("failed to parse function arguments: missing field cmd"), "invalid_arguments"),
            ("exec", tool(script("Script failed", "Script error:\nSyntaxError: Unexpected token ')'")), "invalid_javascript"),
            ("apply_patch", tool("Error: --codex-run-as-apply-patch requires a UTF-8 PATCH argument."), "patch_failure"),
            ("exec_command", tool(shell(0, "Warning: truncated output (original token count: 123)\npartial")), "output_limit"),
            ("exec", tool(script("Script running with cell ID cell-3", "")), "cell_running"),
            ("exec_command", tool("Chunk ID: abcd\nWall time: 0.1234 seconds\nProcess running with session ID 91\nOutput:\nready"), "process_running"),
            ("exec_command", tool(shell(1, "OSError: [Errno 98] Address already in use")), "port_occupied"),
            ("exec", tool(script("Script failed", "Script error:\nError: unknown tool xyz")), "tool_unavailable"),
            ("exec_command", tool(shell(1, "Permission denied")), "permission_denied"),
            ("wait_agent", tool(json.dumps({"status": {"agent": {"errored": "failed"}}, "timed_out": False})), "subagent_failed"),
            ("exec", tool(script("Script completed", json.dumps({"wall_time_seconds": 0.2, "output": "", "session_id": 4}))), "process_running"),
            ("exec", tool(script("Script completed", json.dumps({"wall_time_seconds": 0.2, "output": "EADDRINUSE", "exit_code": 1}))), "port_occupied"),
            ("some_mcp", tool(json.dumps({"isError": True, "error": {"code": -32602, "message": "invalid"}})), "invalid_arguments"),
            ("some_mcp", tool("unexpected", success=False), "unknown_failure"),
            ("some_mcp", tool("pending", status="in_progress"), "operation_running"),
        ]
        for name, message, category in fixtures:
            with self.subTest(name=name, category=category):
                self.assertEqual(classify_result(message, name), category)

    def test_success_data_does_not_trigger(self):
        for name, message in [
            ("shell", tool(shell(0, "Permission denied\nSyntaxError: example"))),
            ("exec", tool(script("Script completed", "Permission denied"))),
            ("read_file", tool("Permission denied")),
            ("apply_patch", tool("Permission denied", success=True)),
            ("mcp", tool(json.dumps({"error": {"code": "permission_denied", "message": "sample data"}}))),
            ("exec", tool(script("Script completed", json.dumps({"wall_time_seconds": 0.2, "output": "EADDRINUSE", "exit_code": 0})))),
        ]:
            with self.subTest(name=name):
                self.assertIsNone(classify_result(message, name))

    def test_replay_no_mutation_no_secret_and_latest_only(self):
        registry = ToolRegistry()
        body = {"tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
                "input": [{"type": "message", "role": "user", "content": "task"},
                          {"type": "function_call", "name": "shell", "call_id": "c", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "c", "output": "Permission denied: SECRET",
                           "success": False, "exit_code": 1}]}
        translated, _ = translate(body, registry=registry)
        messages = translated["messages"]
        before = copy.deepcopy(messages)
        note = recovery_guidance(messages, registry)
        self.assertIn("permission_denied", note)
        self.assertIn("Do not switch tools or paths", note)
        self.assertNotIn("SECRET", note)
        self.assertEqual(messages, before)
        self.assertIn("Permission denied: SECRET", model_messages(messages)[-1]["content"])
        self.assertIsNone(recovery_guidance(messages + [{"role": "user", "content": "next"}], registry))
        self.assertIsNone(recovery_guidance(messages + [tool("done", success=True)], registry))
        self.assertIsNone(recovery_guidance([tool("Permission denied", success=False)], registry))
        with patch.dict(os.environ, {"QE_CODEX_ERROR_RECOVERY": "0"}):
            self.assertIsNone(recovery_guidance(messages, registry))

    def test_parallel_results_and_media(self):
        registry = ToolRegistry()
        body = {"input": [{"type": "function_call", "name": "shell", "call_id": "a", "arguments": "{}"},
                          {"type": "function_call", "name": "shell", "call_id": "b", "arguments": "{}"},
                          {"type": "function_call_output", "call_id": "b", "output": "Permission denied", "success": False},
                          {"type": "function_call_output", "call_id": "a", "output": [
                              {"type": "input_text", "text": shell(1, "EADDRINUSE")},
                              {"type": "input_image", "image_url": "data:image/png;base64,abc"}]}]}
        translated, _ = translate(body, registry=registry)
        note = recovery_guidance(translated["messages"], registry)
        self.assertIn("Parallel result 2: permission_denied", note)
        self.assertIn("Parallel result 1: port_occupied", note)
        self.assertNotIn("base64", note)

    def test_validation_correction(self):
        self.assertIn("actual current tool schema", validation_recovery("Tool arguments violate the declared required constraint."))
        self.assertIn("no prior host edit was dispatched", validation_recovery("Invalid patch"))
        self.assertIn("catalog", validation_recovery("The generated tool is unavailable."))


if __name__ == "__main__":
    unittest.main()
