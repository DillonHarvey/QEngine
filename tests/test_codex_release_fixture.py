"""Translate recorded 0.174.0 structures with synthetic replacements for omitted private values."""
import copy
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from codex_responses import translate
from codex_tool_protocol import ToolRegistry

FIXTURE = json.loads((HERE / "fixtures/codex/real-cli-0.174.0.json").read_text())


class ReleaseFixture(unittest.TestCase):
    def test_recorded_goal_and_async_replay_shapes(self):
        self.assertEqual(FIXTURE["client_version"], "0.174.0")
        for scenario, requests in FIXTURE["scenarios"].items():
            for turn, shape in enumerate(requests):
                with self.subTest(scenario=scenario, turn=turn):
                    data = copy.deepcopy(shape)
                    for item in data:
                        kind = item["type"]
                        if kind == "message":
                            item["content"] = [{"type": "input_text", "text": "fixture"}]
                        elif kind == "custom_tool_call":
                            item["input"] = "text('fixture');"
                        elif kind == "function_call":
                            item["arguments"] = '{"cell_id":"cell-fixture"}'
                        elif kind.endswith("_call_output"):
                            item["output"] = "fixture"
                    registry = ToolRegistry()
                    model, _ = translate({"model": "qwen-smoke", "tools": FIXTURE["tools"],
                                         "input": data, "stream": True}, registry=registry)
                    self.assertIsNotNone(registry.code_mode_exec)
                    self.assertIsNotNone(registry.code_mode_wait)
                    actual = [m["tool_call_id"] for m in model["messages"] if m["role"] == "tool"]
                    expected = [item["call_id"] for item in data
                                if item["type"].endswith("_call_output") and "call_id" in item]
                    self.assertEqual(actual, expected)
                    if scenario == "goal":
                        self.assertTrue(any(i.get("name") == "goal_objective" and "call_id" not in i for i in data))


if __name__ == "__main__":
    unittest.main()
