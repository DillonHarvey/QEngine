"""CPU-only Codex adapter regression tests."""
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
from codex_responses import translate
from codex_response_store import ResponseStore
from codex_token_cache import TokenCache

class FakeTokenizer:
    def __init__(self, name): self.name = name
    def to_str(self): return self.name

class CodexTests(unittest.TestCase):
    def test_token_restart_and_namespace(self):
        with tempfile.TemporaryDirectory() as d:
            c = TokenCache(d, FakeTokenizer("a"))
            c.put("file text", [1, 2, 3])
            c.close()
            c = TokenCache(d, FakeTokenizer("a"))
            self.assertEqual(c.get("file text"), [1, 2, 3])
            self.assertIsNone(c.get("file changed"))
            c.close()
            c = TokenCache(d, FakeTokenizer("b"))
            self.assertIsNone(c.get("file text"))
            c.close()

    def test_response_restart(self):
        with tempfile.TemporaryDirectory() as d:
            s = ResponseStore(d, "model")
            s.put("resp_1", [{"role": "user", "content": "hello"}], {"id": "resp_1"})
            s.close()
            s = ResponseStore(d, "model")
            self.assertEqual(s.get("resp_1")[1]["id"], "resp_1")
            s.close()
            s = ResponseStore(d, "other")
            self.assertIsNone(s.get("resp_1"))
            s.close()

    def test_response_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            s = ResponseStore(d, "model", limit=1)
            s.put("resp_1", [], {"id": "resp_1"})
            s.put("resp_2", [], {"id": "resp_2"})
            self.assertIsNone(s.get("resp_1"))
            self.assertIsNotNone(s.get("resp_2"))
            s.close()

    def test_custom_multiline(self):
        patch = "*** Begin Patch\n*** End Patch"
        b = {"input": [{"type": "custom_tool_call", "call_id": "call_1", "name": "apply_patch", "input": patch},
                       {"type": "custom_tool_call_output", "call_id": "call_1", "output": "ok"}],
             "tools": [{"type": "custom", "name": "apply_patch"}]}
        import json
        out, custom = translate(b)
        self.assertIn("apply_patch", custom)
        self.assertEqual(json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"])["input"], patch)
        self.assertEqual(out["messages"][1]["tool_call_id"], "call_1")

    def test_replay_and_instructions(self):
        history = [{"role": "user", "content": "old"}]
        out, _ = translate({"instructions": "new system", "input": "new"}, history)
        self.assertEqual([m["content"] for m in out["messages"]], ["new system", "old", "new"])
        self.assertEqual(len(history), 1)

    def test_missing_call_id(self):
        with self.assertRaises(ValueError):
            translate({"input": [{"type": "function_call_output", "output": "ok"}]})

if __name__ == "__main__":
    unittest.main()
