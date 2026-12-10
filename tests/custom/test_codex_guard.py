import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_guard import response_limit, reasoning_limit, retry_remaining, simple_greeting, prose_loop

class GuardTests(unittest.TestCase):
    def test_limits(self):
        with patch.dict(os.environ, {"QE_CODEX_DEFAULT_OUTPUT_TOKENS": "32768",
                                    "QE_CODEX_GREETING_OUTPUT_TOKENS": "1024"}):
            self.assertEqual(response_limit(None), 32768)
            self.assertEqual(response_limit(None, True), 1024)
            self.assertEqual(response_limit(65536, True), 65536)
            for bad in (True, False, 0, -1, 1.5, "512"):
                with self.assertRaises(ValueError):
                    response_limit(bad)
        with patch.dict(os.environ, {}, clear=True):
            for effort, thinking, output in (
                    ("none", 0, 131072), ("low", 4096, 131072),
                    ("medium", 8192, 131072), ("high", 16384, 131072),
                    ("xhigh", 32768, 131072), ("max", 65536, 262144)):
                with self.subTest(effort=effort):
                    self.assertEqual(reasoning_limit(effort), thinking)
                    self.assertEqual(response_limit(None, effort=effort), output)
                    self.assertEqual(reasoning_limit(effort, True), min(512, thinking))
                    self.assertEqual(response_limit(None, True, effort=effort), 1024)
                    self.assertEqual(response_limit(1234, effort=effort), 1234)
            self.assertEqual(reasoning_limit("off"), 0)
            self.assertEqual(reasoning_limit("minimal"), 4096)
            self.assertEqual(response_limit(None, effort=" MAX "), 262144)
        with patch.dict(os.environ, {"QE_CODEX_MAX_OUTPUT_TOKENS": "196608",
                                    "QE_CODEX_DEFAULT_OUTPUT_TOKENS": "65536"}, clear=True):
            self.assertEqual(response_limit(None, effort="max"), 196608)
            self.assertEqual(response_limit(None, effort="high"), 65536)

    def test_retry(self):
        self.assertEqual(retry_remaining(100, {"completion_tokens": 90}), 10)
        self.assertEqual(retry_remaining(100, {"completion_tokens": 100}), 0)
        self.assertEqual(retry_remaining(100, {}), 0)
        self.assertEqual(retry_remaining(100, {"completion_tokens": -1}), 0)

    def test_fresh_greeting(self):
        hello = {"role": "user", "content": "hey"}
        self.assertTrue(simple_greeting([{"role": "developer", "content": "Workspace"}, hello]))
        self.assertFalse(simple_greeting([{"role": "assistant", "content": "Earlier task"}, hello]))
        self.assertFalse(simple_greeting([{"role": "user", "content": "hey, fix the tests"}]))

    def test_prose_loop(self):
        text = " ".join(f"Review {i}: I should send the final answer. Up we go! "
                        "The response is simple and clear. I need to avoid adding an explanation. "
                        "Instead the response should be direct and the final answer should be visible. "
                        "Wait no this is not the final answer because I described the presentation."
                        for i in range(40))
        self.assertTrue(prose_loop(text, reasoning=True))
        self.assertFalse(prose_loop("```python\n" + text + "\n```"))
        self.assertFalse(prose_loop("A short answer."))
        self.assertFalse(prose_loop(" ".join(f"term{i}" for i in range(2000))))

if __name__ == "__main__":
    unittest.main()
