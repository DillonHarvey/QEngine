"""Exercise the generation-only gate without a GPU or real host."""
import unittest
from codex_p0_model_probe import TOOLS, challenge, assess
from codex_responses import translate
from codex_tool_protocol import ToolRegistry
from codex_code_mode import patch_source


class P0ProbeTests(unittest.TestCase):
    def test_catalog_and_canonical_cases(self):
        registry = ToolRegistry()
        body, _ = translate({"tools": TOOLS, "tool_choice": "auto"}, registry=registry)
        self.assertEqual(registry.code_mode_patch_alias, "apply_patch")
        self.assertIn("apply_patch", [t["function"]["name"] for t in body["tools"]])
        for case in ("simple", "stress"):
            prompt, expected = challenge(case)
            self.assertIn("FILE_START\n", prompt)
            item = {"type": "custom_tool_call", "name": "exec", "namespace": "functions",
                    "input": patch_source(expected)}
            response = {"status": "completed", "output": [item]}
            self.assertEqual(assess(response, expected), (True, None))
            self.assertEqual(assess(dict(response, output=[dict(item, input="text(1)")]), expected),
                             (False, "native_patch_not_selected"))
            self.assertEqual(assess(dict(response, output=[item, item]), expected),
                             (False, "expected_one_tool_call"))
            self.assertEqual(assess(dict(response, status="incomplete"), expected),
                             (False, "response_not_completed"))
            wrong = dict(item, input=patch_source(expected.replace("+max_concurrent_threads_per_session = 15", "+wrong")))
            self.assertEqual(assess(dict(response, output=[wrong]), expected),
                             (False, "patch_differs_from_canonical_fixture"))


if __name__ == "__main__":
    unittest.main()
