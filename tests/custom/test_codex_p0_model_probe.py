"""Exercise the generation-only gate without a GPU or real host."""
import unittest
from codex_p0_model_probe import TOOLS, challenge, assess, patch_description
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
            # The fixture contents do not contain their filename. Require it
            # in the task, not just in the expected output.
            self.assertIn("Update the exact relative path qwen.config.toml.", prompt.split("FILE_START\n", 1)[0])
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

    def test_patch_comparison_remains_strict_and_text_opt_in(self):
        _, expected = challenge("simple")
        item = {"type": "custom_tool_call", "name": "exec", "namespace": "functions"}
        def response(raw):
            return {"status": "completed", "output": [dict(item, input=patch_source(raw))]}

        details = {}
        self.assertEqual(assess(response(expected), expected, details), (True, None))
        self.assertTrue(details["canonical_match"])
        self.assertNotIn("text", details["actual_patch"])
        self.assertNotIn("text", details["canonical_patch"])
        self.assertEqual(assess(response(expected.removesuffix("\n")), expected), (True, None))

        wrong = expected.replace("+max_concurrent_threads_per_session = 15",
                                 "+max_concurrent_threads_per_session = 50")
        details = {}
        self.assertEqual(assess(response(wrong), expected, details, show_patch=True),
                         (False, "patch_differs_from_canonical_fixture"))
        self.assertFalse(details["canonical_match"])
        self.assertEqual(details["actual_patch"]["text"], wrong)
        self.assertEqual(details["canonical_patch"]["text"], expected)
        self.assertNotEqual(details["actual_patch"]["sha256"], details["canonical_patch"]["sha256"])
        self.assertEqual(details["first_difference"]["expected_line"], 5)
        self.assertEqual(details["first_difference"]["actual_line"], 5)

        # Reproduce both reported live failures: the requested change is
        # correct, but the generated patch addresses a different filename.
        wrong_path = expected.replace("Update File: qwen.config.toml", "Update File: config.toml").removesuffix("\n")
        details = {}
        self.assertEqual(assess(response(wrong_path), expected, details),
                         (False, "patch_differs_from_canonical_fixture"))
        self.assertEqual(details["actual_patch"]["utf8_bytes"], 142)
        self.assertEqual(details["actual_patch"]["sha256"],
                         "85f5170dd85c5ea744d5854fb13e0c77a2109188838af90583d30f09c6d39e83")
        self.assertEqual(details["first_difference"]["character_index"], 33)
        self.assertEqual(details["first_difference"]["expected_line"], 2)

        context = expected.replace("@@\n", "@@\n existing_context\n")
        self.assertEqual(assess(response(context), expected, {}),
                         (False, "patch_differs_from_canonical_fixture"))
        long = patch_description("x" * 70000, True)
        self.assertTrue(long["truncated"])
        self.assertEqual(len(long["text"]), 65536)
        self.assertEqual(long["utf8_bytes"], 70000)


if __name__ == "__main__":
    unittest.main()
