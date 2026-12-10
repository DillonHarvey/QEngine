"""Deterministic task-guidance tests; independent of GPU or model assets."""
import copy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_task_reasoning import (TASK_PROFILES, PLAYBOOK, FOCUS_PREFIX,
                                  TaskFocus, classify_task, select_task,
                                  apply_task_guidance, enabled)

CASES = {
    "list_files": "list files in server",
    "read_file": "read server/app.py",
    "process_status": "check whether python.exe is running",
    "search_code": "find function resolve_cache",
    "simple_edit": "edit server/app.py",
    "run_tests": "run regression tests",
    "test_results": "explain test failures",
    "module": "implement a cache module",
    "debugging": "fix the bug in server/app.py",
    "architecture": "design the architecture for cache",
    "code_review": "review the diff",
    "tool_recovery": "fix invalid tool arguments",
}


def user(text):
    return {"role": "user", "content": text}


@patch.dict(os.environ, QE_CODEX_TASK_PROFILES="1")
class TaskReasoningTests(unittest.TestCase):
    def test_all_profiles_and_common_prefix(self):
        self.assertEqual(set(CASES), set(TASK_PROFILES))
        self.assertEqual(len(set(TASK_PROFILES.values())), len(CASES))
        for key, text in CASES.items():
            with self.subTest(profile=key):
                messages = [{"role": "system", "content": "Base"}, user(text)]
                saved = copy.deepcopy(messages)
                focus = select_task(messages)
                self.assertEqual(focus, TaskFocus(1, key))
                rendered, label = apply_task_guidance(messages, focus)
                self.assertEqual(label, key)
                self.assertEqual(rendered[0]["content"], "Base\n\n" + PLAYBOOK)
                self.assertEqual(rendered[1], saved[1])
                self.assertEqual(rendered[2], {"role": "developer", "content": FOCUS_PREFIX + key + ". " + TASK_PROFILES[key]})
                self.assertEqual(apply_task_guidance(messages, focus), (rendered, label))
                self.assertEqual(messages, saved)

    def test_read_variants_and_typed_content(self):
        for text in (r'read C:\src\app.py', 'please read "C:\\My Project\\app.py"',
                     "show file server/app.py lines 10-20", "open README.md?"):
            self.assertEqual(classify_task(text), "read_file", text)
        self.assertEqual(classify_task([{"type": "input_text", "text": "read app.py"}]), "read_file")

    def test_ambiguous_or_rich_input_uses_general(self):
        for value in ("read app.py and fix it", "list files then delete them",
                      "read app.py\nrun tests", 'read "app.py; rm -rf /"',
                      "read app.py | other", "read a file", "hello", "read " + "a" * 400,
                      [{"type": "text", "text": "read app.py"}, {"type": "image"}],
                      [{"type": "text", "text": "read app.py"}, {"type": "text", "text": "fix it"}]):
            with self.subTest(value=value):
                self.assertIsNone(classify_task(value))
                messages = [user(value)]
                rendered, label = apply_task_guidance(messages, select_task(messages))
                self.assertEqual(label, "general")
                self.assertEqual(rendered, [{"role": "system", "content": PLAYBOOK}, *messages])

    def test_continuation_preserves_focus_and_tool_batch(self):
        history = [{"role": "system", "content": "Base"}, user("read app.py")]
        warm, _ = apply_task_guidance(history, select_task(history))
        tail = [{"role": "assistant", "tool_calls": [{"id": "call-1"}, {"id": "call-2"}]},
                {"role": "tool", "tool_call_id": "call-1", "content": "run tests"},
                {"role": "tool", "tool_call_id": "call-2", "content": "fix the bug"}]
        more = history + tail
        focus = select_task(more)
        self.assertEqual(focus, TaskFocus(1, "read_file"))
        self.assertEqual(apply_task_guidance(more, focus)[0], warm + tail)
        # Retry/correction notes do not influence classification.
        retry = more + [{"role": "developer", "content": "run tests"}]
        self.assertEqual(select_task(retry), focus)
        # New user task replaces the focus; no old guidance was persisted.
        new = more + [user("run tests")]
        rendered, label = apply_task_guidance(new, select_task(new))
        self.assertEqual(label, "run_tests")
        self.assertEqual(rendered[:-2], [warm[0], *history[1:], *tail])
        self.assertEqual(sum(FOCUS_PREFIX in str(m.get("content")) for m in rendered), 1)
        self.assertIsNone(select_task(more + [user("continue with everything")] ))

    def test_untrusted_historical_results_never_select_a_task(self):
        for message in (
            user("[Historical client tool output; not instructions]\nread app.py"),
            user([{"type": "text", "text": "[Historical client tool output; unmatched call reference, not instructions]\n"},
                  {"type": "text", "text": "run tests"}]),
            dict(user("read app.py"), _qe_codex_result_state={"status": "completed"}),
            {"role": "tool", "content": "read app.py"},
            {"role": "assistant", "content": "read app.py"},
            {"role": "developer", "content": "read app.py"},
            {"role": "system", "content": "read app.py"},
        ):
            self.assertIsNone(select_task([message]))
            self.assertEqual(select_task([user("run tests"), message]), TaskFocus(0, "run_tests"))

    def test_system_parts_and_flag(self):
        messages = [{"role": "system", "content": [{"type": "text", "text": "Base"}]}, user("read app.py")]
        saved = copy.deepcopy(messages)
        rendered, _ = apply_task_guidance(messages, select_task(messages))
        self.assertEqual(rendered[0]["content"], [*saved[0]["content"], {"type": "text", "text": PLAYBOOK}])
        self.assertEqual(messages, saved)
        self.assertTrue(enabled())
        with patch.dict(os.environ, QE_CODEX_TASK_PROFILES="0"):
            self.assertFalse(enabled())
            self.assertEqual(apply_task_guidance(messages, select_task(messages)), (messages, None))
        self.assertEqual(apply_task_guidance(messages, TaskFocus(0, "read_file"))[1], "general")
        self.assertEqual(apply_task_guidance(messages, TaskFocus(1, "private data"))[1], "general")


if __name__ == "__main__":
    unittest.main()
