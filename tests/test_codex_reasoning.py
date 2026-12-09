"""CPU reasoning-policy and retry-accounting regression."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from codex_reasoning import (TARGETS, POLICY, enabled, policy_messages,
                             standalone_action, selected_budget, first_attempt_budget)
from codex_budget import BudgetLedger, remaining_thinking, safe_native_details


def user(text):
    return [{"role": "user", "content": text}]


def alloc(action="list_files", budget=32768, source="codex_default", **options):
    opts = dict(attempt=0, tools=[{"type": "function"}], choice="auto",
                guarded=False, can_force=True)
    opts.update(options)
    return first_attempt_budget(action, budget, source, **opts)


class AdaptiveTests(unittest.TestCase):
    def test_ranges_and_switch(self):
        self.assertEqual(tuple(TARGETS.values()), (
            (0,128), (0,256), (0,256), (256,1024), (512,2048),
            (2048,8192), (4096,16384), (16384,65536)))
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(enabled())
        with patch.dict(os.environ, QE_CODEX_ADAPTIVE_REASONING="0"):
            self.assertFalse(enabled())

    def test_stable_prefix(self):
        history = [{"role": "system", "content": "Original instructions"},
                   {"role": "developer", "content": "Workspace"},
                   *user("read server/app.py")]
        rendered = policy_messages(history)
        self.assertEqual(rendered[0]["content"], "Original instructions\n\n" + POLICY)
        self.assertEqual(history[0]["content"], "Original instructions")
        self.assertEqual(rendered[1:], history[1:])
        self.assertEqual(policy_messages(rendered), rendered)
        new = {"role": "tool", "content": "exact bytes\\n", "tool_call_id": "c"}
        self.assertEqual(policy_messages(history + [new]), rendered + [new])
        self.assertEqual(policy_messages(user("hello"))[1:], user("hello"))
        multi = [{"role": "system", "content": [{"type": "text", "text": "original"}]}]
        self.assertEqual(policy_messages(policy_messages(multi)), policy_messages(multi))

    def test_classifier(self):
        for text, action in (
                ("list files", "list_files"),
                ("Please show the directory contents in server", "list_files"),
                ("read server/app.py", "read_file"),
                (r"read C:\src\app.py", "read_file"),
                ("check whether python.exe is running", "process_status"),
                ("is the process qengine running?", "process_status")):
            self.assertEqual(standalone_action(user(text)), action, text)
        for text in ("read README.md and fix the code", "list files then delete them",
                     "list files\nalso edit app.py", "diagnose why python is running slowly",
                     "implement a module", "debug failed tests", "hello"):
            self.assertIsNone(standalone_action(user(text)), text)
        self.assertIsNone(standalone_action(user("list files") + [{"role": "tool", "content": "error"}]))
        self.assertIsNone(standalone_action(user("previous task") + user("list files")))
        self.assertIsNone(standalone_action(user("list files") + [{"role": "assistant", "content": "ok"}]))
        self.assertIsNone(standalone_action(user([{"type": "image"}])))

    def test_ceiling(self):
        for effort, ceiling in (("low",4096), ("medium",8192), ("high",16384),
                                ("xhigh",32768), ("max",65536)):
            self.assertEqual(selected_budget(effort, False, None, "none", True),
                             (ceiling, "codex_default"))
            self.assertEqual(selected_budget(effort, False, ceiling*2, "request", True),
                             (ceiling, "codex_ceiling"))
            self.assertEqual(selected_budget(effort, False, 32, "request", True),
                             (32, "request"))
        self.assertEqual(selected_budget("none", False, 4096, "request", True), (None, "disabled"))
        self.assertEqual(selected_budget("xhigh", False, 4096, "request", False), (None, "disabled"))
        self.assertEqual(selected_budget("xhigh", True, None, "none", True), (512, "codex_default"))

    def test_fast_path(self):
        self.assertEqual(alloc(), (128, "adaptive", 32768))
        for action in ("read_file", "process_status"):
            self.assertEqual(alloc(action), (256, "adaptive", 32768))
        for action in (None, "architecture", "debugging", "simple_edit", "test_results", "module"):
            self.assertEqual(alloc(action), (32768, "codex_default", None))
        for opts in (dict(attempt=1), dict(attempt=None), dict(guarded=True),
                     dict(can_force=False), dict(tools=[]), dict(choice="required"),
                     dict(choice={"type": "function"}), dict(explicit=True)):
            self.assertEqual(alloc(**opts), (32768, "codex_default", None))
        self.assertEqual(alloc(source="request"), (32768, "request", None))
        self.assertEqual(alloc(budget=64), (64, "codex_default", None))
        self.assertEqual(alloc(budget=None), (None, "codex_default", None))

    def test_retry_ceiling_and_telemetry(self):
        usage = {"completion_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 150},
                 "qe_generation": {"output_limit": 131072, "context_room": 131072,
                                   "thinking_budget": 128, "thinking_ceiling": 32768,
                                   "adaptive_action": "list_files", "thinking_budget_source": "adaptive"}}
        details = safe_native_details(usage)
        self.assertEqual(details["thinking_ceiling"], 32768)
        self.assertEqual(details["adaptive_action"], "list_files")
        self.assertEqual(remaining_thinking(None, usage), 32618)
        self.assertEqual(remaining_thinking(200, usage), 50)
        self.assertEqual(remaining_thinking(32618, {
            "qe_generation": {"thinking_budget": 32618},
            "completion_tokens_details": {"reasoning_tokens": 1000}}), 31618)
        self.assertEqual(remaining_thinking(None, {"qe_generation": usage["qe_generation"]}), 0)
        for bogus in ({"thinking_ceiling": 65537}, {"thinking_ceiling": 64},
                      {"adaptive_action": "private path"}, {"thinking_budget_source": "request"}):
            invalid = dict(usage, qe_generation=dict(usage["qe_generation"], **bogus))
            self.assertNotIn("thinking_ceiling", safe_native_details(invalid))
            self.assertEqual(remaining_thinking(None, invalid), 0)
        ledger = BudgetLedger()
        with patch.dict(os.environ, QE_CODEX_BUDGET_TRACE="0"):
            ledger.begin("r", {}, {}, None, "xhigh", 131072, False)
            i = ledger.start_attempt("r", 131072, None)
            ledger.native_progress("r", i, 200, usage["qe_generation"], 150)
            row = ledger.snapshot()["active_budget_requests"][0]
            self.assertEqual(row["remaining_thinking_tokens"], 32618)
            self.assertEqual(row["attempts"][0]["thinking_budget"], 128)
            ledger.observe("r", i, usage, "stop", 130872, 32618)
            ledger.end("r", True)
        self.assertEqual(ledger.snapshot()["recent_budget_requests"][0]["remaining_thinking_tokens"], 32618)


if __name__ == "__main__":
    unittest.main()
