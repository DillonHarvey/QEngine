"""CPU reasoning-policy and retry-accounting regression."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_reasoning import (TARGETS, POLICY, EFFORT_PROFILES, enabled,
                             effort_profiles_enabled, policy_text, policy_messages,
                             standalone_action, selected_budget, first_attempt_budget)
from codex_budget import BudgetLedger, remaining_thinking, safe_native_details


def user(text):
    return [{"role": "user", "content": text}]


def alloc(action="list_files", budget=None, source="adaptive", **options):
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

    @patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="1")
    def test_stable_prefix(self):
        history = [{"role": "system", "content": "Original instructions"},
                   {"role": "developer", "content": "Workspace"},
                   *user("read server/app.py")]
        rendered = policy_messages(history)
        self.assertEqual(rendered[0]["content"], "Original instructions\n\n" + policy_text("medium"))
        self.assertEqual(history[0]["content"], "Original instructions")
        self.assertEqual(rendered[1:], history[1:])
        self.assertEqual(policy_messages(rendered), rendered)
        new = {"role": "tool", "content": "exact bytes\\n", "tool_call_id": "c"}
        self.assertEqual(policy_messages(history + [new]), rendered + [new])
        self.assertEqual(policy_messages(user("hello"))[1:], user("hello"))
        multi = [{"role": "system", "content": [{"type": "text", "text": "original"}]}]
        self.assertEqual(policy_messages(policy_messages(multi)), policy_messages(multi))

    @patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="1")
    def test_all_effort_profiles_are_distinct_and_request_local(self):
        history = [{"role": "system", "content": "Shared instructions"},
                   *user("Implement the fix"),
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "c"}]},
                   {"role": "tool", "content": "literal tool output", "tool_call_id": "c"}]
        outputs = {}
        for effort, profile in EFFORT_PROFILES.items():
            rendered = policy_messages(history, effort)
            outputs[effort] = rendered
            self.assertEqual(rendered[0]["content"], "Shared instructions\n\n" + POLICY + "\n\n" + profile)
            self.assertEqual(rendered[1:], history[1:])
            self.assertEqual(policy_messages(rendered, effort), rendered)
            self.assertEqual(policy_messages(outputs["none"], effort), rendered)
            self.assertEqual(policy_messages(history, effort), rendered)
        self.assertEqual(len({v[0]["content"] for v in outputs.values()}), 6)
        self.assertEqual(history[0]["content"], "Shared instructions")
        self.assertEqual(policy_messages(history, "off"), outputs["none"])
        self.assertEqual(policy_messages(history, "max", thinking=False), outputs["none"])
        self.assertEqual(policy_messages(history, "minimal"), outputs["low"])
        self.assertEqual(policy_messages(history, " HIGH "), outputs["high"])
        self.assertEqual(policy_messages(history, "unrecognized"), outputs["medium"])
        # No previous system message: insert only a render-local system prefix.
        self.assertEqual(policy_messages(user("hello"), "low"),
                         [{"role": "system", "content": policy_text("low")}, *user("hello")])
        # Preserve typed content and metadata; replace only the exact policy block.
        multi = [{"role": "system", "content": [{"type": "text", "text": "original"},
                                                {"type": "text", "text": POLICY}]}]
        high = policy_messages(multi, "high")
        self.assertEqual(high[0]["content"][0], multi[0]["content"][0])
        self.assertEqual(high[0]["content"][1]["text"], policy_text("high"))
        self.assertEqual(policy_messages(high, "low"), policy_messages(multi, "low"))
        self.assertEqual(multi[0]["content"][1]["text"], POLICY)
        # Independent opt-out restores the original prompt without restoring caps.
        with patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="0"):
            self.assertFalse(effort_profiles_enabled())
            self.assertEqual(policy_messages(outputs["max"], "low")[0]["content"],
                             "Shared instructions\n\n" + POLICY)
            self.assertEqual(selected_budget("high", False, None, "none", True, adaptive=True),
                             (None, "adaptive"))

    @patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="1")
    def test_profiles_preserve_wire_effort_before_native_aliases_and_off(self):
        from app import template_kwargs
        from codex_models import model_catalog, route_model
        from think_budget import QWEN4_RULES, QWEN_RULES, budget_source
        for rules in (QWEN4_RULES, QWEN_RULES):
            _, aliases = model_catalog("qwen", rules, 1048576)
            for effort in EFFORT_PROFILES:
                with self.subTest(model=rules.name, effort=effort):
                    slug = "qwen-" + ("off" if effort == "none" else effort)
                    body = route_model({"model": slug, "reasoning": {"effort": "low"}}, aliases)
                    kw = template_kwargs(body, True, "xhigh", off=rules.off)
                    original = kw.get("reasoning_effort") or rules.unset
                    kw = rules.client_effort(kw)
                    budget, source = budget_source(body, kw, 0, rules)
                    _, resolved = selected_budget(original, False, budget, source,
                                                  kw.get("enable_thinking") is not False, adaptive=True)
                    if resolved == "disabled":
                        kw["enable_thinking"] = False
                    self.assertEqual(policy_text(original, thinking=kw.get("enable_thinking") is not False),
                                     policy_text(effort))
            body = {"reasoning_effort": "max", "thinking_budget": 0}
            kw = template_kwargs(body, True, "xhigh", off=rules.off)
            original = kw.get("reasoning_effort") or rules.unset
            kw = rules.client_effort(kw)
            budget_source(body, kw, 0, rules)
            self.assertEqual(policy_text(original, thinking=kw.get("enable_thinking") is not False),
                             policy_text("none"))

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

    def test_adaptive_removes_all_effort_and_server_default_caps(self):
        for effort in ("low", "medium", "high", "xhigh", "max"):
            for budget, source in ((None, "none"), (4096, "default"),
                                   (32768, "effort:xhigh"), (65536, "codex_default")):
                with self.subTest(effort=effort, budget=budget, source=source):
                    self.assertEqual(selected_budget(effort, False, budget, source, True, adaptive=True),
                                     (None, "adaptive"))
            # Explicit request limits above former ceilings are not clamped.
            self.assertEqual(selected_budget(effort, False, 100000, "request", True, adaptive=True),
                             (100000, "request"))
            self.assertEqual(selected_budget(effort, True, None, "none", True, adaptive=True),
                             (None, "adaptive"))
            self.assertEqual(selected_budget(effort, False, None, "off", True, adaptive=True),
                             (None, "adaptive"))
        self.assertEqual(selected_budget("none", False, None, "none", True, adaptive=True),
                         (None, "disabled"))
        self.assertEqual(selected_budget("xhigh", False, None, "request", False, adaptive=True),
                         (None, "disabled"))

    def test_fast_path(self):
        self.assertEqual(alloc(), (128, "adaptive_fast", "list_files"))
        for action in ("read_file", "process_status"):
            self.assertEqual(alloc(action), (256, "adaptive_fast", action))
        for action in (None, "architecture", "debugging", "simple_edit", "test_results", "module"):
            self.assertEqual(alloc(action), (None, "adaptive", None))
        for opts in (dict(attempt=1), dict(attempt=None), dict(guarded=True),
                     dict(can_force=False), dict(tools=[]), dict(choice="required"),
                     dict(choice={"type": "function"}), dict(explicit=True)):
            self.assertEqual(alloc(**opts), (None, "adaptive", None))
        self.assertEqual(alloc(budget=32768, source="request"), (32768, "request", None))
        self.assertEqual(alloc(budget=64, source="loop_guard"), (64, "loop_guard", None))
        self.assertEqual(alloc(budget=None, source="disabled"), (None, "disabled", None))

    def test_adaptive_retry_has_no_separate_ceiling(self):
        usage = {"completion_tokens": 200, "completion_tokens_details": {"reasoning_tokens": 150},
                 "qe_generation": {"output_limit": 131072, "context_room": 131072,
                                   "thinking_budget": 128, "adaptive_action": "list_files",
                                   "thinking_budget_source": "adaptive_fast"}}
        native = safe_native_details(usage)
        self.assertEqual(native["adaptive_action"], "list_files")
        self.assertNotIn("thinking_ceiling", native)
        self.assertIsNone(remaining_thinking(None, usage))
        # A pre-existing explicit retry cap can never be relaxed.
        self.assertEqual(remaining_thinking(200, usage), 50)
        invalid = dict(usage, qe_generation=dict(usage["qe_generation"], adaptive_action="unknown"))
        self.assertEqual(remaining_thinking(None, invalid), 0)
        long = {"completion_tokens": 80001, "completion_tokens_details": {"reasoning_tokens": 80000},
                "qe_generation": {"thinking_budget": None, "thinking_budget_source": "adaptive"}}
        self.assertIsNone(remaining_thinking(None, long))
        from codex_guard import retry_remaining
        self.assertEqual(retry_remaining(131072 - 200, long), 50871)
        self.assertEqual(retry_remaining(131072, {}), 0)
        ledger = BudgetLedger()
        with patch.dict(os.environ, QE_CODEX_BUDGET_TRACE="0"):
            ledger.begin("r", {}, {}, None, "xhigh", 131072, False, adaptive=True)
            i = ledger.start_attempt("r", 131072, None)
            ledger.native_progress("r", i, 200, usage["qe_generation"], 150)
            row = ledger.snapshot()["active_budget_requests"][0]
            self.assertIsNone(row["preset_thinking_budget"])
            self.assertIsNone(row["remaining_thinking_tokens"])
            self.assertEqual(row["remaining_output_tokens"], 130872)
            self.assertEqual(row["attempts"][0]["thinking_budget"], 128)
            self.assertEqual(row["thinking_policy"], "adaptive")
            ledger.observe("r", i, usage, "stop", 130872, None)
            ledger.end("r", True)
        self.assertIsNone(ledger.snapshot()["recent_budget_requests"][0]["remaining_thinking_tokens"])

    def test_adaptive_catalog_keeps_supported_wire_values(self):
        from codex_models import model_catalog
        from think_budget import QWEN4_RULES, QWEN_RULES
        with patch.dict(os.environ, QE_CODEX_ADAPTIVE_REASONING="1", QE_CODEX_EFFORT_PROFILES="1"):
            for rules in (QWEN4_RULES, QWEN_RULES):
                catalog, _ = model_catalog("qwen", rules, 1048576)
                primary = catalog["models"][0]
                self.assertNotIn("ceiling, not", primary["base_instructions"])
                descriptions = {r["effort"]: r["description"] for r in primary["supported_reasoning_levels"]}
                self.assertIn("disabled", descriptions["none"])
                self.assertEqual(len(set(descriptions.values())), 6)
                self.assertTrue(all(m["base_instructions"] == primary["base_instructions"]
                                    for m in catalog["models"]))
                self.assertIn("no fixed thinking cap", descriptions["xhigh"])
                self.assertIn("262,144", descriptions["max"])
                with patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="0"):
                    old, _ = model_catalog("qwen", rules, 1048576)
                    old_desc = {r["effort"]: r["description"] for r in old["models"][0]["supported_reasoning_levels"]}
                    self.assertEqual(len({old_desc[e] for e in ("low", "medium", "high", "xhigh")}), 1)
        with patch.dict(os.environ, QE_CODEX_ADAPTIVE_REASONING="0", QE_CODEX_EFFORT_PROFILES="1"):
            legacy, _ = model_catalog("qwen", QWEN4_RULES, 1048576)
            self.assertIn("Up to 4,096 thinking tokens", legacy["models"][0]["supported_reasoning_levels"][1]["description"])

    def test_task_profile_diagnostics_are_bounded(self):
        from codex_task_reasoning import TASK_PROFILES
        for label in ("general", *TASK_PROFILES):
            details = safe_native_details({"qe_generation": {"task_reasoning_profile": label}})
            self.assertEqual(details["task_reasoning_profile"], label)
        for label in ("private path", {"read_file": "secret"}, ["read_file"], None):
            details = safe_native_details({"qe_generation": {"task_reasoning_profile": label}})
            self.assertNotIn("task_reasoning_profile", details)

    def test_legacy_worker_retry_ceiling_and_telemetry(self):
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


    @patch.dict(os.environ, QE_CODEX_TASK_PROFILES="1")
    def test_responses_retry_does_not_reintroduce_fixed_thinking_budget(self):
        from codex_task_reasoning import TaskFocus, apply_task_guidance
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from codex_responses import install_responses
        seen = []
        async def chat(req):
            payload = await req.json()
            seen.append(payload)
            self.assertEqual(req.qe_codex_task_focus, TaskFocus(0, "list_files"))
            rendered, label = apply_task_guidance(payload["messages"], req.qe_codex_task_focus)
            self.assertEqual(label, "list_files")
            self.assertEqual(rendered[2]["role"], "developer")
            first = len(seen) == 1
            usage = {"prompt_tokens": 100, "completion_tokens": 150 if first else 80001,
                     "completion_tokens_details": {"reasoning_tokens": 128 if first else 80000},
                     "qe_generation": {"output_limit": payload["max_tokens"],
                                       "context_room": 200000,
                                       "thinking_budget": 128 if first else None,
                                       "thinking_budget_source": "adaptive_fast" if first else "adaptive",
                                       "stop_reason": "stop"}}
            if first:
                usage["qe_generation"]["adaptive_action"] = "list_files"
            return {"choices": [{"message": {"content": "" if first else "Files listed."},
                                  "finish_reason": "stop"}], "usage": usage}

        app = FastAPI()
        install_responses(app, chat, "test", default_effort="xhigh", adaptive_reasoning=True)
        with patch.dict(os.environ, QE_CODEX_EMPTY_RETRIES="1", QE_CODEX_BUDGET_TRACE="0"), TestClient(app) as client:
            response = client.post("/v1/responses", json={
                "input": "list files", "reasoning": {"effort": "xhigh", "summary": "none"}})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "completed")
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[1]["max_tokens"], 131072 - 150)
            self.assertEqual([p["reasoning_effort"] for p in seen], ["xhigh", "xhigh"])
            self.assertEqual(policy_text(seen[0]["reasoning_effort"]), policy_text(seen[1]["reasoning_effort"]))
            self.assertNotIn("thinking_budget", seen[1])
            stats = client.get("/v1/codex/diagnostics").json()["recent_budget_requests"][-1]
            self.assertIsNone(stats["preset_thinking_budget"])
            self.assertIsNone(stats["remaining_thinking_tokens"])


if __name__ == "__main__":
    unittest.main()
