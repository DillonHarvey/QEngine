"""CPU tests for aggregate transport measurements and durable KV compatibility."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_live_acceptance import restore_probe
from codex_cache_identity import prompt_cache_signature
from codex_diagnostics import CodexDiagnostics, ResponseLifetime, merge_snapshots, tool_token_count
from codex_budget import BudgetLedger, native_stop_reason
from codex_responses import install_responses


EXEC = {"type": "custom", "name": "exec", "description": """Run JavaScript with ALL_TOOLS.
### `exec_command`
exec tool declaration:
```ts
declare const tools: { exec_command(args: {cmd: string;}): Promise<string>; };
```
"""}


class DiagnosticTests(unittest.TestCase):
    def test_original_usage_and_physical_retry_work(self):
        app = FastAPI()
        responses = iter([("missing", {}), ("exec", {"input": "text('private-value')"}),
                          ("exec_command", {"cmd": "echo private-value"})])

        async def chat(req):
            name, args = next(responses)
            return {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "", "tool_calls": [{"id": "call", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}]}}],
                "usage": {"prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 7},
                          "completion_tokens": 10, "qe_tool_tokens": 8}}

        install_responses(app, chat, "test")
        with patch.dict("os.environ", QE_CODEX_EMPTY_RETRIES="1"), TestClient(app) as client:
            body = {"model": "test", "input": "private-prompt", "tools": [EXEC]}
            for _ in range(2):
                response = client.post("/v1/responses", json=body)
                self.assertEqual(response.json()["status"], "completed")
            stats = client.get("/v1/codex/diagnostics").json()
        for key, value in dict(native_js_calls=1, first_attempt_native_calls=0, bridge_calls=1,
                               requests=2, direct_mode_requests=0, first_attempt_tool_call_slots=2,
                               first_attempt_valid_native_tool_calls=0, invalid_tool_attempts=1, unknown_tool_attempts=1,
                               tool_retries=1, retried_tool_turns=1, recovered_tool_turns=1,
                               tool_recovery_rate=1, validated_calls=2, active_requests=0,
                               logical_input_tokens=40, cached_input_tokens=14, computed_prefill_tokens=39,
                               retry_prefill_tokens=13, generated_tokens=30, retry_generated_tokens=10,
                               tool_generation_tokens=24, stream_failures=0, top_level_tool_entries=1).items():
            self.assertEqual(stats[key], value, key)
        self.assertNotIn("private", json.dumps(stats))
        self.assertEqual(stats["tool_definition_bytes"], len(json.dumps([EXEC], separators=(",", ":")).encode()))

    def test_validity_denominator_includes_undelivered_and_atomic_batches(self):
        def call(name, index):
            return {"type": "function", "id": str(index), "function": {"name": name,
                    "arguments": '{"input":"text(3)"}' if name == "exec" else "{}"}}
        async def chat(req):
            first, second = call("exec", 1), call("wait", 2)
            kind = (await req.json())["messages"][-1]["content"]
            calls = {"native": [first, second], "invalid": [first, call("unknown", 2)]}.get(kind, [])
            return {"choices": [{"message": {"content": "done" if kind == "text" else "", "tool_calls": calls},
                                 "finish_reason": "tool_calls" if calls else "stop"}],
                    "qe_tool_parse_error": kind == "malformed"}

        app = FastAPI()
        install_responses(app, chat, "test")
        offered = [EXEC, {"type": "function", "name": "wait", "parameters": {"type": "object"}}]
        with patch.dict("os.environ", QE_CODEX_EMPTY_RETRIES="0"), TestClient(app) as client:
            for kind, ok in [("native", True), ("invalid", False), ("malformed", False), ("text", True)]:
                response = client.post("/v1/responses", json={"input": kind, "tools": offered})
                self.assertEqual(response.is_success, ok)
            client.post("/v1/responses", json={"input": "text"})
            stats = client.get("/v1/codex/diagnostics").json()
        self.assertEqual(stats["first_attempt_valid_native_tool_calls"], 2)
        self.assertEqual(stats["first_attempt_tool_call_slots"], 5)
        self.assertEqual(stats["direct_mode_requests"], 1)
        self.assertEqual(stats["invalid_tool_attempts"], 2)

    def test_advertised_host_stays_code_mode_when_tool_choice_suppresses_exec(self):
        async def chat(req):
            self.assertIsNone(req.qe_code_mode_exec)
            self.assertIsNone(req.qe_code_mode_shell)
            text = (await req.json())["messages"][-1]["content"]
            calls = ([{"id": "c", "type": "function", "function": {"name": "exec",
                      "arguments": '{"input":"text(3)"}'}}] if text == "invoke" else [])
            return {"choices": [{"message": {"content": "" if calls else "done", "tool_calls": calls},
                                 "finish_reason": "tool_calls" if calls else "stop"}]}

        app = FastAPI()
        install_responses(app, chat, "test")
        offered = [EXEC, {"type": "function", "name": "wait", "parameters": {"type": "object"}}]
        with patch.dict("os.environ", QE_CODEX_EMPTY_RETRIES="0"), TestClient(app) as client:
            for choice in ("none", {"type": "allowed_tools", "mode": "auto",
                                    "tools": [{"type": "function", "name": "wait"}]}):
                for action, ok in [("reply", True), ("invoke", False)]:
                    response = client.post("/v1/responses", json={"input": action, "tool_choice": choice, "tools": offered})
                    self.assertEqual(response.is_success, ok)
            stats = client.get("/v1/codex/diagnostics").json()
        self.assertEqual(stats["delivery_mode"], "code_mode")
        self.assertEqual(stats["direct_mode_requests"], 0)
        self.assertEqual(stats["validated_calls"], 0)
        self.assertEqual(stats["invalid_tool_attempts"], 2)
        self.assertEqual(stats["first_attempt_tool_call_slots"], 2)

    def test_restore_requires_unique_prefix_and_only_first_request(self):
        report = {"probe_id": "unique-seed", "replicas": 1, "warm_probe": {"input": 100}}
        empty = {"requests": 0, "active_requests": 0, "instance_id": "new"}
        with patch("codex_live_acceptance.fetch") as fetch:
            with self.assertRaisesRegex(ValueError, "before sending"):
                restore_probe("local", "model", dict(empty, requests=1), report)
            fetch.assert_not_called()
            for cached, requests, passed in [(99, 1, True), (98, 1, False), (99, 2, False)]:
                fetch.side_effect = [{"status": "completed", "usage": {"input_tokens": 100,
                                       "input_tokens_details": {"cached_tokens": cached}}},
                                     dict(empty, requests=requests)]
                result, ok = restore_probe("local", "model", empty, report)
                self.assertEqual(ok, passed)
                self.assertEqual(result["cached"], cached)
                instructions = fetch.call_args_list[-2].args[1]["instructions"]
                self.assertTrue(instructions.startswith("Acceptance run unique-seed."))

    def test_cancel_releases_session_and_request(self):
        stats = CodexDiagnostics()
        reg = SimpleNamespace(code_mode_delivery=False)

        async def client_disconnected(scope, receive, send):
            self.assertEqual(stats.snapshot()["active_identified_sessions"], 1)
            await send({"type": "http.response.start", "headers": [(b"content-type", b"text/event-stream")]})
            raise asyncio.CancelledError()

        async def send(message):
            pass

        stats.begin("hashed-session", {}, {}, reg, 2)
        scope = {"qe_codex_metrics_scope": "hashed-session", "method": "POST", "path": "/v1/responses"}
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(ResponseLifetime(client_disconnected, stats)(scope, None, send))
        self.assertEqual(stats.snapshot()["active_requests"], 0)
        self.assertEqual(stats.snapshot()["active_identified_sessions"], 0)
        self.assertEqual(stats.snapshot()["stream_disconnects"], 1)

    def test_stream_setup_fault_has_one_terminal_and_no_private_data(self):
        async def chat(req):
            raise RuntimeError("private failure data")
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            reply = client.post("/v1/responses", json={"input": "hi", "stream": True})
            self.assertEqual([line for line in reply.text.splitlines() if line.startswith("event: ")],
                             ["event: response.created", "event: response.in_progress", "event: response.failed"])
            self.assertNotIn("private failure data", reply.text)
            stats = client.get("/v1/codex/diagnostics").json()
            self.assertEqual(stats["stream_failures"], 1)
            self.assertEqual(stats["stream_disconnects"], 0)
            self.assertEqual(stats["active_requests"], 0)

    def test_replica_aggregate_reports_only_observable_totals(self):
        left = CodexDiagnostics(dflash_loaded=True)
        right = CodexDiagnostics(dflash_loaded=False)
        right.add(retried_tool_turns=2, recovered_tool_turns=1)
        for n, stats in enumerate((left, right)):
            stats.begin("shared", {"tools": []}, {}, SimpleNamespace(code_mode_delivery=bool(n)), n + 1)
        rows = [left.snapshot(), right.snapshot()]
        rows[1]["last_request_ns"] = rows[0]["last_request_ns"] + 1
        combined = merge_snapshots(rows, 2)
        self.assertEqual(combined["delivery_mode"], "code_mode")
        self.assertEqual(combined["active_requests"], 2)
        self.assertIsNone(combined["active_identified_sessions"])
        self.assertIsNone(combined["peak_active_requests"])
        self.assertEqual(combined["tool_recovery_rate"], 0.5)
        self.assertIsNone(combined["dflash_loaded"])
        self.assertEqual(combined["wire_bytes"], 3)
        self.assertNotEqual(combined["instance_id"], merge_snapshots(rows[:1], 2)["instance_id"])

    def test_independent_request_budget_records_and_native_limits(self):
        async def chat(req):
            body = await req.json()
            limit = body["max_tokens"]
            return {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": ""}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": limit,
                              "completion_tokens_details": {"reasoning_tokens": 2},
                              "qe_generation": {"output_limit": limit, "context_room": 100,
                                                "thinking_budget": 4, "stop_reason": "max_output_tokens"}}}
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            ids = []
            for limit, thread in ((5, "private-worker-a"), (9, "private-worker-b")):
                r = client.post("/v1/responses", headers={"thread-id": thread, "x-openai-subagent": "collab_spawn",
                    "x-codex-parent-thread-id": "private-parent"}, json={"input": "private", "max_output_tokens": limit})
                self.assertEqual(r.json()["status"], "incomplete")
                ids.append(r.json()["id"])
            stats = client.get("/v1/codex/diagnostics").json()
        self.assertEqual(stats["active_budget_requests"], [])
        rows = {r["response_id"]: r for r in stats["recent_budget_requests"]}
        a, b = (rows[i] for i in ids)
        self.assertNotEqual(a["thread_hash"], b["thread_hash"])
        self.assertEqual(a["parent_thread_hash"], b["parent_thread_hash"])
        self.assertEqual(a["agent_role"], "subagent")
        for row, limit in ((a, 5), (b, 9)):
            self.assertEqual(row["requested_output_tokens"], limit)
            self.assertEqual(row["remaining_output_tokens"], 0)
            self.assertEqual(row["remaining_thinking_tokens"], 2)
            self.assertEqual(row["attempts"][0]["native_stop_reason"], "max_output_tokens")
            self.assertEqual(row["complete_tool_calls"], 0)
            self.assertTrue(row["transport_delivered"])
        self.assertNotIn("private", json.dumps(stats))

    def test_cumulative_turn_usage_from_real_request_ledger(self):
        ledger = BudgetLedger()
        metadata = {"client_metadata": {"x-codex-turn-metadata": json.dumps(
            {"thread_id": "private-thread", "turn_id": "private-turn"})}}
        with patch.dict("os.environ", QE_CODEX_BUDGET_TRACE="0"):
            for rid, tokens in (("first", [11, 3]), ("second", [7])):
                ledger.begin(rid, metadata, {}, None, "none", 100, False)
                for count in tokens:
                    index = ledger.start_attempt(rid, 100, None)
                    ledger.observe(rid, index, {"completion_tokens": count}, "stop", 100-count, None)
                ledger.terminal(rid, "completed", "stop", 0)
                ledger.end(rid, True)
            ledger.begin("third", metadata, {}, None, "none", 100, False)
            index = ledger.start_attempt("third", 100, None)
            ledger.native_progress("third", index, 5, {"output_limit": 100}, 0)
            active = ledger.snapshot()["recent_turn_budgets"][0]
            self.assertEqual((active["generated_tokens"], active["retry_generated_tokens"],
                              active["active_requests"]), (26, 3, 1))
            self.assertFalse(active["usage_complete"])
            ledger.end("third", False)
        stats = ledger.snapshot()
        row = stats["recent_turn_budgets"][0]
        self.assertEqual((row["generated_tokens"], row["responses_finished"],
                          row["cancelled_responses"], row["unknown_usage_attempts"]), (26, 3, 1, 1))
        self.assertNotIn("private-thread", json.dumps(stats))
        self.assertNotIn("private-turn", json.dumps(stats))

    def test_live_budget_capacity_and_dashboard_snapshot(self):
        metrics = CodexDiagnostics()
        ledger = metrics.budget
        with patch.dict("os.environ", QE_CODEX_BUDGET_TRACE="0"):
            ledger.begin("r", {"max_output_tokens": 20}, {}, None, "xhigh", 20, False)
            index = ledger.start_attempt("r", 20, None)
            ledger.native_progress("r", index, 7, {"output_limit": 12, "context_room": 12,
                                                   "thinking_budget": 8}, 5)
            active = metrics.snapshot()["active_budget_requests"][0]
            self.assertEqual(active["remaining_output_tokens"], 13)
            self.assertEqual(active["remaining_generation_capacity"], 5)
            self.assertEqual(active["remaining_thinking_tokens"], 3)
            self.assertNotIn("active_budget_requests", metrics.snapshot(include_budget=False))
            ledger.end("r", False)
            row = ledger.snapshot()["recent_budget_requests"][0]
            self.assertIsNone(row["remaining_generation_capacity"])
            self.assertEqual(row["attempts"][0]["native_generated_so_far"], 7)

    def test_budget_ledger_disconnect_and_bounded_history(self):
        ledger = BudgetLedger()
        with patch.dict("os.environ", QE_CODEX_BUDGET_TRACE="0"):
            for i in range(130):
                rid = str(i)
                ledger.begin(rid, {}, {}, None, "xhigh", 131072, False)
                ledger.start_attempt(rid, 131072, None)
                ledger.end(rid, False)
        rows = ledger.snapshot()["recent_budget_requests"]
        self.assertEqual(len(rows), 128)
        self.assertEqual(rows[0]["response_id"], "2")
        self.assertIsNone(rows[-1]["remaining_output_tokens"])
        self.assertEqual(rows[-1]["termination_reason"], "transport_interrupted")
        self.assertEqual(native_stop_reason("length", 10, 20, 10), "context_limit")
        self.assertEqual(native_stop_reason("length", 20, 20, 100), "max_output_tokens")
        self.assertEqual(native_stop_reason("length", 10, 20, 100, "prose_repetition"), "prose_repetition")

    def test_real_marker_ids_and_partial_calls(self):
        # First 11 is quoted inside reasoning. Second and third start real calls.
        self.assertEqual(tool_token_count([11, 2, 12, 14, 6, 11, 7, 8, 12, 2, 11, 9],
                                          11, 12, 13, 14, True), 6)

    def test_signature_restart_and_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            template = model / "render.jinja"
            template.write_text("A")
            def signature():
                return prompt_cache_signature(model, "tokenizer 1", template)
            original = signature()
            self.assertEqual(original, signature())
            self.assertNotEqual(original, prompt_cache_signature(model, "tokenizer 2", template))
            template.write_text("B")
            self.assertNotEqual(original, signature())
            current = signature()
            (model / "config.json").write_text('{"rope_theta": 10000}')
            self.assertNotEqual(current, signature())
            current = signature()
            (model / "model.safetensors").write_bytes(b"shard")
            self.assertNotEqual(current, signature())


if __name__ == "__main__":
    unittest.main()
