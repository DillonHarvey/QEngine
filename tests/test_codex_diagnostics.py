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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from codex_cache_identity import prompt_cache_signature
from codex_diagnostics import CodexDiagnostics, ResponseLifetime, merge_snapshots, tool_token_count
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
                               requests=2, invalid_tool_attempts=1, unknown_tool_attempts=1,
                               tool_retries=1, retried_tool_turns=1, recovered_tool_turns=1,
                               tool_recovery_rate=1, validated_calls=2, active_requests=0,
                               logical_input_tokens=40, cached_input_tokens=14, computed_prefill_tokens=39,
                               retry_prefill_tokens=13, generated_tokens=30, retry_generated_tokens=10,
                               tool_generation_tokens=24, stream_failures=0, top_level_tool_entries=1).items():
            self.assertEqual(stats[key], value, key)
        self.assertNotIn("private", json.dumps(stats))
        self.assertEqual(stats["tool_definition_bytes"], len(json.dumps([EXEC], separators=(",", ":")).encode()))

    def test_cancel_releases_session_and_request(self):
        stats = CodexDiagnostics()
        reg = SimpleNamespace(code_mode_exec=None)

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
            stats.begin("shared", {"tools": []}, {}, SimpleNamespace(code_mode_exec="exec" if n else None), n + 1)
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
