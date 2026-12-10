"""CPU-only Codex adapter regression tests."""
from contextlib import closing
import json
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_responses import translate, merge_call_delta, install_responses
from codex_content_store import ContentStore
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

    def test_protected_token_restart_and_namespace(self):
        with tempfile.TemporaryDirectory() as d:
            c = TokenCache(d, FakeTokenizer("a"), marker_namespace="map-a")
            c.put("same", [1, 2, 3])
            c.put("same", [4, 5], protected=True)
            c.close()
            c = TokenCache(d, FakeTokenizer("a"), marker_namespace="map-a")
            self.assertEqual(c.get("same"), [1, 2, 3])
            self.assertEqual(c.get("same", protected=True), [4, 5])
            c.close()
            c = TokenCache(d, FakeTokenizer("a"), marker_namespace="map-b")
            self.assertEqual(c.get("same"), [1, 2, 3])
            self.assertIsNone(c.get("same", protected=True))
            c.close()

    def test_response_restart(self):
        with tempfile.TemporaryDirectory() as d:
            s = ResponseStore(d, "model")
            s.put("resp_1", [{"role": "user", "content": "hello"}], {"id": "resp_1"}, {"session_scope": "scope"})
            s.close()
            s = ResponseStore(d, "model")
            self.assertEqual(s.get("resp_1")[1]["id"], "resp_1")
            self.assertEqual(s.get("resp_1")[3], {"session_scope": "scope"})
            s.close()
            s = ResponseStore(d, "other")
            self.assertIsNone(s.get("resp_1"))
            s.close()

    def test_response_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            with closing(ResponseStore(d, "model", limit=1)) as s:
                s.put("resp_1", [], {"id": "resp_1"})
                s.put("resp_2", [], {"id": "resp_2"})
                self.assertIsNone(s.get("resp_1"))
                self.assertIsNotNone(s.get("resp_2"))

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
        out, _ = translate({"input": [{"type": "function_call_output", "output": "ok"}]})
        self.assertEqual(out["messages"][0]["role"], "user")
        self.assertIn("ok", out["messages"][0]["content"])

    def test_recover_single_pending_call(self):
        out, _ = translate({"input": [
            {"type": "function_call", "name": "shell", "call_id": "call_a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": None, "output": "ok"}]})
        self.assertEqual(out["messages"][-1]["tool_call_id"], "call_a")

    def test_parallel_missing_id_is_ambiguous(self):
        calls = [{"type": "function_call", "name": "shell", "call_id": cid, "arguments": "{}"}
                 for cid in ("call_a", "call_b")]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            translate({"input": calls + [{"type": "function_call_output", "output": "ok"}]})

    def test_parallel_item_alias(self):
        out, _ = translate({"input": [
            {"type": "function_call", "name": "shell", "id": "fc_a", "call_id": "call_a", "arguments": "{}"},
            {"type": "function_call", "name": "shell", "id": "fc_b", "call_id": "call_b", "arguments": "{}"},
            {"type": "function_call_output", "tool_call_id": "fc_b", "output": "ok"}]})
        self.assertEqual(out["messages"][-1]["tool_call_id"], "call_b")

    def test_explicit_unknown_result_reference_not_assigned_to_pending_call(self):
        calls = [{"type": "function_call", "name": "shell", "call_id": "call_a", "arguments": "{}"}]
        with self.assertRaisesRegex(ValueError, "unknown tool output call reference"):
            translate({"input": calls + [{"type": "function_call_output",
                                          "tool_call_id": "unknown", "output": "local"}]})
        out, _ = translate({"input": calls + [
            {"type": "function_call_output", "call_id": "local_command", "output": "local result"},
            {"type": "function_call_output", "output": "actual result"}]})
        self.assertEqual(out["messages"][-2]["role"], "user")
        self.assertIn("unmatched call reference", out["messages"][-2]["content"])
        self.assertEqual(out["messages"][-1]["tool_call_id"], "call_a")

    def test_async_tool_status_and_exit_code_are_preserved(self):
        from codex_responses import model_messages
        call = {"type": "function_call", "name": "shell", "id": "fc_a", "call_id": "call_a", "arguments": "{}"}
        out, _ = translate({"input": [call, {"type": "function_call_output", "call_id": "call_a",
                                             "status": "in_progress", "output": "working"}]})
        # Continue the same stored call without losing its pending state.
        next_out, _ = translate({"input": [{"type": "function_call_output", "output": "failed",
                                             "status": "failed", "success": False, "exit_code": 7}]},
                               history=out["messages"])
        self.assertEqual(next_out["messages"][-1]["tool_call_id"], "call_a")
        rendered = model_messages(next_out["messages"])
        self.assertIn('"exit_code": 7', rendered[-1]["content"])
        self.assertIn('"success": false', rendered[-1]["content"])
        self.assertIn("failed", rendered[-1]["content"])
        self.assertEqual(next_out["messages"][-1]["content"], "failed")
        # A second explicit notification retains the same identity.
        final, _ = translate({"input": [{"type": "function_call_output", "tool_call_id": "fc_a",
                                         "output": "notification"}]}, history=next_out["messages"])
        self.assertEqual(final["messages"][-1]["tool_call_id"], "call_a")

    def test_tool_result_status_is_part_of_replay_identity(self):
        from codex_history import fingerprint, prepare_history, HistoryError
        pending = {"type": "function_call_output", "call_id": "call_a", "output": "same", "status": "in_progress"}
        finished = dict(pending, status="completed")
        self.assertNotEqual(fingerprint([pending]), fingerprint([finished]))
        self.assertNotEqual(fingerprint([pending]), fingerprint([dict(pending, status="failed")]))
        self.assertEqual(fingerprint([finished]), fingerprint([{k: v for k, v in finished.items() if k != "status"}]))
        message = {"type": "message", "id": "msg_final", "role": "assistant", "content": "answer"}
        initial = prepare_history({"input": [pending]}, None, {})
        record = ([], {"output": [message]}, 0, initial.record_metadata([message]))
        self.assertEqual(prepare_history({"input": [pending, message]}, record, {}).mode, "full_replay")
        with self.assertRaises(HistoryError):
            prepare_history({"input": [finished, message]}, record, {})

    def test_partial_answer_replay_keeps_same_assistant_tool_message(self):
        out, _ = translate({"input": [
            {"role": "assistant", "phase": "partial_answer", "content": "Verified one part."},
            {"type": "function_call", "name": "shell", "call_id": "call_next", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_next", "output": "result"}]})
        self.assertEqual(len(out["messages"]), 2)
        self.assertEqual(out["messages"][0]["phase"], "partial_answer")
        self.assertEqual(out["messages"][0]["tool_calls"][0]["id"], "call_next")

    def test_historical_output_retains_structured_media_and_status(self):
        from codex_responses import model_messages
        result = {"type": "function_call_output", "name": "local_command",
                  "status": "failed", "success": False, "exit_code": 7,
                  "output": [{"type": "input_text", "text": "failed"},
                             {"type": "input_image", "image_url": "data:image/png;base64,abc"},
                             {"type": "input_audio", "data": "opaque_audio"}]}
        out, _ = translate({"input": [result]})
        message = out["messages"][-1]
        self.assertEqual(message["role"], "user")
        self.assertEqual(message["_qe_codex_result_state"],
                         {"status": "failed", "success": False, "exit_code": 7})
        rendered = model_messages(out["messages"])[-1]["content"]
        self.assertIn('"exit_code": 7', rendered[0]["text"])
        self.assertTrue(any(p["type"] == "image_url" for p in rendered))
        self.assertNotIn("opaque_audio", json.dumps(rendered))

    def test_conflicting_call_references_are_rejected(self):
        calls = [
            {"type": "function_call", "name": "shell", "id": "fc_a", "call_id": "call_a", "arguments": "{}"},
            {"type": "function_call", "name": "shell", "id": "fc_b", "call_id": "call_b", "arguments": "{}"},
        ]
        with self.assertRaisesRegex(ValueError, "conflicting tool output"):
            translate({"input": calls + [{"type": "function_call_output",
                                          "call_id": "call_a", "tool_call_id": "fc_b", "output": "bad"}]})
        out, _ = translate({"input": calls + [{"type": "function_call_output",
                                               "call_id": "call_a", "tool_call_id": "fc_a", "output": "ok"}]})
        self.assertEqual(out["messages"][-1]["tool_call_id"], "call_a")
        with self.assertRaisesRegex(ValueError, "ambiguous tool call"):
            translate({"input": calls + [{"type": "function_call", "name": "shell",
                                          "call_id": "fc_a", "arguments": "{}"}]})

    def test_fragmented_parallel_calls(self):
        calls = {}
        merge_call_delta(calls, {"index": 0, "id": "call_a", "function": {"name": "shell", "arguments": "{\"cmd\":"}})
        merge_call_delta(calls, {"index": 1, "id": "call_b", "function": {"name": "read", "arguments": "{}"}})
        merge_call_delta(calls, {"index": 0, "function": {"arguments": "\"echo hello\"}"}})
        import json
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"cmd": "echo hello"})
        self.assertEqual(calls[1]["id"], "call_b")
        with self.assertRaises(ValueError):
            merge_call_delta(calls, {"index": 0, "id": "different"})

    def test_content_reference_restart(self):
        with tempfile.TemporaryDirectory() as d:
            c = ContentStore(d)
            original = "file line\n" * 800
            key = c.put(original)
            self.assertEqual(key, c.put(original))
            c.close()
            c = ContentStore(d)
            out, _ = translate({"input": [{"type": "function_call_output", "call_id": "call_1", "content_id": key}]}, content_store=c)
            self.assertEqual(out["messages"][0]["content"], original)
            with self.assertRaises(ValueError):
                c.get("missing")
            c.close()

    def test_optional_tools(self):
        b = {"input": "hello", "tools": [{"type": "web_search"}, {"type": "function", "name": "shell"}]}
        out, _ = translate(b)
        self.assertEqual(len(out["tools"]), 1)
        with self.assertRaises(ValueError):
            translate(dict(b, tool_choice="required"))
        with self.assertRaises(ValueError):
            translate(dict(b, tool_choice={"type": "function", "name": "missing"}))

    def test_automatic_content_cache(self):
        c = ContentStore()
        text = "x" * 4096
        import hashlib
        key = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
        translate({"input": text, "store": False}, content_store=c)
        with self.assertRaises(ValueError):
            c.get(key)
        translate({"input": text}, content_store=c)
        self.assertEqual(c.get(key), text)
        c.close()

    def test_independent_context_and_explicit_replay(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        observed = []
        async def chat(req):
            body = await req.json()
            observed.append(body["messages"])
            return {"choices": [{"message": {"role": "assistant", "content": "answer"},
                                 "finish_reason": "stop"}], "usage": {"prompt_tokens": 12}}
        with tempfile.TemporaryDirectory() as d:
            app = FastAPI()
            install_responses(app, chat, "test", cache_dir=d)
            setup = {"role": "user", "content": "AGENTS.md shared rules\n" * 1000}
            old = [setup, {"role": "user", "content": "old private history " * 20000}]
            a, b = {"session_id": "a"}, {"session_id": "b"}
            with TestClient(app) as client:
                first = client.post("/v1/responses", headers=a, json={"input": old})
                self.assertEqual(first.status_code, 200)
                record = first.json()
                fresh = client.post("/v1/responses", headers=b, json={
                    "input": [setup, {"role": "user", "content": "new task"}], "store": False})
                self.assertEqual(fresh.status_code, 200)
                self.assertEqual(observed[-1], [setup, {"role": "user", "content": "new task"}])
                blocked = client.post("/v1/responses", headers=b, json={
                    "previous_response_id": record["id"], "input": "new task"})
                self.assertEqual(blocked.status_code, 400)
                self.assertEqual(blocked.json()["error"]["param"], "previous_response_id")
                # A genuine delta may repeat user text.
                delta = client.post("/v1/responses", headers=a, json={
                    "previous_response_id": record["id"], "input": old[-1]["content"]})
                self.assertEqual(delta.status_code, 200)
                self.assertEqual(len(observed[-1]), 4)
                self.assertEqual(observed[-1][-1]["content"], old[-1]["content"])
                # Full replay plus previous_response_id must not double the history.
                replay = old + record["output"] + [{"role": "user", "content": "next"}]
                again = client.post("/v1/responses", headers=a, json={
                    "previous_response_id": record["id"], "input": replay})
                self.assertEqual(again.status_code, 200)
                self.assertEqual(len(observed[-1]), 4)
                self.assertEqual(observed[-1][-1]["content"], "next")
                output_replay = client.post("/v1/responses", headers=a, json={
                    "previous_response_id": record["id"], "input": record["output"] + [
                        {"role": "user", "content": "after output"}]})
                self.assertEqual(output_replay.status_code, 200)
                self.assertEqual(len(observed[-1]), 4)
                changed = dict(record["output"][0], content="changed")
                self.assertEqual(client.post("/v1/responses", headers=a, json={
                    "previous_response_id": record["id"], "input": [changed]}).status_code, 400)
            restored = FastAPI()
            install_responses(restored, chat, "test", cache_dir=d)
            with TestClient(restored) as client:
                self.assertEqual(client.post("/v1/responses", headers=b, json={
                    "previous_response_id": record["id"], "input": "new"}).status_code, 400)
                self.assertEqual(client.post("/v1/responses", headers=a, json={
                    "previous_response_id": record["id"], "input": replay}).status_code, 200)
                self.assertEqual(len(observed[-1]), 4)

    def test_shared_initial_user_prefix_hint(self):
        from codex_history import shared_prefix_hint
        self.assertEqual(shared_prefix_hint(4000, [4000, 12000]), 12000)
        self.assertEqual(shared_prefix_hint(4000, [4000, 4100]), 4000)
        self.assertEqual(shared_prefix_hint(0, [0, 12000]), 12000)
        self.assertEqual(shared_prefix_hint(4000, [4000]), 4000)

    def test_streaming_response(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from fastapi.responses import StreamingResponse
        import json
        async def chat(req):
            body = await req.json()
            self.assertTrue(body["stream"])
            async def chunks():
                for delta, finish in [({"content": "hello"}, None), ({"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "shell", "arguments": "{}"}}]}, None), ({}, "tool_calls")]:
                    yield "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks(), media_type="text/event-stream")
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"input": "hello", "stream": True, "tools": [{"type": "function", "name": "shell"}]})
            self.assertEqual(response.status_code, 200)
            events = [json.loads(l[6:]) for l in response.text.splitlines() if l.startswith("data: ")]
            self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
            self.assertEqual(events[-1]["type"], "response.completed")
            self.assertEqual(events[-1]["response"]["output"][1]["call_id"], "call_1")
            self.assertEqual(client.get("/v1/responses/" + events[-1]["response"]["id"]).status_code, 200)

    def test_invalid_compaction_never_replaces_original_context(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        bad = [
            {},
            {"choices": [{"message": {"content": "only progress", "phase": "commentary"}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "partial summary"}, "finish_reason": "length"}]},
            {"choices": [{"message": {"content": "summary", "tool_calls": [{"id": "call_x"}]}, "finish_reason": "stop"}]},
        ]
        for reply in bad:
            with self.subTest(reply=reply):
                async def chat(req):
                    return reply
                app = FastAPI()
                install_responses(app, chat, "test")
                with TestClient(app) as client:
                    response = client.post("/v1/responses/compact", json={"input": "original context"})
                    self.assertEqual(response.status_code, 502)
                    self.assertNotIn("output", response.json())
                    self.assertEqual(client.get("/v1/codex/diagnostics").json()["active_compactions"], 0)

    def test_compaction_roundtrip(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        async def chat(req):
            body = await req.json()
            self.assertFalse(body["stream"])
            self.assertIn("original project", body["messages"][-1]["content"])
            return {"choices": [{"message": {"content": "Project handover"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            response = client.post("/v1/responses/compact", json={"input": "original project"})
            self.assertEqual(response.status_code, 200)
            item = response.json()["output"][0]
            self.assertEqual(item["type"], "compaction")
            self.assertTrue(item["encrypted_content"].startswith("qe_compact_v1:"))
            self.assertEqual(response.json()["usage"]["total_tokens"], 15)

    def test_compaction_replay(self):
        c = ContentStore()
        ref = c.put("Project handover")
        out, _ = translate({"input": [{"type": "compaction", "encrypted_content": "qe_compact_v1:" + ref},
                                     {"role": "user", "content": "Continue"}]}, content_store=c)
        self.assertIn("Project handover", out["messages"][0]["content"])
        self.assertEqual(out["messages"][-1]["content"], "Continue")
        with self.assertRaises(ValueError):
            translate({"input": [{"type": "compaction", "encrypted_content": "invalid"}]}, content_store=c)
        c.close()

    def test_reasoning_summary_nonstream(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        requests = []
        async def chat(req):
            body = await req.json()
            requests.append(body)
            if len(requests) == 1:
                return {"choices": [{"message": {"content": "answer", "reasoning_content": "raw local reasoning"}, "finish_reason": "stop"}]}
            self.assertFalse(body["enable_thinking"])
            self.assertEqual(body["tool_choice"], "none")
            return {"choices": [{"message": {"content": "Approach summary"}, "finish_reason": "stop"}]}
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"input": "question"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["output"][-1]["summary"][0]["text"], "Approach summary")
            self.assertNotIn("raw local reasoning", response.text)
            self.assertEqual(len(requests), 2)

    def test_reasoning_summary_stream(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from fastapi.responses import StreamingResponse
        import json
        async def chat(req):
            body = await req.json()
            if not body["stream"]:
                return {"choices": [{"message": {"content": "Summary"}, "finish_reason": "stop"}]}
            async def chunks():
                for delta, finish in [({"reasoning_content": "raw local reasoning"}, None), ({"content": "answer"}, None), ({}, "stop")]:
                    yield "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks())
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"input": "question", "stream": True})
            events = [json.loads(l[6:]) for l in response.text.splitlines() if l.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "response.completed")
            self.assertEqual(events[-1]["response"]["output"][-1]["summary"][0]["text"], "Summary")
            self.assertTrue(any(e["type"] == "response.reasoning_summary_text.delta" for e in events))
            self.assertNotIn("raw local reasoning", response.text)

    def test_reasoning_summary_disabled(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        requests = []
        async def chat(req):
            requests.append(await req.json())
            return {"choices": [{"message": {"content": "answer", "reasoning_content": "raw local reasoning"}, "finish_reason": "stop"}]}
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            response = client.post("/v1/responses", json={"input": "question", "reasoning": {"summary": "none"}})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(requests), 1)
            self.assertEqual(len(response.json()["output"]), 1)

if __name__ == "__main__":
    unittest.main()
