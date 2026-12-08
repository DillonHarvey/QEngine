"""CPU-only Codex adapter regression tests."""
import os
import sys
import tempfile
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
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
