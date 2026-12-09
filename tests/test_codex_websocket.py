"""CPU regression for the native Responses WebSocket transport."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from codex_responses import install_responses


def create(ws, **body):
    ws.send_json(dict(type="response.create", model="test", store=False, **body))


def events(ws):
    rows = []
    while True:
        row = ws.receive_json()
        rows.append(row)
        if row["type"] in ("response.completed", "response.failed", "response.incomplete", "error"):
            return rows


class WebSocketTests(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {"QE_CODEX_WEBSOCKETS": "1"})
        env.start()
        self.addCleanup(env.stop)
        app = FastAPI()

        async def chat(req):
            body = await req.json()
            self.seen.append(body)
            async def chunks():
                yield "data: " + json.dumps({"choices": [{"delta": {"content": "answer"}, "finish_reason": None}]}) + "\n\n"
                yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11,
                              "prompt_tokens_details": {"cached_tokens": 9}}}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks(), media_type="text/event-stream")

        install_responses(app, chat, "test", cache_dir=self.temp.name, models={"test"})
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_warmup_delta_and_private_history(self):
        with self.client.websocket_connect("/v1/responses", headers={"thread-id": "a"}) as ws:
            create(ws, input="setup", generate=False)
            warm = events(ws)
            self.assertEqual(warm[-1]["type"], "response.completed")
            self.assertEqual(warm[-1]["response"]["output"], [])
            self.assertEqual(self.seen, [])
            rid = warm[-1]["response"]["id"]
            create(ws, input="task", previous_response_id=rid)
            result = events(ws)
            self.assertEqual(result[-1]["type"], "response.completed")
            self.assertEqual([row["sequence_number"] for row in result], list(range(len(result))))
            self.assertEqual([m["content"] for m in self.seen[-1]["messages"]], ["setup", "task"])
            last = result[-1]["response"]["id"]
            self.assertEqual(result[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"], 9)
            self.assertEqual(self.client.get("/v1/responses/" + last, headers={"thread-id": "a"}).status_code, 404)
            with self.client.websocket_connect("/v1/responses", headers={"thread-id": "a"}) as other:
                create(other, input="do not leak", previous_response_id=last)
                self.assertEqual(events(other)[-1]["error"]["code"], "previous_response_not_found")
            create(ws, input="next", previous_response_id=last)
            self.assertEqual(events(ws)[-1]["type"], "response.completed")
            self.assertEqual([m["content"] for m in self.seen[-1]["messages"]],
                             ["setup", "task", "answer", "next"])
            create(ws, input="new conversation")
            self.assertEqual(events(ws)[-1]["type"], "response.completed")
            self.assertEqual([m["content"] for m in self.seen[-1]["messages"]], ["new conversation"])
        metrics = self.client.get("/v1/codex/diagnostics").json()
        self.assertEqual(metrics["websocket_warmups"], 1)
        self.assertEqual(metrics["websocket_continuations"], 3)
        self.assertEqual(metrics["active_requests"], 0)

    def test_named_lanes_and_fork(self):
        with self.client.websocket_connect("/v1/responses") as ws:
            create(ws, stream_id="a", input="parent")
            parent = events(ws)[-1]
            self.assertEqual(parent["stream_id"], "a")
            create(ws, stream_id="b", input="fork", previous_response_id=parent["response"]["id"])
            create(ws, stream_id="c", input="independent")
            complete = {}
            while len(complete) < 2:
                row = ws.receive_json()
                if row["type"] in ("response.completed", "response.failed", "error"):
                    complete[row["stream_id"]] = row
            self.assertEqual(set(complete), {"b", "c"})
            self.assertTrue(all(row["type"] == "response.completed" for row in complete.values()))
            histories = [[m["content"] for m in body["messages"]] for body in self.seen]
            self.assertIn(["parent", "answer", "fork"], histories)
            self.assertIn(["independent"], histories)

    def test_errors_recover_and_http_fallback(self):
        with self.client.websocket_connect("/v1/responses") as ws:
            ws.send_text("{")
            self.assertEqual(events(ws)[-1]["error"]["code"], "invalid_json")
            create(ws, stream_id="!", input="bad")
            self.assertEqual(events(ws)[-1]["error"]["code"], "invalid_stream_id")
            ws.send_json({"type": "response.create", "model": "missing", "input": "bad"})
            self.assertEqual(events(ws)[-1]["error"]["code"], "model_not_found")
            create(ws, input="good")
            self.assertEqual(events(ws)[-1]["type"], "response.completed")
        response = self.client.post("/v1/responses", json={"model": "test", "input": "http", "stream": True})
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: response.completed", response.text)
        self.assertEqual(self.client.get("/v1/codex/diagnostics").json()["active_requests"], 0)

    def test_http_missing_previous_response_uses_replay_error(self):
        r = self.client.post("/v1/responses", json={"model": "test", "input": "replay",
                                                    "previous_response_id": "resp_missing"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.json()["error"]["code"], "previous_response_not_found")

    def test_disconnect_closes_inference_and_releases_request(self):
        closed = threading.Event()
        app = FastAPI()

        async def chat(req):
            async def chunks():
                try:
                    yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    await asyncio.Future()
                finally:
                    closed.set()
            return StreamingResponse(chunks(), media_type="text/event-stream")

        install_responses(app, chat, "test")
        with TestClient(app) as client:
            with client.websocket_connect("/v1/responses", headers={"thread-id": "cancel"}) as ws:
                create(ws, input="cancel me")
                while ws.receive_json()["type"] != "response.output_text.delta":
                    pass
            self.assertTrue(closed.wait(5), "inference iterator not closed on disconnect")
            stats = client.get("/v1/codex/diagnostics").json()
            self.assertEqual(stats["active_requests"], 0)
            self.assertEqual(stats["websocket_active_connections"], 0)
            self.assertEqual(stats["completed_responses"], 0)

    def test_browser_origin_denied(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/v1/responses", headers={"origin": "https://example.org"}):
                pass

    def test_stored_response_can_continue_on_another_socket(self):
        headers = {"thread-id": "stored"}
        with self.client.websocket_connect("/v1/responses", headers=headers) as ws:
            ws.send_json({"type": "response.create", "model": "test", "input": "stored", "store": True})
            rid = events(ws)[-1]["response"]["id"]
        with self.client.websocket_connect("/v1/responses", headers={"thread-id": "other"}) as ws:
            create(ws, input="denied", previous_response_id=rid)
            self.assertEqual(events(ws)[-1]["error"]["code"], "previous_response_not_found")
        with self.client.websocket_connect("/v1/responses", headers=headers) as ws:
            create(ws, input="allowed", previous_response_id=rid)
            self.assertEqual(events(ws)[-1]["type"], "response.completed")
            self.assertEqual([m["content"] for m in self.seen[-1]["messages"]], ["stored", "answer", "allowed"])


if __name__ == "__main__":
    unittest.main()
