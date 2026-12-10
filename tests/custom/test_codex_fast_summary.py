"""Regression for nonblocking automatic tool summaries and scoped enrichment."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_responses import install_responses


class FastSummaryTests(unittest.TestCase):
    def test_ephemeral_tool_turn_does_not_infer_summary(self):
        seen = []
        async def chat(req):
            body = await req.json()
            seen.append(body)
            async def chunks():
                yield "data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "private", "tool_calls": [
                    {"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]}, "finish_reason": None}]}) + "\n\n"
                yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                yield "data: [DONE]\n\n"
            if not body["stream"]:
                raise AssertionError("ephemeral tool summary must not invoke inference")
            return StreamingResponse(chunks())
        app = FastAPI()
        install_responses(app, chat, "test")
        with patch.dict(os.environ, {"QE_CODEX_ASYNC_SUMMARIES": "1"}), TestClient(app) as client:
            with client.websocket_connect("/v1/responses") as ws:
                ws.send_json({"type":"response.create","model":"test","store":False,"input":"look it up",
                              "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                              "reasoning":{"summary":"auto"}})
                while True:
                    row = ws.receive_json()
                    if row["type"] in ("response.completed","response.failed","error"):
                        break
                self.assertEqual(row["type"],"response.completed")
                self.assertIn("awaiting tool results", row["response"]["output"][-1]["summary"][0]["text"])
                self.assertNotIn("private", json.dumps(row))
                self.assertEqual(len(seen),1)
                rid = row["response"]["id"]
            self.assertEqual(client.get("/v1/codex/summaries/" + rid).status_code,404)
            self.assertEqual(client.get("/v1/codex/diagnostics").json()["summary_tool_fast_path"],1)

    def test_stored_turn_enrichment_is_separate_and_scoped(self):
        async def chat(req):
            body = await req.json()
            if not body["stream"]:
                if body.get("enable_thinking") is False and not body.get("tools"):
                    await asyncio.sleep(.05)
                    return {"choices":[{"message":{"content":"Detailed public summary"},"finish_reason":"stop"}]}
                return {"choices":[{"message":{"content":None,"reasoning_content":"private",
                    "tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
                    "finish_reason":"tool_calls"}]}
            raise AssertionError("nonstream test")
        app = FastAPI()
        install_responses(app, chat, "test")
        h = {"thread-id":"owner"}
        with patch.dict(os.environ, {"QE_CODEX_ASYNC_SUMMARIES":"1"}), TestClient(app) as client:
            r = client.post("/v1/responses", headers=h, json={"model":"test","input":"look it up","store":True,
                "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                "reasoning":{"summary":"auto"}})
            self.assertEqual(r.status_code,200,r.text)
            response = r.json()
            self.assertIn("awaiting tool results",response["output"][-1]["summary"][0]["text"])
            path = "/v1/codex/summaries/" + response["id"]
            deadline = time.monotonic()+3
            while time.monotonic()<deadline:
                result = client.get(path,headers=h)
                if result.status_code == 200:
                    break
                time.sleep(.05)
            self.assertEqual(result.status_code,200,result.text)
            self.assertEqual(result.json()["reasoning"]["summary"][0]["text"],"Detailed public summary")
            self.assertEqual(client.get(path,headers={"thread-id":"other"}).status_code,404)
            self.assertEqual(client.get("/v1/responses/"+response["id"],headers=h).json()["output"],response["output"])


class SummaryPriorityTests(unittest.IsolatedAsyncioTestCase):
    async def test_foreground_preempts_background_summary(self):
        from codex_diagnostics import CodexDiagnostics
        from codex_summaries import SummaryQueue
        metrics = CodexDiagnostics()
        queue = SummaryQueue(metrics)
        queue.quiet_s = .05
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def work():
            started.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        try:
            queue.submit("resp_1", "owner", work)
            await asyncio.wait_for(started.wait(), 2)
            queue.notify_foreground()
            await asyncio.wait_for(cancelled.wait(), 2)
            self.assertEqual(metrics.snapshot()["summary_jobs_preempted"], 1)
            self.assertEqual(metrics.snapshot()["summary_jobs_completed"], 0)
            self.assertIsNone(queue.get("resp_1", "owner"))
        finally:
            await queue.close()

    async def test_busy_foreground_defers_background_summary(self):
        from codex_diagnostics import CodexDiagnostics
        from codex_summaries import SummaryQueue
        metrics = CodexDiagnostics()
        queue = SummaryQueue(metrics)
        queue.quiet_s = .05
        started = asyncio.Event()

        async def work():
            started.set()
            return {"type": "reasoning"}

        try:
            metrics.add(active_requests=1)
            queue.submit("resp_2", "owner", work)
            await asyncio.sleep(.25)
            self.assertFalse(started.is_set())
            metrics.add(active_requests=-1)
            await asyncio.wait_for(started.wait(), 2)
            await asyncio.gather(*tuple(queue.tasks))
            self.assertEqual(metrics.snapshot()["summary_jobs_completed"], 1)
        finally:
            await queue.close()


if __name__ == "__main__":
    unittest.main()
