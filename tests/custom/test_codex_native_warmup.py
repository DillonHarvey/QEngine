"""Transport and scheduler contract tests; no claim of live CUDA execution."""
import json
from pathlib import Path
import sys
import unittest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_responses import install_responses
from codex_reasoning import policy_messages
from codex_task_reasoning import TaskFocus, apply_task_guidance
from unittest.mock import patch


class NativeWarmupTests(unittest.TestCase):
    @patch.dict("os.environ", QE_CODEX_TASK_PROFILES="1")
    def test_gpu_warmup_usage_and_continuation(self):
        seen = []
        async def chat(req):
            body = await req.json()
            seen.append((getattr(req,"qe_codex_prefill_only",False),body,req.qe_codex_task_focus))
            if getattr(req,"qe_codex_prefill_only",False):
                return {"qe_prefill_only":True,"prompt_tokens":99,"cached_tokens":80,"completion_tokens":0}
            async def chunks():
                yield "data: "+json.dumps({"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]})+"\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks())
        app=FastAPI()
        install_responses(app,chat,"test",native_prefill=True,adaptive_reasoning=True)
        def result(ws):
            while True:
                item=ws.receive_json()
                if item["type"] in ("response.completed","response.failed","error"):
                    return item
        with TestClient(app) as client:
            with client.websocket_connect("/v1/responses") as ws:
                ws.send_json({"type":"response.create","input":"read server/app.py","store":False,"generate":False,
                              "reasoning":{"effort":"high","summary":"none"}})
                warm=result(ws)
                self.assertEqual(warm["type"],"response.completed")
                self.assertEqual(warm["response"]["output"],[])
                self.assertEqual(warm["response"]["usage"]["input_tokens"],99)
                self.assertEqual(warm["response"]["usage"]["output_tokens"],0)
                ws.send_json({"type":"response.create","input":[],"store":False,
                              "previous_response_id":warm["response"]["id"],
                              "reasoning":{"effort":"high","summary":"none"}})
                self.assertEqual(result(ws)["type"],"response.completed")
                self.assertEqual(seen[0][1]["messages"],seen[1][1]["messages"])
                self.assertEqual([v[1]["reasoning_effort"] for v in seen], ["high", "high"])
                self.assertEqual(policy_messages(seen[0][1]["messages"], seen[0][1]["reasoning_effort"]),
                                 policy_messages(seen[1][1]["messages"], seen[1][1]["reasoning_effort"]))
                self.assertEqual([v[2] for v in seen], [TaskFocus(0, "read_file")] * 2)
                def render(row):
                    messages, label = apply_task_guidance(row[1]["messages"], row[2])
                    self.assertEqual(label, "read_file")
                    return policy_messages(messages, row[1]["reasoning_effort"])
                self.assertEqual(render(seen[0]), render(seen[1]))
                self.assertEqual([v[0] for v in seen],[True,False])
            metrics=client.get("/v1/codex/diagnostics").json()
            self.assertEqual(metrics["websocket_gpu_warmups"],1)
            self.assertEqual(metrics["websocket_warmup_computed"],19)
            self.assertEqual(metrics["websocket_protocol_only_warmups"],0)

    def test_unsupported_native_prompt_falls_back(self):
        async def chat(req):
            self.assertTrue(req.qe_codex_prefill_only)
            return {"qe_prefill_only":False}
        app=FastAPI()
        install_responses(app,chat,"test",native_prefill=True)
        with TestClient(app) as client:
            with client.websocket_connect("/v1/responses") as ws:
                ws.send_json({"type":"response.create","generate":False,"input":"setup"})
                while True:
                    item=ws.receive_json()
                    if item["type"] in ("response.completed","error"):
                        break
                self.assertEqual(item["type"],"response.completed")
                self.assertEqual(item["response"]["usage"]["input_tokens"],0)
            self.assertEqual(client.get("/v1/codex/diagnostics").json()["websocket_protocol_only_warmups"],1)


if __name__=="__main__":
    unittest.main()
