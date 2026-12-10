"""Exercise the full protocol workload over real loopback sockets with scripted inference."""
import json
from pathlib import Path
import re
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import uvicorn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"server"))
from codex_responses import install_responses
from codex_benchmark_workload import run_phase, verify_call, ProtocolError, TOOL, TRANSPORTS, workload_context, scheduler_matches


class WorkloadTests(unittest.TestCase):
    def test_live_transport_matrix_with_mock_inference(self):
        app=FastAPI()

        async def chat(req):
            body=await req.json()
            results=[m for m in body["messages"] if m["role"]=="tool"]
            if results:
                previous=json.loads(results[-1]["content"])
                step,receipt=previous["next_step"],previous["next_receipt"]
            else:
                task=next(m["content"] for m in body["messages"] if m["role"]=="user")
                receipt=re.search(r"receipt ([0-9a-f]{8})",task)[1]
                step=1
            if body.get("tool_choice")=="none":
                delta={"content":previous["final"]}
                finish="stop"
            else:
                delta={"tool_calls":[{"index":0,"id":"call_"+str(step),
                                     "type":"function","function":{"name":TOOL["name"],
                                     "arguments":json.dumps({"step":step,"receipt":receipt})}}]}
                finish="tool_calls"
            async def chunks():
                yield "data: "+json.dumps({"choices":[{"delta":delta,"finish_reason":None}]})+"\n\n"
                yield "data: "+json.dumps({"choices":[{"delta":{},"finish_reason":finish}],
                    "usage":{"prompt_tokens":100+10*len(results),"completion_tokens":4,
                             "prompt_tokens_details":{"cached_tokens":80 if results else 0}}})+"\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks())
        install_responses(app,chat,"test",models={"test"})

        @app.get("/v1/codex/performance")
        async def perf():
            return {"replicas_expected":1,"replicas_reporting":1,"workers":[
                {"session_started":1,"queued":0,"decoding":0,"engine_events":{"evict":0},
                 "session":{"gen_tokens":0},"kv_used_tokens":100}]}

        sock=socket.socket()
        sock.bind(("127.0.0.1",0))
        base="http://127.0.0.1:"+str(sock.getsockname()[1])+"/v1"
        server=uvicorn.Server(uvicorn.Config(app,log_level="error",lifespan="on"))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            deadline=time.monotonic()+5
            while not server.started and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertTrue(server.started)
            args=SimpleNamespace(context_words=8,result_bytes=64,temperature=0,effort="none",
                                 summary="none",max_output_tokens=64,tool_choice="forced",
                                 timeout=10,tool_delay_ms=0,sample_interval=.1)
            for transport in TRANSPORTS:
                with self.subTest(transport=transport):
                    row=run_phase(base,"test",transport,4,3,args,"matrix")
                    self.assertTrue(row["passed"],row)
                    self.assertEqual(row["validated_fixture_calls"],12)
                    self.assertEqual(row["responses"],16)
                    self.assertEqual(row["continuation_tool_ready"]["count"],8)
                    self.assertEqual(row["diagnostics_delta"]["validated_calls"],12)
                    self.assertEqual(row["diagnostics_delta"]["websocket_continuations"],12 if transport=="ws-delta" else 0)
        finally:
            server.should_exit=True
            thread.join(5)
            sock.close()

    def test_mixed_context_and_scheduler_guard(self):
        args = SimpleNamespace(context_words=8, context_pattern=[1, 3])
        one, two = workload_context(1, "tag", args), workload_context(2, "tag", args)
        self.assertEqual(one.count("Workspace source cache reference."), 1)
        self.assertEqual(two.count("Workspace source cache reference."), 3)
        self.assertEqual(one, workload_context(3, "tag", args))
        args.unique_prefix = True
        self.assertNotEqual(workload_context(1, "tag", args), workload_context(3, "tag", args))
        snapshot = {"workers": [{"scheduler": {"policy": "adaptive", "telemetry": True}}]}
        self.assertTrue(scheduler_matches(snapshot, "adaptive"))
        self.assertFalse(scheduler_matches(snapshot, "legacy"))
        self.assertFalse(scheduler_matches({"workers": []}, "adaptive"))
        self.assertFalse(scheduler_matches({"workers": [{}]}, "adaptive"))
        self.assertTrue(scheduler_matches({"workers": [{}]}, None))

    def test_wrong_receipt_rejected(self):
        response={"output":[{"type":"function_call","name":TOOL["name"],"call_id":"c",
                             "arguments":json.dumps({"step":1,"receipt":"other"})}]}
        with self.assertRaises(ProtocolError):
            verify_call(response,1,"expected",set())


if __name__=="__main__":
    unittest.main()
