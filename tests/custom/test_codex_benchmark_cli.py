"""Exercise the actual Codex executable and MCP fixture through a scripted adapter."""
import argparse
import json
from pathlib import Path
import re
import shutil
import socket
import sys
import threading
import time
from types import SimpleNamespace
import uvicorn
from fastapi import FastAPI

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"server"))
from codex_benchmark_cli import run_cli_phase
from codex_cli_smoke import stream
from codex_host_version import HostVersionBlocked, require_host_version
from codex_models import model_catalog
from codex_responses import install_responses
from think_budget import QWEN4_RULES


def test(codex):
    app=FastAPI()
    catalog,_=model_catalog("qwen-smoke",QWEN4_RULES,131072,tool_mode="code_mode_only")
    catalog["supports_websockets"]=True

    async def chat(req):
        body=await req.json()
        outputs=[m["content"] for m in body["messages"] if m["role"]=="tool"]
        if outputs and "QE_FINAL QENGINE_DONE_" in json.dumps(outputs[-1]):
            final=re.search(r"QE_FINAL (QENGINE_DONE_[0-9a-f]{8})",json.dumps(outputs[-1]))[1]
            return stream({"content":final},"stop")
        spec=next(t["function"] for t in body["tools"] if "Run JavaScript" in t["function"].get("description",""))
        if not outputs:
            source='text(await tools.tool_search({query:"QEngine benchmark fixture read_step",limit:4}));'
        else:
            if "QE_NEXT_RECEIPT" in json.dumps(outputs[-1]):
                text=json.dumps(outputs[-1])
                step=int(re.search(r"QE_NEXT_STEP (\d+)",text)[1])
                receipt=re.search(r"QE_NEXT_RECEIPT ([0-9a-f]{8})",text)[1]
            else:
                step=1
                receipt=re.search(r"Start at step 1 with receipt ([0-9a-f]{8})",json.dumps(body["messages"]))[1]
            source="text(await tools.mcp__qe_bench__read_step("+json.dumps({"step":step,"receipt":receipt})+"));"
        call={"index":0,"id":"bench_call_"+str(len(outputs)),"type":"function",
              "function":{"name":spec["name"],"arguments":json.dumps({"input":source})}}
        return stream({"tool_calls":[call]},"tool_calls")

    install_responses(app,chat,"qwen-smoke",models={"qwen-smoke"})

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
        deadline=time.monotonic()+8
        while not server.started and time.monotonic()<deadline:
            time.sleep(.02)
        assert server.started
        args=SimpleNamespace(context_words=0,result_bytes=64,model=None,effort="none",summary="none",timeout=120,sample_interval=.1)
        for transport in ("http","ws"):
            row=run_cli_phase(base,catalog,codex,transport,2,3,args,"matrix")
            assert row["passed"],row
            assert row["replayed_tool_results"]==6,row
            assert row["inter_tool_latency"]["count"]==4,row
            print(transport,"real Codex tool replay passed",flush=True)
    finally:
        server.should_exit=True
        thread.join(5)
        sock.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codex",default="codex")
    p.add_argument("--expect-version", default="auto")
    args=p.parse_args()
    executable=shutil.which(args.codex)
    try:
        require_host_version(executable, args.expect_version)
    except HostVersionBlocked as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2)
    test(executable)
