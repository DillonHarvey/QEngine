"""Synthetic, read-only sequential challenge MCP fixture (stdio JSON-RPC).

The audit contains only step numbers, validity, rejection categories and timestamps, never receipts.
All input data is supplied by the isolated benchmark runner.
"""
import json
import sys
import time
from pathlib import Path
from codex_benchmark_evidence import rejection_reason


def serve(config_path, audit_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    audit = Path(audit_path)
    receipts = config["receipts"]
    turns = len(receipts)-1
    completed = 0
    if audit.exists():
        completed = sum(json.loads(line)["accepted"] for line in audit.read_text(encoding="utf-8").splitlines())
    tool = {"name":"read_step","description":"Read exactly one numbered QEngine benchmark record using the current receipt. Return the next receipt; call once per model turn, never batch.",
            "inputSchema":{"type":"object","properties":{"step":{"type":"integer"},"receipt":{"type":"string"}},
                           "required":["step","receipt"],"additionalProperties":False},
            "annotations":{"readOnlyHint":True}}
    for line in sys.stdin:
        try:
            message=json.loads(line)
            if "id" not in message:
                continue
            reply={"id":message["id"],"jsonrpc":"2.0"}
            method=message.get("method")
            if method=="initialize":
                reply["result"]={"protocolVersion":message["params"]["protocolVersion"],
                                 "capabilities":{"tools":{}},
                                 "serverInfo":{"name":"qengine-workload","version":"1"}}
            elif method=="tools/list":
                reply["result"]={"tools":[tool]}
            elif method=="ping":
                reply["result"]={}
            elif method=="tools/call" and message.get("params",{}).get("name")=="read_step":
                args=message["params"].get("arguments") or {}
                step=args.get("step")
                reason=rejection_reason(step, args.get("receipt"), completed, receipts)
                valid=reason=="accepted"
                with audit.open("a",encoding="utf-8") as f:
                    f.write(json.dumps({"step":step if type(step) is int else None,
                                        "expected_step":completed+1 if completed<turns else None,
                                        "accepted":valid,"reason":reason,"time_ns":time.time_ns()})+"\n")
                if valid:
                    completed+=1
                    result=f"QE_STEP_DONE {step}\nQE_NEXT_STEP {step+1}\nQE_NEXT_RECEIPT {receipts[completed]}\nQE_REMAINING {turns-completed}"
                    if completed==turns:
                        result+="\nQE_FINAL QENGINE_DONE_"+receipts[completed]
                    filler=("fixture source record "+str(step)+"\n")
                    size=config.get("result_bytes",0)
                    if size:
                        result+="\n"+(filler*(1+size//len(filler)))[:size]
                    reply["result"]={"content":[{"type":"text","text":result}]}
                else:
                    reply["result"]={"isError":True,"content":[{"type":"text","text":"Rejected: wrong step or receipt."}]}
            else:
                reply["error"]={"code":-32601,"message":"Unknown fixture method"}
            print(json.dumps(reply),flush=True)
        except (ValueError,KeyError,TypeError):
            # Malformed stdin is not a successful call.
            continue


if __name__=="__main__":
    serve(sys.argv[1],sys.argv[2])
