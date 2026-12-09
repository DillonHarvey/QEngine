"""Local read-only MCP fixture for the Windows Code Mode acceptance suite (stdio JSON-RPC)."""
import json
import sys
from pathlib import Path


def serve(fixture):
    data = json.loads(Path(fixture).read_text(encoding="utf-8"))
    name = data["tool"]
    tool = {"name": name, "description": "QEngine acceptance read-only challenge lookup.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            "annotations": {"readOnlyHint": True}}
    for line in sys.stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        reply = {"id": message["id"], "jsonrpc": "2.0"}
        method = message.get("method")
        if method == "initialize":
            reply["result"] = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}}, "serverInfo": {"name": "qengine-acceptance", "version": "1"},
            }
        elif method == "tools/list":
            reply["result"] = {"tools": [tool]}
        elif method == "tools/call" and message["params"].get("name") == name:
            reply["result"] = {"content": [{"type": "text", "text": data["value"]}]}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Unknown fixture method or tool"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    serve(sys.argv[1])
