"""CPU-only regressions for Codex client MCP/Responses interoperability."""
import json
import os
import sys
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_responses import translate, install_responses
from codex_tool_protocol import ToolRegistry, wire_name
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient


def function(name):
    return {"type": "function", "name": name, "description": "Read a resource", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}


def ns(name):
    return {"type": "namespace", "name": name, "tools": [function("read")]}


SEARCH = {"type": "tool_search", "execution": "client", "description": "Search client tools"}


class ProtocolTests(unittest.TestCase):
    def test_namespaced_collision_and_choice(self):
        body = {"input": "read", "tools": [ns("one"), ns("two"), function("read")],
                "tool_choice": {"type": "function", "namespace": "two", "name": "read"}}
        out, _ = translate(body)
        self.assertEqual(len(out["tools"]), 3)
        self.assertEqual(out["tool_choice"]["function"]["name"], wire_name("two", "read"))
        self.assertNotEqual(wire_name("one", "read"), wire_name("two", "read"))

    def test_dynamic_discovery_replay(self):
        items = [{"type": "tool_search_call", "call_id": "call_s", "execution": "client", "arguments": {"query": "read"}},
                 {"type": "tool_search_output", "call_id": "call_s", "status": "completed", "execution": "client", "tools": [ns("files")]}]
        out, _ = translate({"input": items, "tools": [SEARCH]})
        self.assertEqual(out["messages"][-1]["tool_call_id"], "call_s")
        self.assertEqual(len(out["tools"]), 2)
        again, _ = translate({"input": "continue", "tools": [SEARCH]}, out["messages"])
        self.assertIn(wire_name("files", "read"), [t["function"]["name"] for t in again["tools"]])

    def test_mcp_structured_output_and_named_missing_id(self):
        items = [{"type": "function_call", "namespace": name, "name": "read", "call_id": name, "arguments": "{}"} for name in ("one", "two")]
        items.append({"type": "function_call_output", "namespace": "two", "name": "read", "output": [{"type": "input_text", "text": "file"}, {"type": "input_image", "image_url": "data:image/png;base64,abc"}]})
        out, _ = translate({"input": items})
        self.assertEqual(out["messages"][-1]["tool_call_id"], "two")
        self.assertEqual(out["messages"][-1]["content"][1]["type"], "image_url")

    def test_unrelated_named_result_not_attached(self):
        out, _ = translate({"input": [{"type": "function_call", "name": "read", "call_id": "a", "arguments": "{}"},
                                     {"type": "function_call_output", "name": "goal", "output": "local result"}]})
        self.assertEqual(out["messages"][-1]["role"], "user")

    def test_discovery_schemas_not_duplicated_in_visible_output(self):
        large = ns("files")
        large["tools"][0]["parameters"]["properties"]["path"]["description"] = "SCHEMA_SENTINEL" * 1000
        out, _ = translate({"tools": [SEARCH], "input": [
            {"type": "tool_search_call", "call_id": "call_s", "execution": "client", "arguments": {"query": "files"}},
            {"type": "tool_search_output", "call_id": "call_s", "execution": "client", "tools": [large]}]})
        output = out["messages"][-1]
        self.assertNotIn("SCHEMA_SENTINEL", output["content"])
        self.assertEqual(output["_qe_codex_tools"], [large])
        self.assertIn(wire_name("files", "read"), output["content"])
        self.assertIn("SCHEMA_SENTINEL", json.dumps(out["tools"]))
        replay, _ = translate({"input": "continue", "tools": [SEARCH]}, out["messages"])
        self.assertEqual(len(replay["tools"]), 2)

    def test_code_mode_exec_stream_and_replay(self):
        # Simulate native model output. Codex, not QEngine, executes JavaScript.
        source = '// @exec: {"yield_time_ms":1000}\nconst r = await tools.mcp__files__read({path:"café"});\ntext(r);'
        exec_tool = {"type": "custom", "name": "exec",
                     "description": "Run JavaScript code. Discover nested tools through ALL_TOOLS.",
                     "format": {"type": "grammar", "syntax": "lark", "definition": r"start: /[\s\S]+/"}}
        wait_tool = {"type": "function", "name": "wait", "parameters": {"type": "object",
                     "properties": {"cell_id": {"type": "string"}}}}
        tools = [{"type": "namespace", "name": "functions", "tools": [exec_tool, wait_tool]}]
        alias = wire_name("functions", "exec")
        seen = []
        async def chat(req):
            b = await req.json()
            seen.append(b)
            if len(seen) == 1:
                delta = {"tool_calls": [{"index": 0, "id": "call_exec", "function": {
                    "name": alias, "arguments": json.dumps({"input": source}, ensure_ascii=False)}}]}
                finish = "tool_calls"
            else:
                delta = {"content": "ok"}
                finish = "stop"
            async def chunks():
                yield "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(chunks())
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            res = client.post("/v1/responses", json={"input": "read a file", "tools": tools, "stream": True})
            self.assertEqual(res.status_code, 200)
            events = [json.loads(l[6:]) for l in res.text.splitlines() if l.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "response.completed")
            item = events[-1]["response"]["output"][0]
            self.assertEqual((item["type"], item["namespace"], item["name"], item["call_id"]),
                             ("custom_tool_call", "functions", "exec", "call_exec"))
            self.assertEqual(item["input"], source)
            self.assertEqual(len(seen[0]["tools"]), 2)
            self.assertTrue(any(e["type"] == "response.custom_tool_call_input.delta" and e["delta"] == source for e in events))
            self.assertTrue(any(e["type"] == "response.custom_tool_call_input.done" and e["input"] == source for e in events))
            res2 = client.post("/v1/responses", json={"previous_response_id": events[-1]["response"]["id"],
                               "input": [{"type": "custom_tool_call_output", "call_id": "call_exec", "output": "file contents"}],
                               "tools": tools, "stream": True})
            self.assertEqual(res2.status_code, 200)
            events2 = [json.loads(l[6:]) for l in res2.text.splitlines() if l.startswith("data: ")]
            self.assertEqual(events2[-1]["type"], "response.completed")
            self.assertEqual(seen[-1]["messages"][-1]["tool_call_id"], "call_exec")
            self.assertEqual(len(seen[-1]["tools"]), 2)
            prior = next(c for m in seen[-1]["messages"] for c in m.get("tool_calls", []) if c["id"] == "call_exec")
            self.assertEqual(json.loads(prior["function"]["arguments"])["input"], source)

    def test_additional_tools(self):
        out, _ = translate({"input": [{"type": "additional_tools", "role": "developer", "tools": [ns("new")]},
                                     {"role": "user", "content": "read"}]})
        self.assertEqual(out["tools"][0]["function"]["name"], wire_name("new", "read"))

    def test_stream_roundtrip(self):
        seen = []
        async def chat(req):
            b = await req.json()
            seen.append(b)
            async def chunks():
                d = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_m", "function": {"name": wire_name("files", "read"), "arguments": '{"path":"café"}'}},
                                                           {"index": 1, "id": "call_extra", "function": {"name": wire_name("files", "read"), "arguments": "{}"}}]}, "finish_reason": "tool_calls"}]}
                if len(seen) > 1:
                    d = {"choices": [{"delta": {"content": "Received"}, "finish_reason": "stop"}]}
                data = ("data: " + json.dumps(d, ensure_ascii=False) + "\r\n\r\ndata: [DONE]\r\n\r\n").encode()
                for i in range(len(data)):
                    yield data[i:i+1]
            return StreamingResponse(chunks())
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            res = client.post("/v1/responses", json={"input": "read", "stream": True, "tools": [ns("files")], "parallel_tool_calls": True})
            events = [json.loads(l[6:]) for l in res.text.splitlines() if l.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "response.completed")
            items = events[-1]["response"]["output"]
            self.assertEqual([i["call_id"] for i in items], ["call_m", "call_extra"])
            self.assertEqual((items[0]["namespace"], items[0]["name"], items[0]["call_id"]), ("files", "read", "call_m"))
            self.assertEqual(json.loads(items[0]["arguments"])["path"], "café")
            res2 = client.post("/v1/responses", json={"previous_response_id": events[-1]["response"]["id"], "input": [{"type": "function_call_output", "tool_call_id": items[0]["id"], "output": "ok"}], "stream": True, "tools": [ns("files")]})
            self.assertEqual(res2.status_code, 200)
            self.assertIn("event: response.completed", res2.text)
            self.assertEqual(seen[-1]["messages"][-1]["tool_call_id"], "call_m")
            self.assertEqual(seen[-1]["messages"][-1]["content"], "Result for parallel call 1:\nok")
            self.assertNotIn("_qe_codex_result_position", seen[-1]["messages"][-1])

    def test_client_discovery_emits_native_call(self):
        async def chat(req):
            return {"choices": [{"message": {"content": None, "tool_calls": [{"id": "call_s", "type": "function", "function": {"name": "tool_search", "arguments": '{"query":"files"}'}}]}, "finish_reason": "tool_calls"}]}
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            res = client.post("/v1/responses", json={"input": "find files", "tools": [SEARCH]})
            self.assertEqual(res.status_code, 200)
            item = res.json()["output"][0]
            self.assertEqual((item["type"], item["execution"], item["call_id"]), ("tool_search_call", "client", "call_s"))
            self.assertEqual(item["arguments"], {"query": "files"})


if __name__ == "__main__":
    unittest.main()
