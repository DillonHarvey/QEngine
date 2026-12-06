"""CPU-only Codex Responses protocol regression tests; no model, CUDA or network service.
Run: python tests/test_codex_responses.py
The actual request translator, Qwen parser, reply serializer and HTTP handler
are loaded from app.py's AST to avoid importing the native inference stack.
The scripted chat_body isolates the wire contract; test_server_mock.py and
real Codex CLI testing are still needed for engine/template parity.
"""
import ast
import asyncio
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import codex_tools as ct
from codex_tools import ResponsesError

MODEL = "qwen-test"
USAGE = {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25,
         "prompt_tokens_details": {"cached_tokens": 3}, "completion_tokens_details": {"reasoning_tokens": 1}}
SHELL = {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {
    "command": {"type": "string"}, "options": {"type": "object", "properties": {
        "timeout": {"type": "integer"}}, "additionalProperties": False}},
    "required": ["command"], "additionalProperties": False}}
WEB = {"type": "web_search", "external_web_access": True}
RESULT = {"status": "completed", "results": [{"url": "https://example.org/docs", "title": "Docs", "snippet": "Example"}]}


def load_handler():
    path = ROOT / "server" / "app.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = {"responses_check", "responses_type", "responses_arguments", "responses_tool_name", "responses_tools",
             "responses_parts", "responses_messages", "responses_request", "ResponsesReply", "parse_tool_calls"}
    nodes = [n for n in tree.body if getattr(n, "name", "") in names]
    build = next(n for n in tree.body if getattr(n, "name", "") == "build_app")
    route = next(n for n in build.body if getattr(n, "name", "") == "responses")
    route.decorator_list = []
    ns = dict(globals(), codex_tools=ct, model_name=MODEL, SSE_KEEPALIVE_S=0.01,
              gen=SimpleNamespace(profile=SimpleNamespace(family="qwen38-27b"), vision=None),
              TOOL_FORMAT="qwen", OUT_MARK="\u0001", diag=lambda *a: None)
    exec(compile(ast.Module(body=nodes + [route], type_ignores=[]), str(path), "exec"), ns)
    return ns


def events(r):
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream"), r.headers
    result = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert [e["sequence_number"] for e in result] == list(range(len(result))), result
    assert sum(e["type"] == "response.created" for e in result) == 1, result
    assert sum(e["type"] in ("response.completed", "response.incomplete", "response.failed") for e in result) == 1, result
    return result


def call(name, args):
    return {"id": "call_" + uuid.uuid4().hex, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"QE_WEB_SEARCH_URL": "", "QE_WEB_SEARCH_INDEX_URL": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.ns = load_handler()
        self.turns, self.rounds = [], []
        async def chat_body(req, body, t_in, reply):
            self.rounds.append(copy.deepcopy(body))
            action = self.turns.pop(0)
            async def frames():
                yield reply.start()
                if action == "crash":
                    yield reply.delta("message", "partial")
                    raise RuntimeError("private failure details")
                if action == "eof":
                    return
                if isinstance(action, list):
                    yield reply.delta("reasoning", "Use tools")
                    yield reply.finish("stop", action, USAGE)
                else:
                    yield reply.delta("message", action)
                    yield reply.finish("stop", [], USAGE)
            if body.get("stream"):
                return StreamingResponse(frames(), media_type="text/event-stream")
            async for _ in frames():
                pass
            return reply.response
        self.ns["chat_body"] = chat_body
        app = FastAPI()
        app.post("/v1/responses")(self.ns["responses"])
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def post(self, tools=None, **kwargs):
        return self.client.post("/v1/responses", json={"model": MODEL, "input": "hey", "stream": True,
                                "store": False, "tools": tools or [], **kwargs})

    def test_first_request_optional_tools(self):
        self.turns = ["Hello!"]
        result = events(self.post([WEB, {"type": "future_hosted"}, SHELL]))
        self.assertEqual(result[-1]["type"], "response.completed")
        self.assertEqual([t["function"]["name"] for t in self.rounds[0]["tools"]], ["shell"])

    def test_required_tools_and_allowed_tools(self):
        for choice in ("required", {"type": "web_search"}, {"type": "future_hosted"},
                       {"type": "allowed_tools", "mode": "required", "tools": [{"type": "web_search"}]}):
            r = self.post([WEB], tool_choice=choice)
            self.assertEqual(r.status_code, 400, r.text)
            self.assertEqual(r.json()["error"]["param"], "tool_choice")
        self.assertFalse(self.rounds)
        self.turns = ["No search needed"]
        result = events(self.post([WEB], tool_choice={"type": "allowed_tools", "mode": "auto",
                                                    "tools": [{"type": "web_search"}]}))
        self.assertEqual(result[-1]["type"], "response.completed")
        self.assertEqual(self.rounds[-1]["tool_choice"], "none")

    def test_dynamic_namespace_and_client_failure_replay(self):
        namespace = {"type": "namespace", "name": "mcp.example", "tools": [SHELL]}
        alias = self.ns["responses_tool_name"]({"name": "shell", "namespace": "mcp.example"})[0]
        self.turns = [[call(alias, {"command": "echo test"})]]
        ev = events(self.post([namespace]))
        item = next(x for x in ev[-1]["response"]["output"] if x["type"] == "function_call")
        self.assertEqual(item["namespace"], "mcp.example")
        self.assertFalse(ev[-1]["response"]["end_turn"])
        history = [{"role": "user", "content": "test"}, *ev[-1]["response"]["output"],
                   {"type": "function_call_output", "call_id": item["call_id"], "output": "Exit code 1: failed"}]
        self.turns = ["The tool failed. I can try another command."]
        self.assertEqual(events(self.post([namespace], input=history))[-1]["type"], "response.completed")
        self.assertEqual(self.rounds[-1]["messages"][-1]["content"], "Exit code 1: failed")

    def test_invalid_arguments_never_dispatched(self):
        for args in ({}, {"command": 3}, {"command": "x", "unknown": True},
                     {"command": "x", "options": {"timeout": "bad"}}):
            self.turns = [[call("shell", args)]]
            ev = events(self.post([SHELL]))
            self.assertEqual(ev[-1]["type"], "response.failed")
            self.assertEqual(ev[-1]["response"]["error"]["code"], "invalid_tool_call")
            self.assertFalse(any(e.get("item", {}).get("type") == "function_call" for e in ev))

    def test_parser_preserves_unknown_for_responses(self):
        raw = ("<tool_call>\n<function=shell>\n<parameter=command>\nls\n</parameter>\n"
               "<parameter=extra>\n123\n</parameter>\n</function>\n</tool_call>")
        tools = self.ns["responses_tools"]([SHELL])[0]
        legacy = self.ns["parse_tool_calls"](raw, tools)
        strict = self.ns["parse_tool_calls"](raw, tools, preserve_unknown=True)
        self.assertEqual(legacy[0]["arguments"], {"command": "ls"})
        self.assertEqual(strict[0]["arguments"], {"command": "ls", "extra": 123})

    def test_hosted_web_search_and_replay(self):
        os.environ["QE_WEB_SEARCH_URL"] = "http://127.0.0.1:8888/search"
        self.turns = [[call(ct.WEB_ALIAS, {"query": "example docs"})], "Found https://example.org/docs"]
        with patch.object(ct, "search", return_value=RESULT) as search:
            ev = events(self.post([WEB], include=["web_search_call.action.sources"], max_output_tokens=30))
            search.assert_called_once()
        final = ev[-1]["response"]
        self.assertTrue(final["end_turn"])
        self.assertEqual(final["usage"]["output_tokens"], 10)
        self.assertEqual(final["usage"]["input_tokens"], 40)
        self.assertEqual(self.rounds[1]["max_completion_tokens"], 25)
        self.assertIn("example.org/docs", self.rounds[1]["messages"][-1]["content"])
        item = next(i for i in final["output"] if i["type"] == "web_search_call")
        self.assertEqual(item["action"]["sources"][0]["url"], RESULT["results"][0]["url"])
        self.assertEqual(item["status"], "completed")
        self.assertFalse(any(i["type"] == "function_call" for i in final["output"]))
        self.assertTrue(any(e["type"] == "response.web_search_call.completed" for e in ev))
        self.turns = ["I remember the result."]
        with patch.object(ct, "search", side_effect=AssertionError("history must not fetch")):
            ev = events(self.post([WEB], input=[{"role": "user", "content": "search"}, *final["output"],
                                                {"role": "user", "content": "follow up"}]))
        self.assertIn("example.org/docs", str(self.rounds[-1]["messages"]))

    def test_web_failure_nonstream_and_cached_mode(self):
        os.environ["QE_WEB_SEARCH_URL"] = "http://127.0.0.1:8888/search"
        self.turns = ["Hi"]
        events(self.post([dict(WEB, external_web_access=False)]))
        self.assertEqual(self.rounds[-1]["tools"], [])
        self.turns = [[call(ct.WEB_ALIAS, {"query": "test"})], "Search unavailable."]
        failed = {"status": "failed", "error": "offline", "results": []}
        with patch.object(ct, "search", return_value=failed):
            r = self.post([WEB], stream=False, tool_choice={"type": "web_search"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["end_turn"])
        self.assertEqual(self.rounds[-1]["tool_choice"], "none")
        self.assertIn("offline", self.rounds[-1]["messages"][-1]["content"])

    def test_unexpected_sse_error_and_missing_terminal(self):
        for action in ("crash", "eof"):
            self.turns = [action]
            ev = events(self.post())
            self.assertEqual(ev[-1]["type"], "response.failed")
            self.assertNotIn("private failure details", json.dumps(ev))


class AdapterTests(unittest.TestCase):
    def test_index_mode_and_schema(self):
        with patch.dict(os.environ, {"QE_WEB_SEARCH_URL": "https://example.org/search",
                                     "QE_WEB_SEARCH_INDEX_URL": ""}):
            self.assertIsNone(ct.search_spec(dict(WEB, indexed_web_access=True)))
            self.assertIsNone(ct.search_spec(dict(WEB, external_web_access=False)))
            self.assertIsNotNone(ct.search_spec(WEB))
        ct.validate_schema(ct.WEB_SCHEMA)
        ct.validate_arguments(ct.WEB_SCHEMA, {"query": "hi"})
        for value in ({"query": 2}, {}, {"query": "hi", "extra": 1}):
            with self.assertRaises(ResponsesError):
                ct.validate_arguments(ct.WEB_SCHEMA, value)
        with self.assertRaises(ResponsesError):
            ct.validate_arguments({"$ref": "https://example.org/remote-schema"}, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
