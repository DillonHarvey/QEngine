"""Responses API end-to-end CPU regressions for silent Codex turn termination."""
import json
import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
from codex_responses import install_responses
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

TOOL = {"type": "function", "name": "shell", "parameters": {"type": "object"}}
CALL = {"index": 0, "id": "call_good", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
BAD = dict(CALL, function={"name": "not_available", "arguments": "{}"})


def chunks(deltas, finish="stop", usage=None, done=True):
    async def body():
        for delta in deltas:
            yield "data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": None}]}) + "\n\n"
        if finish is not None:
            yield "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]}) + "\n\n"
        if usage is not None:
            yield "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
        if done:
            yield "data: [DONE]\n\n"
    return StreamingResponse(body(), media_type="text/event-stream")


def result(text="", calls=None, finish="stop", reasoning="hidden"):
    return {"choices": [{"message": {"role": "assistant", "content": text, "tool_calls": calls or [],
                                     "reasoning_content": reasoning}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


class CompletionTests(unittest.TestCase):
    def run_case(self, replies, streaming=True, retry=1, extra=None):
        requests = []
        async def chat(req):
            requests.append(await req.json())
            if not replies:
                raise AssertionError("unexpected generation or summary")
            return replies.pop(0)()
        app = FastAPI()
        install_responses(app, chat, "test")
        body = {"input": "do work", "stream": streaming, "tools": [TOOL],
                "reasoning": {"summary": "none"}}
        body.update(extra or {})
        with patch.dict(os.environ, {"QE_CODEX_EMPTY_RETRIES": str(retry)}), TestClient(app) as client:
            response = client.post("/v1/responses", json=body)
            if streaming:
                events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
                self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
                self.assertEqual(sum(e["type"] in ("response.completed", "response.failed", "response.incomplete") for e in events), 1)
                last = events[-1]
                if last["type"] == "response.failed":
                    self.assertEqual(client.get("/v1/responses/" + last["response"]["id"]).status_code, 404)
                return requests, events
            return requests, response

    def test_reasoning_only_recovers_to_tool(self):
        u = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
             "prompt_tokens_details": {"cached_tokens": 2}, "completion_tokens_details": {"reasoning_tokens": 4}}
        v = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13,
             "prompt_tokens_details": {"cached_tokens": 9}, "completion_tokens_details": {"reasoning_tokens": 1}}
        reqs, ev = self.run_case([lambda: chunks([{"reasoning_content": "hidden"}, {"content": " \n"}], usage=u),
                                 lambda: chunks([{"tool_calls": [CALL]}], "tool_calls", v)])
        self.assertEqual(reqs[0], reqs[1])
        self.assertEqual(ev[-1]["type"], "response.completed")
        self.assertEqual(ev[-1]["response"]["output"][0]["call_id"], "call_good")
        self.assertEqual(ev[-1]["response"]["usage"]["output_tokens"], 7)
        self.assertEqual(ev[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"], 2)
        self.assertFalse(any(e["type"] == "response.output_text.delta" for e in ev))

    def test_exhausted_empty_is_failure_not_summary(self):
        reqs, ev = self.run_case([lambda: chunks([{"reasoning_content": "hidden"}]),
                                 lambda: chunks([])], extra={"reasoning": {"summary": "auto"}})
        self.assertEqual(len(reqs), 2)
        self.assertEqual(ev[-1]["type"], "response.failed")
        self.assertEqual(ev[-1]["response"]["error"]["code"], "empty_model_response")
        self.assertEqual(ev[-1]["response"]["output"], [])

    def test_nonstream_empty_recovery(self):
        reqs, res = self.run_case([lambda: result(), lambda: result("Recovered")], streaming=False)
        self.assertEqual(len(reqs), 2)
        self.assertEqual(res.json()["output"][0]["content"][0]["text"], "Recovered")
        self.assertEqual(res.json()["usage"]["output_tokens"], 4)

    def test_nonstream_exhausted(self):
        _, res = self.run_case([lambda: result()], streaming=False, retry=0)
        self.assertEqual(res.status_code, 502)
        self.assertEqual(res.json()["error"]["code"], "empty_model_response")

    def test_invalid_call_batch_is_not_dispatched(self):
        reqs, ev = self.run_case([lambda: chunks([{"tool_calls": [CALL, dict(BAD, index=1, id="bad")]}], "tool_calls"),
                                 lambda: chunks([{"tool_calls": [CALL]}], "tool_calls")])
        self.assertEqual(len(reqs), 2)
        self.assertEqual(len([e for e in ev if e["type"] == "response.output_item.done"]), 1)
        self.assertEqual(ev[-1]["response"]["output"][0]["name"], "shell")

    def test_no_retry_after_visible_text(self):
        reqs, ev = self.run_case([lambda: chunks([{"content": "Checking..."}, {"tool_calls": [BAD]}], "tool_calls")])
        self.assertEqual(len(reqs), 1)
        self.assertEqual(ev[-1]["type"], "response.failed")
        self.assertEqual(ev[-1]["response"]["error"]["code"], "invalid_model_tool_call")
        self.assertFalse(any(e["type"] == "response.function_call_arguments.delta" for e in ev))

    def test_missing_finish_not_completed(self):
        _, ev = self.run_case([lambda: chunks([], finish=None)])
        self.assertEqual(ev[-1]["type"], "response.failed")
        self.assertEqual(ev[-1]["response"]["error"]["code"], "invalid_model_finish")

    def test_length_is_incomplete_no_partial_tool(self):
        _, ev = self.run_case([lambda: chunks([{"tool_calls": [dict(CALL, function={"name": "shell", "arguments": "{"})]}], "length")])
        self.assertEqual(ev[-1]["type"], "response.incomplete")
        self.assertEqual(ev[-1]["response"]["output"], [])
        self.assertEqual(ev[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")

    def test_normal_text_is_streamed_once(self):
        reqs, ev = self.run_case([lambda: chunks([{"content": " "}, {"content": "hello"}, {"content": " world"}])])
        self.assertEqual(len(reqs), 1)
        self.assertEqual("".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta"), " hello world")
        self.assertEqual(ev[-1]["response"]["output"][0]["content"][0]["text"], " hello world")

    def test_parser_fallback_is_not_answer(self):
        async def body():
            yield 'data: {"qe_tool_parse_error":true,"choices":[{"delta":{"content":"broken tool"}}]}\n\n'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"
        _, ev = self.run_case([lambda: StreamingResponse(body()), lambda: chunks([{"content": "Recovered"}])])
        self.assertEqual(ev[-1]["type"], "response.completed")
        self.assertEqual(ev[-1]["response"]["output"][0]["content"][0]["text"], "Recovered")

    def test_invalid_custom_payload_recovers(self):
        custom = {"type": "custom", "name": "apply_patch"}
        bad = dict(CALL, function={"name": "apply_patch", "arguments": "{}"})
        good = dict(CALL, function={"name": "apply_patch", "arguments": json.dumps({"input": "line one\nline two"})})
        _, ev = self.run_case([lambda: chunks([{"tool_calls": [bad]}], "tool_calls"),
                               lambda: chunks([{"tool_calls": [good]}], "tool_calls")], extra={"tools": [custom]})
        self.assertEqual(ev[-1]["response"]["output"][0]["input"], "line one\nline two")


if __name__ == "__main__":
    unittest.main()
