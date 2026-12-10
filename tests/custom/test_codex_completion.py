"""Responses API end-to-end CPU regressions for silent Codex turn termination."""
import json
import os
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from codex_responses import install_responses
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

TOOL = {"type": "function", "name": "shell", "parameters": {"type": "object"}}
CALL = {"index": 0, "id": "call_good", "type": "function", "function": {"name": "shell", "arguments": "{}"}}
BAD = dict(CALL, function={"name": "not_available", "arguments": "{}"})


def chunks(deltas, finish="stop", usage=None, done=True):
    if usage is None:
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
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
        self.assertEqual(reqs[0]["max_tokens"] - reqs[1]["max_tokens"], 4)
        self.assertEqual({k: v for k, v in reqs[0].items() if k != "max_tokens"},
                         {k: v for k, v in reqs[1].items() if k != "max_tokens"})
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

    def test_total_budget_prevents_retry(self):
        reqs, ev = self.run_case([lambda: chunks([{"reasoning_content": "hidden"}],
                                                 usage={"prompt_tokens": 10, "completion_tokens": 2})],
                                 extra={"max_output_tokens": 2})
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["max_tokens"], 2)
        self.assertEqual(ev[-1]["type"], "response.failed")

    def test_host_failure_guidance_preserves_response_contract(self):
        inputs = [{"type": "message", "role": "user", "content": "edit file"},
                  {"type": "function_call", "name": "shell", "call_id": "call_old", "arguments": "{}"},
                  {"type": "function_call_output", "call_id": "call_old",
                   "output": "Permission denied: private path", "success": False, "exit_code": 1}]
        for streaming in (False, True):
            with self.subTest(streaming=streaming), patch.dict(os.environ, {"QE_CODEX_ERROR_RECOVERY": "1"}):
                replies = ([lambda: chunks([{"content": "Blocked by permissions."}])] if streaming
                           else [lambda: result("Blocked by permissions.")])
                reqs, response = self.run_case(replies, streaming=streaming, extra={"input": inputs})
                self.assertEqual(len(reqs), 1)
                self.assertIn("Permission denied: private path", reqs[0]["messages"][-2]["content"])
                note = reqs[0]["messages"][-1]["content"]
                self.assertIn("permission_denied", note)
                self.assertNotIn("private path", note)
                if streaming:
                    self.assertEqual(response[-1]["type"], "response.completed")
                    self.assertFalse(any(e["type"] == "response.function_call_arguments.delta" for e in response))
                else:
                    self.assertEqual(response.json()["status"], "completed")
                    self.assertEqual(response.json()["output"][0]["content"][0]["text"], "Blocked by permissions.")

    def test_repeated_host_rejection_is_atomic_and_recovery_is_bounded(self):
        items = [{"role": "user", "content": "Read the record"}]
        for i in range(6):
            items += [{"type": "function_call", "name": "shell", "call_id": "old_" + str(i),
                       "arguments": "{}"},
                      {"type": "function_call_output", "call_id": "old_" + str(i),
                       "output": "Rejected: invalid record receipt.", "success": False}]
        for streaming in (False, True):
            with self.subTest(streaming=streaming), patch.dict(os.environ, QE_CODEX_HOST_REJECTION_GUARD="1"):
                bad = (lambda: chunks([{"tool_calls": [CALL]}], "tool_calls")) if streaming else (
                    lambda: result(calls=[CALL], finish="tool_calls"))
                good = (lambda: chunks([{"content": "The record was rejected."}])) if streaming else (
                    lambda: result("The record was rejected."))
                requests, response = self.run_case([bad, good], streaming=streaming, extra={"input": items})
                self.assertEqual(len(requests), 2)
                self.assertIn("host-rejection recovery", json.dumps(requests[0]["messages"]))
                self.assertIn("No new call", json.dumps(requests[1]["messages"]))
                output = response[-1]["response"]["output"] if streaming else response.json()["output"]
                self.assertFalse(any(item.get("call_id") for item in output))
                requests, response = self.run_case([bad, bad], streaming=streaming, extra={"input": items})
                self.assertEqual(len(requests), 2)
                error = response[-1]["response"]["error"] if streaming else response.json()["error"]
                self.assertEqual(error["code"], "stalled_tool_workflow")
                if streaming:
                    self.assertFalse(any(e["type"] == "response.function_call_arguments.delta" for e in response))
                else:
                    self.assertEqual(response.status_code, 502)

    def test_length_is_incomplete_no_partial_tool(self):
        _, ev = self.run_case([lambda: chunks([{"tool_calls": [dict(CALL, function={"name": "shell", "arguments": "{"})]}], "length")])
        self.assertEqual(ev[-1]["type"], "response.incomplete")
        self.assertEqual(ev[-1]["response"]["output"], [])
        self.assertEqual(ev[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")

    def test_native_guard_retries_only_before_visible_output_and_shares_budgets(self):
        u = {"prompt_tokens": 10, "completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 5},
             "qe_generation": {"stop_reason": "prose_repetition", "thinking_budget": 8,
                               "output_limit": 20, "context_room": 100}}
        reqs, ev = self.run_case([lambda: chunks([{"reasoning_content": "loop"}], "length", u),
                                 lambda: chunks([{"tool_calls": [CALL]}], "tool_calls")],
                                 extra={"max_output_tokens": 20})
        self.assertEqual([r["max_tokens"] for r in reqs], [20, 13])
        self.assertEqual(reqs[1]["thinking_budget"], 3)
        self.assertEqual(ev[-1]["type"], "response.completed")
        self.assertEqual(ev[-1]["response"]["usage"]["output_tokens"], 9)
        reqs, ev = self.run_case([lambda: chunks([{"content": "Visible partial answer"}], "length", u)])
        self.assertEqual(len(reqs), 1)
        self.assertEqual(ev[-1]["response"]["error"]["code"], "generation_interrupted")
        self.assertEqual(ev[-1]["response"]["output"][0]["status"], "incomplete")

    def test_native_context_stop_is_not_client_output_exhaustion(self):
        u = {"prompt_tokens": 10, "completion_tokens": 2,
             "qe_generation": {"stop_reason": "context_limit", "context_room": 2, "output_limit": 2}}
        reqs, ev = self.run_case([lambda: chunks([], "length", u)])
        self.assertEqual(len(reqs), 1)
        self.assertEqual(ev[-1]["type"], "response.failed")
        self.assertEqual(ev[-1]["response"]["error"]["code"], "context_length_exceeded")
        def nonstream():
            r = result(finish="length")
            r["usage"] = u
            return r
        reqs, reply = self.run_case([nonstream], streaming=False)
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reply.status_code, 400)
        self.assertEqual(reply.json()["error"]["code"], "context_length_exceeded")

    def test_native_output_limit_remains_standard_incomplete(self):
        u = {"prompt_tokens": 10, "completion_tokens": 2,
             "qe_generation": {"stop_reason": "max_output_tokens", "context_room": 100, "output_limit": 2}}
        reqs, ev = self.run_case([lambda: chunks([{"tool_calls": [CALL]}], "length", u)],
                                 extra={"max_output_tokens": 2})
        self.assertEqual(len(reqs), 1)
        self.assertEqual(ev[-1]["type"], "response.incomplete")
        self.assertEqual(ev[-1]["response"]["output"], [])
        self.assertEqual(ev[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")

    def test_normal_text_is_streamed_once(self):
        reqs, ev = self.run_case([lambda: chunks([{"content": " "}, {"content": "hello"}, {"content": " world"}])])
        self.assertEqual(len(reqs), 1)
        self.assertEqual("".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta"), " hello world")
        self.assertEqual(ev[-1]["response"]["output"][0]["content"][0]["text"], " hello world")

    def test_message_phase_for_tool_and_final_turns(self):
        for streaming in (False, True):
            for calls, finish, expected in (([CALL], "tool_calls", "commentary"),
                                            ([], "stop", "final_answer"),
                                            ([], "length", None)):
                with self.subTest(streaming=streaming, finish=finish):
                    if streaming:
                        deltas = [{"content": "Checking the configuration."}]
                        if calls:
                            deltas.append({"tool_calls": calls})
                        replies = [lambda: chunks(deltas, finish)]
                    else:
                        replies = [lambda: result("Checking the configuration.", calls, finish)]
                    _, response = self.run_case(replies, streaming=streaming)
                    output = response[-1]["response"]["output"] if streaming else response.json()["output"]
                    self.assertEqual(output[0].get("phase"), expected)
                    if streaming:
                        done = next(e for e in response if e["type"] == "response.output_item.done")
                        self.assertEqual(done["item"].get("phase"), expected)

    def test_commentary_replay_combines_with_tool_calls(self):
        from codex_responses import translate
        items = [
            {"role": "user", "content": "edit one file"},
            {"type": "message", "role": "assistant", "phase": "commentary",
             "content": [{"type": "output_text", "text": "Reading the config."}]},
            {"type": "function_call", "name": "shell", "call_id": "call_1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "result"},
            {"type": "message", "role": "assistant", "phase": "final_answer", "content": "Done"},
            {"role": "user", "phase": "commentary", "content": "next task"},
        ]
        out, _ = translate({"input": items, "tools": [TOOL]})
        self.assertEqual([m["role"] for m in out["messages"]],
                         ["user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(out["messages"][1]["phase"], "commentary")
        self.assertEqual(out["messages"][1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(out["messages"][3]["phase"], "final_answer")
        self.assertNotIn("phase", out["messages"][4])

    def test_distinct_tool_calls_with_repeated_progress_receive_soft_guidance(self):
        from codex_guard import repeated_progress_note
        messages = [{"role": "user", "content": "Edit one configuration setting"}]
        prefix = "I need to investigate this further. Let me check the details. "
        for i in range(3):
            messages.extend([
                {"role": "assistant", "phase": "commentary", "content": prefix + str(i),
                 "tool_calls": [{"id": f"c{i}", "function": {"name": "shell", "arguments": str(i)}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": f"distinct result {i}"},
            ])
        snapshot = json.dumps(messages)
        self.assertIsNone(repeated_progress_note(messages[:5]))
        self.assertIn("materially different action", repeated_progress_note(messages))
        self.assertEqual(json.dumps(messages), snapshot)
        self.assertIsNone(repeated_progress_note(messages + [{"role": "user", "content": "new task"}]))
        with patch.dict(os.environ, {"QE_CODEX_PROGRESS_GUIDANCE": "0"}):
            self.assertIsNone(repeated_progress_note(messages))

    def test_progress_guidance_is_only_in_generation_payload(self):
        items = [{"role": "user", "content": "Edit one configuration setting"}]
        for i in range(3):
            items.extend([
                {"role": "assistant", "phase": "commentary",
                 "content": "I need to investigate this further. Let me check the details."},
                {"type": "function_call", "name": "shell", "call_id": f"old_{i}", "arguments": "{}"},
                {"type": "function_call_output", "call_id": f"old_{i}", "output": f"result {i}"},
            ])
        reqs, res = self.run_case([lambda: result("Updated and verified.")], streaming=False,
                                  extra={"input": items})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(reqs[0]["messages"][-1]["role"], "developer")
        self.assertIn("workflow guidance", reqs[0]["messages"][-1]["content"])
        self.assertEqual(res.json()["output"][0]["phase"], "final_answer")

    def test_nonstream_malformed_backend_is_explicit_failure(self):
        cases = ({}, {"choices": []}, {"choices": [{"message": {"content": []}}]},
                 {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": "bad"}})
        for value in cases:
            with self.subTest(value=value):
                _, response = self.run_case([lambda: value], streaming=False)
                self.assertEqual(response.status_code, 502)
                self.assertIn(response.json()["error"]["code"],
                              ("invalid_model_response", "invalid_model_usage"))

    def test_interrupted_stream_closes_visible_item_without_final_phase(self):
        _, events = self.run_case([lambda: chunks([{"content": "Partial text"}], done=False)])
        terminal = events[-1]
        self.assertEqual(terminal["type"], "response.failed")
        self.assertEqual(terminal["response"]["error"]["code"], "interrupted_model_stream")
        item = terminal["response"]["output"][0]
        self.assertEqual(item["status"], "incomplete")
        self.assertNotIn("phase", item)
        self.assertEqual(item["content"][0]["text"], "Partial text")
        self.assertEqual(terminal["response"]["usage"]["output_tokens"], 2)
        self.assertEqual([e["type"] for e in events[-4:]],
                         ["response.output_text.done", "response.content_part.done",
                          "response.output_item.done", "response.failed"])
        self.assertEqual(events[-2]["item"], item)

    def test_malformed_or_extra_stream_frames_never_dispatch_tools(self):
        frames = [
            ["data: [DONE]\n\n", "data: [DONE]\n\n"],
            ['data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
             'data: {"choices":[{"delta":{"content":"late"}}]}\n\n', "data: [DONE]\n\n"],
            ['data: {"choices":[{"index":1,"delta":{"content":"invalid"}}]}\n\n',
             "data: [DONE]\n\n"],
            ['data: {"choices":[{"delta":{"tool_calls":"invalid"}}]}\n\n',
             "data: [DONE]\n\n"],
        ]
        for values in frames:
            with self.subTest(values=values):
                async def body():
                    for value in values:
                        yield value
                _, events = self.run_case([lambda: StreamingResponse(body(), media_type="text/event-stream")])
                self.assertEqual(events[-1]["type"], "response.failed")
                self.assertEqual(events[-1]["response"]["error"]["code"], "invalid_model_stream")
                self.assertFalse(any(e["type"] == "response.function_call_arguments.delta" for e in events))

    def test_explicit_phase_preserved_with_tools(self):
        for streaming in (False, True):
            for phase in ("commentary", "partial_answer"):
                with self.subTest(streaming=streaming, phase=phase):
                    def backend():
                        if streaming:
                            return chunks([{"phase": phase, "content": "Evidence obtained."},
                                           {"tool_calls": [CALL]}], "tool_calls")
                        value = result("Evidence obtained.", [CALL], "tool_calls")
                        value["choices"][0]["message"]["phase"] = phase
                        return value
                    _, response = self.run_case([backend], streaming=streaming)
                    out = response[-1]["response"]["output"] if streaming else response.json()["output"]
                    self.assertEqual(out[0]["phase"], phase)
                    self.assertEqual(out[1]["call_id"], "call_good")
                    if streaming:
                        first = next(e["item"] for e in response if e["type"] == "response.output_item.added")
                        self.assertEqual(first["phase"], phase)

    def test_nonfinal_text_only_retries_before_dispatch(self):
        for streaming in (False, True):
            for phase in ("commentary", "partial_answer"):
                with self.subTest(streaming=streaming, phase=phase):
                    def backend():
                        if streaming:
                            return chunks([{"content": "Investigating.", "phase": phase}])
                        value = result("Investigating.")
                        value["choices"][0]["message"]["phase"] = phase
                        return value
                    def good():
                        return chunks([{"tool_calls": [CALL]}], "tool_calls") if streaming else result(calls=[CALL], finish="tool_calls")
                    requests, response = self.run_case([backend, good], streaming=streaming)
                    self.assertEqual(len(requests), 2)
                    self.assertIn("valid continuation", requests[-1]["messages"][-1]["content"])
                    out = response[-1]["response"]["output"] if streaming else response.json()["output"]
                    self.assertEqual(out[0]["call_id"], "call_good")

    def test_final_phase_with_tool_is_rejected_atomically(self):
        for streaming in (False, True):
            def backend():
                if streaming:
                    return chunks([{"phase": "final_answer", "tool_calls": [CALL]}], "tool_calls")
                value = result(calls=[CALL], finish="tool_calls")
                value["choices"][0]["message"]["phase"] = "final_answer"
                return value
            _, response = self.run_case([backend], streaming=streaming, retry=0)
            if streaming:
                self.assertEqual(response[-1]["type"], "response.failed")
                self.assertEqual(response[-1]["response"]["error"]["code"], "conflicting_model_phase")
                self.assertFalse(any(e["type"] == "response.function_call_arguments.delta" for e in response))
            else:
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["code"], "conflicting_model_phase")

    def test_stream_phase_cannot_change(self):
        _, events = self.run_case([lambda: chunks([{"phase": "commentary", "content": "Progress."},
                                                   {"phase": "final_answer", "content": "Done."}])])
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(events[-1]["response"]["error"]["code"], "invalid_model_phase")

    def test_legacy_repeated_progress_is_not_final_answer(self):
        phrase = "I need to investigate this further. Let me check the details."
        items = [{"role": "user", "content": "Edit a file"},
                 {"role": "assistant", "phase": "commentary", "content": phrase},
                 {"type": "function_call", "name": "shell", "call_id": "old", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "old", "output": "file contents"}]
        for streaming in (False, True):
            def backend():
                return chunks([{"content": phrase[:18]}, {"content": phrase[18:]}]) if streaming else result(phrase)
            def good():
                return chunks([{"content": "The file was updated."}]) if streaming else result("The file was updated.")
            requests, response = self.run_case([backend, good], streaming=streaming, extra={"input": items})
            self.assertEqual(len(requests), 2)
            out = response[-1]["response"]["output"] if streaming else response.json()["output"]
            self.assertEqual(out[0]["content"][0]["text"], "The file was updated.")
        # First occurrence must also recover, without any previous caption.
        requests, events = self.run_case([lambda: chunks([{"content": phrase}]),
                                          lambda: chunks([{"content": "Verified."}])])
        self.assertEqual(len(requests), 2)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(events[-1]["response"]["output"][0]["content"][0]["text"], "Verified.")
        requests, events = self.run_case([lambda: chunks([{"content": phrase}])],
                                         extra={"tools": [], "input": "Repeat exactly: " + phrase})
        self.assertEqual(len(requests), 1)
        self.assertEqual(events[-1]["response"]["output"][0]["content"][0]["text"], phrase)

    def test_usage_total_and_nullable_details(self):
        _, events = self.run_case([lambda: chunks([{"content": "ok"}], usage={
            "prompt_tokens": 10, "completion_tokens": 2,
            "prompt_tokens_details": None, "completion_tokens_details": None})])
        usage = events[-1]["response"]["usage"]
        self.assertEqual(usage["total_tokens"], 12)
        self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(usage["output_tokens_details"]["reasoning_tokens"], 0)

    def test_malformed_model_tool_envelopes_never_escape_as_http_500(self):
        tool = {"type": "custom", "name": "exec", "description":
                "Run JavaScript with ALL_TOOLS."}
        for bad in (None, {}, {"id": "bad", "function": None},
                    {"id": "bad", "function": {"name": [], "arguments": "{}"}},
                    {"id": "bad", "function": {"name": "exec", "arguments": {}}},
                    {"id": "bad", "type": "custom", "function": {"name": "exec", "arguments": "{}"}}):
            with self.subTest(bad=bad):
                _, response = self.run_case([lambda: result(calls=[bad], finish="tool_calls")],
                                             streaming=False, retry=0, extra={"tools": [tool]})
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["code"], "invalid_model_tool_call")

    def test_invalid_request_options_rejected_before_generation(self):
        async def chat(req):
            raise AssertionError("Malformed request reached model")
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            for bad in ({"reasoning": "invalid"}, {"reasoning": {"summary": []}},
                        {"store": "false"}, {"stream": 1}, {"metadata": []},
                        {"instructions": {}}, {"parallel_tool_calls": None}):
                with self.subTest(bad=bad):
                    body = {"input": "edit a file", **bad}
                    for route in ("/v1/responses", "/v1/responses/compact"):
                        response = client.post(route, json=body)
                        self.assertEqual(response.status_code, 400)
                        self.assertEqual(response.json()["error"]["type"], "invalid_request_error")

    def test_parser_fallback_is_not_answer(self):
        async def body():
            yield 'data: {"qe_tool_parse_error":true,"choices":[{"delta":{"content":"broken tool"}}]}\n\n'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            yield 'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
            yield "data: [DONE]\n\n"
        _, ev = self.run_case([lambda: StreamingResponse(body()), lambda: chunks([{"content": "Recovered"}])])
        self.assertEqual(ev[-1]["type"], "response.completed")
        self.assertEqual(ev[-1]["response"]["output"][0]["content"][0]["text"], "Recovered")

    def test_code_mode_shell_bridge_stream_and_nonstream(self):
        description = ("Run JavaScript code. Discover with ALL_TOOLS.\n\n"
                       "### " + chr(96) + "exec_command" + chr(96) + "\nRun a shell command.\n\n"
                       "exec tool declaration:\n```ts\ndeclare const tools: { exec_command(args: "
                       "{ cmd: string; workdir?: string; max_output_tokens?: number }): Promise<string>; };\n```")
        tool = {"type": "custom", "name": "exec", "description": description}
        command = 'Get-CimInstance Win32_Processor | Select-Object Name; "café"'
        for name, streaming in (("exec_command", True), ("exec", True), ("exec_command", False)):
            with self.subTest(name=name, streaming=streaming):
                call = dict(CALL, function={"name": name, "arguments": json.dumps({"cmd": command, "workdir": r"C:\Users\Dillon\Desktop"})})
                replies = [lambda: chunks([{"tool_calls": [call]}], "tool_calls")] if streaming else [lambda: result(calls=[call], finish="tool_calls")]
                reqs, res = self.run_case(replies, streaming=streaming, extra={"tools": [tool]})
                self.assertEqual(len(reqs), 1)
                self.assertEqual([t["function"]["name"] for t in reqs[0]["tools"]], ["exec"])
                self.assertEqual(reqs[0]["tools"][0]["function"]["parameters"]["required"], ["input"])
                output = res[-1]["response"]["output"] if streaming else res.json()["output"]
                item = output[0]
                self.assertEqual(item["type"], "custom_tool_call")
                self.assertEqual(item["name"], "exec")
                self.assertEqual(item["call_id"], "call_good")
                source = item["input"]
                self.assertTrue(source.startswith("text(await tools.exec_command("))
                self.assertEqual(json.loads(source[len("text(await tools.exec_command("):-3]),
                                 {"cmd": command, "workdir": r"C:\Users\Dillon\Desktop"})

    def test_code_mode_example_does_not_grant_shell_access_and_retry_corrects(self):
        tool = {"type": "custom", "name": "exec", "description":
                "Run JavaScript code with ALL_TOOLS. Example await tools.exec_command(...)."}
        bad = dict(CALL, function={"name": "exec_command", "arguments": '{"cmd":"Get-ComputerInfo"}'})
        good = dict(CALL, function={"name": "exec", "arguments": '{"input":"text(ALL_TOOLS)"}'})
        reqs, ev = self.run_case([lambda: chunks([{"content": "Checking..."}, {"tool_calls": [bad]}], "tool_calls"),
                                 lambda: chunks([{"content": "Inspecting tools."}, {"tool_calls": [good]}], "tool_calls")],
                                 extra={"tools": [tool]})
        self.assertEqual(len(reqs), 2)
        self.assertEqual([t["function"]["name"] for t in reqs[0]["tools"]], ["exec"])
        self.assertEqual(reqs[1]["messages"][:-1], reqs[0]["messages"])
        self.assertEqual(reqs[1]["messages"][-1]["role"], "developer")
        self.assertIn("previous generation was rejected", reqs[1]["messages"][-1]["content"])
        self.assertEqual(ev[-1]["type"], "response.completed")
        self.assertEqual("".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta"), "Inspecting tools.")
        self.assertEqual(ev[-1]["response"]["output"][-1]["input"], "text(ALL_TOOLS)")

    def test_code_mode_shell_bridge_rejects_ambiguous_input(self):
        tool = {"type": "custom", "name": "exec", "description":
                "Run JavaScript with ALL_TOOLS.\n### " + chr(96) + "exec_command" + chr(96) +
                "\ndeclare const tools: { exec_command(args: {cmd: string}): Promise<string>; };"}
        bad = dict(CALL, function={"name": "exec", "arguments": '{"input":"text(1)","cmd":"Get-ComputerInfo"}'})
        _, ev = self.run_case([lambda: chunks([{"tool_calls": [bad]}], "tool_calls")],
                              retry=0, extra={"tools": [tool]})
        self.assertEqual(ev[-1]["type"], "response.failed")
        self.assertFalse(any(e["type"] == "response.custom_tool_call_input.delta" for e in ev))

    def test_invalid_custom_payload_recovers(self):
        custom = {"type": "custom", "name": "apply_patch"}
        bad = dict(CALL, function={"name": "apply_patch", "arguments": "{}"})
        good = dict(CALL, function={"name": "apply_patch", "arguments": json.dumps({"input": "line one\nline two"})})
        _, ev = self.run_case([lambda: chunks([{"tool_calls": [bad]}], "tool_calls"),
                               lambda: chunks([{"tool_calls": [good]}], "tool_calls")], extra={"tools": [custom]})
        self.assertEqual(ev[-1]["response"]["output"][0]["input"], "line one\nline two")


if __name__ == "__main__":
    unittest.main()
