"""Independent CPU regressions for low-information Codex progress."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_commentary import (MAX_CHARS, POLICY, active, candidate, is_generic,
                              prune_replay, policy_messages)
from codex_responses import install_responses
from codex_completion import TurnError, resolve_message_phase
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_codex_completion import chunks, result, TOOL, CALL

PHRASE = "I need to investigate this further."
VARIANTS = (PHRASE, "I need to investigate this further",
            "I NEED TO INVESTIGATE THIS FURTHER!",
            "I’ll look into this further.",
            "Let me check the details...",
            PHRASE + " Let me check the details.",
            "Investigating further.", "We should investigate further.")
MEANINGFUL = (PHRASE + " The parser fails on missing IDs.",
              "I need to investigate this further because the test failed.",
              "Checking the configuration.", "Found the incorrect setting.",
              '"' + PHRASE + '"', "The log contains: " + PHRASE,
              "print('I need to investigate this further.')",
              "I need to investigate this further?")


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, QE_CODEX_COMMENTARY_GUARD="1",
                         QE_CODEX_PROGRESS_GUIDANCE="1")
        env.start()
        self.addCleanup(env.stop)

    def test_variants_and_every_stream_prefix(self):
        for phrase in VARIANTS:
            with self.subTest(phrase=phrase):
                self.assertTrue(is_generic(phrase))
                for i in range(1, len(phrase) + 1):
                    if phrase[:i].strip():
                        self.assertTrue(candidate(phrase[:i]), (phrase, i))
        for phrase in MEANINGFUL:
            self.assertFalse(is_generic(phrase), phrase)
        self.assertFalse(is_generic(" " * MAX_CHARS + PHRASE))
        self.assertFalse(is_generic([{"type": "text", "text": PHRASE,
                                      "annotations": [{"type": "citation"}]}]))
        self.assertFalse(is_generic([{"type": "image", "text": PHRASE}]))
        self.assertTrue(is_generic([{"type": "output_text", "text": PHRASE}]))

    def test_scope_and_literal_output(self):
        body = {"tools": [TOOL], "messages": [{"role": "user", "content": "Fix the file"}]}
        self.assertTrue(active(body))
        for choice in ({"tools": []}, {"tool_choice": "none"}):
            self.assertFalse(active(dict(body, **choice)))
        for request in ("Repeat exactly: " + PHRASE, "Print " + PHRASE,
                        "Transcribe the supplied text verbatim."):
            self.assertFalse(active(dict(body, messages=[{"role": "user", "content": request}])))
        for flag in ("QE_CODEX_COMMENTARY_GUARD", "QE_CODEX_PROGRESS_GUIDANCE"):
            with patch.dict(os.environ, {flag: "0"}):
                self.assertFalse(active(body))

    def test_phase_authority_and_incomplete(self):
        for phase in (None, "commentary", "final_answer"):
            with self.assertRaises(TurnError) as error:
                resolve_message_phase(PHRASE, [], "stop", phase, True)
            self.assertEqual(error.exception.code, "nonterminal_model_response")
        self.assertEqual(resolve_message_phase(PHRASE, [], "stop", None, False), "final_answer")
        self.assertEqual(resolve_message_phase(PHRASE, [CALL], "tool_calls", None, True), "commentary")
        self.assertEqual(resolve_message_phase(PHRASE, [CALL], "tool_calls", "partial_answer", True), "partial_answer")
        self.assertIsNone(resolve_message_phase(PHRASE, [], "length", None, True))

    def test_replay_only_cleans_tool_preambles(self):
        messages = [
            {"role": "user", "content": PHRASE},
            {"role": "assistant", "content": PHRASE, "phase": "commentary",
             "tool_calls": [CALL], "reasoning_content": "specific evidence"},
            {"role": "tool", "content": PHRASE, "tool_call_id": CALL["id"]},
            {"role": "assistant", "content": "Let me check the details."},
            {"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "assistant", "phase": "partial_answer", "content": PHRASE, "tool_calls": [CALL]},
            {"role": "assistant", "phase": "final_answer", "content": PHRASE},
            {"role": "assistant", "phase": "commentary", "content": MEANINGFUL[0], "tool_calls": [CALL]},
        ]
        snapshot = copy.deepcopy(messages)
        rendered, count, chars = prune_replay(messages)
        self.assertEqual(messages, snapshot)
        self.assertEqual(count, 2)
        self.assertEqual(chars, len(PHRASE) + len("Let me check the details."))
        self.assertIsNone(rendered[1]["content"])
        self.assertEqual(rendered[1]["tool_calls"], [CALL])
        self.assertEqual(rendered[1]["reasoning_content"], "specific evidence")
        self.assertEqual(rendered[2], messages[2])
        self.assertEqual(rendered[3:], messages[4:])
        self.assertEqual(prune_replay(rendered), (rendered, 0, 0))

    def test_policy_is_stable_and_nonmutating(self):
        history = [{"role": "system", "content": "Original"}, {"role": "user", "content": "Fix it"}]
        rendered = policy_messages(history)
        self.assertEqual(rendered[0]["content"], "Original\n\n" + POLICY)
        self.assertEqual(history[0]["content"], "Original")
        self.assertEqual(policy_messages(rendered), rendered)
        self.assertEqual(policy_messages(history + [history[-1]])[:-1], rendered)


class TransportTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, QE_CODEX_COMMENTARY_GUARD="1",
                         QE_CODEX_PROGRESS_GUIDANCE="1", QE_CODEX_EMPTY_RETRIES="1",
                         QE_CODEX_WEBSOCKETS="1")
        env.start()
        self.addCleanup(env.stop)

    def app(self, replies):
        seen = []
        async def chat(req):
            seen.append(await req.json())
            self.assertTrue(replies, "unexpected inference")
            return replies.pop(0)()
        app = FastAPI()
        install_responses(app, chat, "test")
        return TestClient(app), seen

    def request(self, replies, streaming, **extra):
        client, seen = self.app(replies)
        body = dict(input="Fix the file", tools=[TOOL], stream=streaming,
                    reasoning={"summary": "none"}, store=False)
        body.update(extra)
        with client:
            r = client.post("/v1/responses", json=body)
            stats = client.get("/v1/codex/diagnostics").json()
        if streaming:
            events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
            self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
            self.assertEqual(sum(e["type"] in ("response.completed", "response.failed", "response.incomplete") for e in events), 1)
            return events[-1]["response"], events, stats, seen
        return r.json(), [], stats, seen

    @staticmethod
    def reply(streaming, phrase, calls=None, finish="stop", phase=None):
        calls = calls or []
        def make():
            if streaming:
                frames = [{"content": c} for c in phrase]
                if phase:
                    frames.insert(0, {"phase": phase})
                if calls:
                    frames.append({"tool_calls": calls})
                return chunks(frames, finish)
            r = result(phrase, calls, finish)
            if phase:
                r["choices"][0]["message"]["phase"] = phase
            return r
        return make

    def test_first_announcement_retries_before_any_visible_delta(self):
        for streaming in (False, True):
            for phase in (None, "final_answer"):
                with self.subTest(streaming=streaming, phase=phase):
                    r, events, stats, seen = self.request(
                        [self.reply(streaming, PHRASE, phase=phase),
                         self.reply(streaming, "Fixed and verified.")], streaming)
                    self.assertEqual(r["status"], "completed")
                    self.assertEqual(r["output"][0]["content"][0]["text"], "Fixed and verified.")
                    self.assertEqual(len(seen), 2)
                    self.assertIn("valid continuation", seen[-1]["messages"][-1]["content"])
                    self.assertEqual(stats["generic_terminal_rejected"], 1)
                    self.assertEqual(stats["nonterminal_response_retries"], 1)
                    self.assertNotIn(PHRASE, json.dumps(events))

    def test_exhaustion_fails_instead_of_fake_completion(self):
        for streaming in (False, True):
            r, events, stats, seen = self.request(
                [self.reply(streaming, PHRASE), self.reply(streaming, VARIANTS[4])], streaming)
            self.assertEqual(r["error"]["code"], "nonterminal_model_response")
            if streaming:
                self.assertEqual(r["status"], "failed")
                self.assertEqual(r["output"], [])
                self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))
            self.assertEqual(len(seen), 2)
            self.assertEqual(stats["generic_terminal_rejected"], 2)

    def test_valid_calls_survive_suppression_in_both_transports(self):
        for streaming in (False, True):
            for phase in (None, "commentary"):
                r, events, stats, seen = self.request(
                    [self.reply(streaming, PHRASE, [CALL], "tool_calls", phase)], streaming)
                self.assertEqual(r["status"], "completed")
                self.assertEqual([i["type"] for i in r["output"]], ["function_call"])
                self.assertEqual(r["output"][0]["call_id"], CALL["id"])
                self.assertEqual(len(seen), 1)
                self.assertEqual(stats["generic_commentary_suppressed"], 1)
                self.assertEqual(stats["generic_commentary_chars"], len(PHRASE))
                self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))
                self.assertNotIn(PHRASE, json.dumps(r))

    def test_useful_commentary_and_explicit_partial_answer_survive(self):
        for streaming in (False, True):
            for phrase, phase in ((MEANINGFUL[0], None), (PHRASE, "partial_answer")):
                r, events, stats, _ = self.request(
                    [self.reply(streaming, phrase, [CALL], "tool_calls", phase)], streaming)
                self.assertEqual(r["output"][0]["content"][0]["text"], phrase)
                self.assertEqual(r["output"][0]["phase"], phase or "commentary")
                self.assertEqual(r["output"][1]["call_id"], CALL["id"])
                self.assertEqual(stats["generic_commentary_suppressed"], 0)

    def test_literal_quotes_no_tools_and_rollback(self):
        for options in ({"input": "Repeat exactly: " + PHRASE}, {"tools": []}, {"tool_choice": "none"}):
            r, _, _, seen = self.request([self.reply(True, PHRASE)], True, **options)
            self.assertEqual(r["output"][0]["content"][0]["text"], PHRASE)
            self.assertEqual(len(seen), 1)
        r, _, _, _ = self.request([self.reply(True, MEANINGFUL[3])], True)
        self.assertEqual(r["output"][0]["content"][0]["text"], MEANINGFUL[3])
        with patch.dict(os.environ, QE_CODEX_COMMENTARY_GUARD="0"):
            r, _, stats, _ = self.request([self.reply(True, PHRASE)], True)
            self.assertEqual(r["output"][0]["content"][0]["text"], PHRASE)
            self.assertEqual(stats["generic_terminal_rejected"], 0)

    def test_incomplete_stays_incomplete(self):
        r, events, stats, _ = self.request([self.reply(True, PHRASE, finish="length")], True)
        self.assertEqual(r["status"], "incomplete")
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertEqual(r["output"], [])
        self.assertEqual(stats["generic_commentary_suppressed"], 1)

    def test_old_wire_preamble_removed_only_from_model_view(self):
        items = [{"role": "user", "content": "Fix the file"},
                 {"role": "assistant", "phase": "commentary", "content": PHRASE},
                 {"type": "function_call", "name": "shell", "call_id": "old", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "old", "output": "value=42"}]
        snapshot = copy.deepcopy(items)
        r, _, stats, seen = self.request(
            [self.reply(False, "Verified.")], False, input=items)
        self.assertEqual(items, snapshot)
        self.assertEqual(r["status"], "completed")
        self.assertEqual(stats["generic_replay_omitted"], 1)
        self.assertEqual(stats["generic_replay_chars"], len(PHRASE))
        self.assertNotIn(PHRASE, json.dumps(seen[0]["messages"]))
        self.assertIn("value=42", json.dumps(seen[0]["messages"]))
        self.assertIn("old", json.dumps(seen[0]["messages"]))

    def test_generic_auxiliary_summary_is_not_published(self):
        r, _, stats, seen = self.request(
            [lambda: result("Verified.", reasoning="private evidence"),
             lambda: result(PHRASE, reasoning="")],
            False, reasoning={"summary": "concise"})
        self.assertEqual(r["status"], "completed")
        self.assertEqual([item["type"] for item in r["output"]], ["message"])
        self.assertEqual(stats["generic_summary_suppressed"], 1)
        self.assertEqual(len(seen), 2)

    def test_native_code_mode_keeps_raw_javascript_byte_for_byte(self):
        tool = {"type": "custom", "name": "exec",
                "description": "Run JavaScript code. Discover with ALL_TOOLS."}
        source = 'text("fixture café\\n");'
        call = dict(CALL, function={"name": "exec", "arguments": json.dumps({"input": source})})
        for streaming in (False, True):
            r, events, stats, seen = self.request(
                [self.reply(streaming, PHRASE), self.reply(streaming, PHRASE, [call], "tool_calls")],
                streaming, tools=[tool])
            self.assertEqual(r["status"], "completed")
            self.assertEqual(len(r["output"]), 1)
            self.assertEqual(r["output"][0]["type"], "custom_tool_call")
            self.assertEqual(r["output"][0]["call_id"], call["id"])
            self.assertEqual(r["output"][0]["input"], source)
            self.assertNotIn(PHRASE, json.dumps(events))
            self.assertEqual(stats["generic_terminal_rejected"], 1)
            self.assertEqual(stats["generic_commentary_suppressed"], 1)
            self.assertEqual(len(seen), 2)

    def test_suppressed_history_still_detects_repetition_without_replaying_text(self):
        tool = {"type": "function", "name": "exec_command", "parameters": {
            "type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}
        calls = [dict(CALL, id="call_read_" + str(i), function={
            "name": "exec_command", "arguments": json.dumps({"cmd": "cat file%d.txt" % i})})
                 for i in range(3)]
        client, seen = self.app([self.reply(False, PHRASE, [call], "tool_calls") for call in calls]
                                + [self.reply(False, "Read and verified all three files.")])
        body = {"input": "Inspect all three files", "tools": [tool],
                "store": True, "reasoning": {"summary": "none"}}
        with client:
            for i, call in enumerate(calls):
                r = client.post("/v1/responses", json=body)
                self.assertEqual(r.status_code, 200, r.text)
                output = r.json()
                self.assertEqual([x["type"] for x in output["output"]], ["function_call"])
                self.assertNotIn(PHRASE, json.dumps(output))
                self.assertNotIn("_qe_codex_generic_commentary", json.dumps(output))
                body["previous_response_id"] = output["id"]
                body["input"] = [{"type": "function_call_output", "call_id": call["id"],
                                  "output": "different file evidence " + str(i)}]
            final = client.post("/v1/responses", json=body)
            self.assertEqual(final.status_code, 200, final.text)
            self.assertEqual(final.json()["output"][0]["phase"], "final_answer")
            stats = client.get("/v1/codex/diagnostics").json()
        self.assertEqual(stats["generic_commentary_suppressed"], 3)
        self.assertEqual(stats["repetition_commentary"], 1)
        self.assertIn("generic progress narration", seen[-1]["messages"][-1]["content"])
        self.assertNotIn(PHRASE, json.dumps(seen[-1]["messages"]))
        self.assertNotIn("_qe_codex_generic_commentary", json.dumps(seen[-1]["messages"]))

    def test_websocket_retries_and_tool_continuation(self):
        client, seen = self.app([self.reply(True, PHRASE),
                                 self.reply(True, PHRASE, [CALL], "tool_calls"),
                                 self.reply(True, "Verified the file.")])
        with client:
            with client.websocket_connect("/v1/responses") as ws:
                def finish():
                    events = []
                    while True:
                        item = ws.receive_json()
                        events.append(item)
                        if item["type"] in ("response.completed", "response.failed", "response.incomplete", "error"):
                            return events
                ws.send_json(dict(type="response.create", model="test", input="Fix the file",
                                  tools=[TOOL], store=False, reasoning={"summary": "none"}))
                first = finish()
                self.assertEqual(first[-1]["type"], "response.completed")
                self.assertEqual([i["type"] for i in first[-1]["response"]["output"]], ["function_call"])
                self.assertNotIn(PHRASE, json.dumps(first))
                ws.send_json(dict(type="response.create", model="test", store=False,
                                  previous_response_id=first[-1]["response"]["id"],
                                  input=[{"type": "function_call_output", "call_id": CALL["id"], "output": "read result"}],
                                  tools=[TOOL], reasoning={"summary": "none"}))
                final = finish()
                self.assertEqual(final[-1]["type"], "response.completed")
                self.assertEqual(final[-1]["response"]["output"][0]["phase"], "final_answer")
            stats = client.get("/v1/codex/diagnostics").json()
        self.assertEqual(len(seen), 3)
        self.assertNotIn(PHRASE, json.dumps(seen[-1]["messages"]))
        self.assertIn("read result", json.dumps(seen[-1]["messages"]))
        self.assertEqual(stats["generic_terminal_rejected"], 1)
        self.assertEqual(stats["generic_commentary_suppressed"], 1)


if __name__ == "__main__":
    unittest.main()
