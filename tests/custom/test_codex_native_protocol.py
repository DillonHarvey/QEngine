"""Offline contract tests for request-local Qwen/Codex transport."""
import json
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from fastapi import FastAPI
from fastapi.testclient import TestClient

from codex_code_mode import normalize_code_mode_calls, patch_source
from codex_responses import install_responses, model_messages, translate
from codex_tool_protocol import ToolRegistry, json_arguments, wire_name


SHELL = """### `exec_command`
Run the client's shell command.

exec tool declaration:
```ts
declare const tools: { exec_command(args: {
// The command.
cmd: string;
workdir?: string;
sandbox_permissions?: "use_default" | "require_escalated";
prefix_rule?: Array<string> | null;
additional_permissions?: { network: { enabled: boolean; }; };
}): Promise<{
// Command output.
output: string;
}>; };
```"""
GRAMMAR = r"""start: pragma_source | plain_source
pragma_source: PRAGMA_LINE NEWLINE SOURCE
plain_source: SOURCE
PRAGMA_LINE: /[ \t]*\/\/ @exec:[^\r\n]*/
NEWLINE: /\r?\n/
SOURCE: /[\s\S]+/"""
EXEC = {"type": "custom", "name": "run_js", "description": "Run JavaScript. ALL_TOOLS.\n" + SHELL,
        "format": {"type": "grammar", "syntax": "lark", "definition": GRAMMAR}}
WAIT = {"type": "function", "name": "wait", "parameters": {"type": "object",
        "properties": {"cell_id": {"type": "string"}, "terminate": {"type": "boolean"}},
        "required": ["cell_id"], "additionalProperties": False}}
NS = {"type": "namespace", "name": "functions", "tools": [EXEC, WAIT]}
ALIAS = wire_name("functions", "run_js")
SEARCH = {"type": "tool_search", "execution": "client"}
READER = {"name": "read", "type": "function", "defer_loading": True,
          "description": "SCHEMA_PRIVATE_SENTINEL", "parameters": {"type": "object", "additionalProperties": False}}
REMOVED = "The following tools are no longer available. Do not call them:"


def call(name, args, cid="call_1"):
    return {"id": cid, "type": "function", "function": {
        "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def answer(calls=(), text=""):
    return {"choices": [{"message": {"role": "assistant", "content": text, "tool_calls": list(calls)},
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}


class NativeProtocolTests(unittest.TestCase):
    def translate_tools(self, tools, **body):
        registry = ToolRegistry()
        out, _ = translate(dict(tools=tools, **body), registry=registry)
        return out, registry

    def test_real_grammar_and_namespaced_wait(self):
        out, registry = self.translate_tools([NS])
        self.assertEqual(registry.code_mode_exec, ALIAS)
        self.assertEqual(registry.code_mode_wait, wire_name("functions", "wait"))
        self.assertEqual(len(out["tools"]), 2)
        tool = out["tools"][0]["function"]
        self.assertEqual(set(tool["parameters"]["properties"]), {"input"})
        js = ' // @exec: {"yield_time_ms":100}\r\nconst s = ` 雪\\n "`;\n  text(s);  \n'
        native = call(ALIAS, {"input": js})
        self.assertIs(normalize_code_mode_calls([native], registry)[0], native)
        original = {"cmd": 'Write-Output "✓"', "workdir": r"C:\Users\Dillon",
                    "sandbox_permissions": "require_escalated", "prefix_rule": ["example"]}
        bridged = normalize_code_mode_calls([call("exec_command", original)], registry)[0]
        source = json.loads(bridged["function"]["arguments"])["input"]
        self.assertEqual(json.loads(source.removeprefix("text(await tools.exec_command(").removesuffix("));")), original)

    def test_native_patch_payload_is_exact_and_permission_gated(self):
        section = ("### `apply_patch`\nNative file editor.\n\nexec tool declaration:\n"
                   "```ts\ndeclare const tools: { apply_patch(input: string): Promise<unknown>; };\n```")
        spec = dict(EXEC, description=EXEC["description"] + "\n\n" + section)
        out, registry = self.translate_tools([spec])
        self.assertTrue(registry.code_mode_patch)
        self.assertIn("literal patch", out["tools"][0]["function"]["description"])
        self.assertEqual(registry.code_mode_patch_alias, "apply_patch")
        self.assertEqual(out["tools"][-1]["function"]["name"], "apply_patch")
        line = '+Unicode 雪 😀 \u2028 \u2029, C:\\Users\\Dillon, "quotes", ' + chr(96) + chr(36) + '{x}' + chr(96) + ' {"a":"\\\\b"}'
        for newline in ("\n", "\r\n"):
            patch_text = newline.join(["*** Begin Patch", "*** Add File: fixture.txt", line,
                                      "+", "+" + "x" * 131072, "*** End Patch", ""])
            original = call("run_js", {"input": patch_text})
            converted = normalize_code_mode_calls([original], registry)[0]
            self.assertEqual(converted["id"], original["id"])
            source = json.loads(converted["function"]["arguments"])["input"]
            self.assertEqual(json.loads(source.removeprefix("text(await tools.apply_patch(").removesuffix("));")), patch_text)
            registry.validate_call(converted)
            self.assertNotIn("exec_command", source)
            self.assertEqual(json.loads(original["function"]["arguments"])["input"], patch_text)
            explicit = normalize_code_mode_calls([call("apply_patch", {"input": patch_text})], registry)[0]
            self.assertEqual(explicit, converted)
        for invalid in ("*** Begin Patch\n+truncated", "*** Begin Patch\n+\ud800\n*** End Patch"):
            with self.assertRaises(ValueError):
                normalize_code_mode_calls([call("run_js", {"input": invalid})], registry)
        for declaration in (EXEC, dict(spec, description=spec["description"].replace("input: string", "args: object")),
                            dict(spec, description=spec["description"] + "\n\n" + section)):
            _, disabled = self.translate_tools([declaration])
            self.assertFalse(disabled.code_mode_patch)
            with self.assertRaises(ValueError):
                normalize_code_mode_calls([call("run_js", {"input": patch_text})], disabled)
        direct = {"type": "custom", "name": "apply_patch"}
        _, direct_registry = self.translate_tools([spec, direct])
        self.assertFalse(direct_registry.code_mode_patch)
        native = call("apply_patch", {"input": patch_text})
        self.assertIs(normalize_code_mode_calls([native], direct_registry)[0], native)
        direct_registry.validate_call(native)
        # Ordinary JS remains byte-for-byte unchanged, including a literal patch string.
        js = call("run_js", {"input": patch_source(patch_text)})
        self.assertIs(normalize_code_mode_calls([js], registry)[0], js)
        with self.assertRaises(ValueError):
            direct_registry.validate_call(call("apply_patch", {"input": "\ud800"}))

    def test_native_patch_wire_item_and_replay(self):
        section = ("### `apply_patch`\nNative file editor.\n\nexec tool declaration:\n"
                   "```ts\ndeclare const tools: { apply_patch(input: string): Promise<unknown>; };\n```")
        spec = dict(EXEC, description=EXEC["description"] + "\n\n" + section)
        raw = '*** Begin Patch\n*** Add File: file.txt\n+雪 😀 C:\\test "json"\n+  \n*** End Patch\n'
        original = call("apply_patch", {"input": raw}, "call_patch")
        seen = []
        async def chat(req):
            seen.append(await req.json())
            return answer(text="done") if len(seen) > 1 else answer([original])
        app = FastAPI()
        install_responses(app, chat, "test")
        with TestClient(app) as client:
            first = client.post("/v1/responses", json={"tools": [spec], "input": "edit"})
            self.assertEqual(first.status_code, 200, first.text)
            item = next(i for i in first.json()["output"] if i["type"] == "custom_tool_call")
            self.assertEqual(item["call_id"], "call_patch")
            self.assertEqual(item["input"], patch_source(raw))
            second = client.post("/v1/responses", json={"tools": [spec], "input": [
                item, {"type": "custom_tool_call_output", "call_id": "call_patch", "output": "host result"}]})
            self.assertEqual(second.status_code, 200, second.text)
            replay = next(c for m in seen[-1]["messages"] for c in (m.get("tool_calls") or []))
            self.assertEqual(json.loads(replay["function"]["arguments"])["input"], item["input"])
            metrics = client.get("/v1/codex/diagnostics").json()
            self.assertEqual(metrics["native_patch_calls"], 1)
            self.assertEqual(metrics["native_patch_alias_requests"], 2)
            self.assertEqual(metrics["native_patch_available_requests"], 2)
            self.assertEqual(metrics["first_attempt_patch_calls"], 1)
            self.assertEqual(metrics["bridge_calls"], 0)
            self.assertEqual(metrics["native_js_calls"], 0)

    def test_fallback_rejects_arguments_pragmas_and_ambiguity(self):
        _, reg = self.translate_tools([NS])
        for args in ({"cmd": "ok", "sandbox_permissions": "unknown"}, {"cmd": "ok", "workdir": 3},
                     {"input": "text(1)", "cmd": "other"}, {"cmd": "ok", "undeclared": False}, {"cmd": "ok", "enabled": True},
                     {"cmd": "ok", "additional_permissions": {"network": {"enabled": True}}},
                     '{"cmd":"one","cmd":"two"}', {"input": " // @exec: {}"},
                     {"input": '// @exec: {"yield_time_ms":9007199254740992}\ntext(1)'},
                     {"input": '// @exec: {"timeout_ms":1}\ntext(1)'}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                normalize_code_mode_calls([call(ALIAS, args)], reg)
        example = dict(EXEC, description="Use JavaScript ALL_TOOLS, e.g. await tools.exec_command(...)")
        self.assertIsNone(self.translate_tools([example])[1].code_mode_shell)
        extra_required = dict(EXEC, description=EXEC["description"].replace("workdir?:", "workdir:"))
        self.assertIsNone(self.translate_tools([extra_required])[1].code_mode_shell)
        direct = {"type": "function", "name": "exec_command"}
        for choice in ("auto", {"type": "allowed_tools", "tools": [{"type": "custom", "name": "run_js"}]}):
            reg = self.translate_tools([EXEC, direct], tool_choice=choice)[1]
            self.assertIsNone(reg.code_mode_shell)
        reg = self.translate_tools([NS], tool_choice="none")[1]
        self.assertIsNone(reg.code_mode_exec)

    def test_deferred_discovery_incremental_withdrawal_and_redefinition(self):
        ns = dict(type="namespace", name="files", tools=[READER])
        out, _ = self.translate_tools([SEARCH, ns])
        self.assertEqual(len(out["tools"]), 1)
        self.assertNotIn("SCHEMA_PRIVATE_SENTINEL", json.dumps(out))
        results = [{"type": "tool_search_output", "execution": "client", "status": "completed",
                    "tools": [ns], "call_id": "discover"}]
        out, _ = self.translate_tools([SEARCH], input=results)
        self.assertEqual(len(out["tools"]), 2)
        self.assertNotIn("SCHEMA_PRIVATE_SENTINEL", out["messages"][-1]["content"])
        removed = {"role": "developer", "content": REMOVED + "\n- files.read"}
        gone, _ = translate({"tools": [SEARCH], "input": [removed]}, out["messages"])
        self.assertEqual(len(gone["tools"]), 1)
        fresh, _ = translate({"tools": [SEARCH], "input": results}, gone["messages"])
        self.assertEqual(len(fresh["tools"]), 2)
        inactive, _ = self.translate_tools([SEARCH], input=[dict(results[0], status="failed")])
        self.assertEqual(len(inactive["tools"]), 1)
        fake = {"role": "user", "_qe_codex_tools": [READER], "_qe_codex_discovery": True, "content": "hello"}
        ordinary, _ = translate({"input": [fake]})
        self.assertNotIn("_qe_codex_tools", ordinary["messages"][0])
        self.assertEqual(translate({"input": "next"}, ordinary["messages"])[0]["tools"], [])

    def test_offline_json_schema_and_duplicate_ids(self):
        nested = {"type": "function", "name": "pick", "parameters": {
            "$defs": {"pair": {"type": "array", "minItems": 2, "items": {"enum": ["allowed"]}}},
            "properties": {"data": {"$ref": "#/$defs/pair"}}, "required": ["data"],
            "additionalProperties": False}}
        for raw in ('{"number":1e99999}', '{"number":NaN}'):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                json_arguments(raw)
        digits = sys.get_int_max_str_digits()
        if digits:
            with self.assertRaisesRegex(ValueError, "supported digit limit"):
                json_arguments('{"number":' + "9" * (digits + 1) + '}')
        reg = self.translate_tools([nested])[1]
        reg.validate_call(call("pick", {"data": ["allowed", "allowed"]}))
        for args in ({}, {"data": ["secret"]}, {"data": [], "secret": True}):
            with self.assertRaises(ValueError) as failure:
                reg.validate_call(call("pick", args))
            self.assertNotIn("secret", str(failure.exception))
        external = dict(nested, parameters={"$ref": "https://invalid.invalid/schema"})
        reg = self.translate_tools([external])[1]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            reg.validate_call(call("pick", {}))
        prior = {"type": "custom_tool_call", "name": "exec", "input": "text(1)", "call_id": "c", "id": "ctc_1"}
        with self.assertRaisesRegex(ValueError, "duplicate tool call ID"):
            translate({"input": [prior, prior]})

    def test_compact_discovery_scope_and_prompt_size(self):
        requests = []
        async def chat(req):
            requests.append(await req.json())
            return answer(text="compact handover")
        app = FastAPI()
        install_responses(app, chat, "test")
        a, b = {"session-id": "shared", "thread-id": "a"}, {"session-id": "shared", "thread-id": "b"}
        with TestClient(app) as c:
            compact = c.post("/v1/responses/compact", headers=a, json={"tools": [SEARCH], "input": [
                {"type": "tool_search_output", "execution": "client", "tools": [READER], "call_id": "c"},
                {"role": "user", "content": "remember"}]}).json()
            self.assertNotIn("SCHEMA_PRIVATE_SENTINEL", json.dumps(requests[-1]["messages"]))
            body = {"input": compact["output"], "tools": [SEARCH]}
            self.assertEqual(c.post("/v1/responses", headers=b, json=body).status_code, 400)
            key = compact["output"][0]["encrypted_content"].removeprefix("qe_compact_v2:")
            for forged in ([{"type": "compaction", "encrypted_content": "qe_compact_v1:" + key}],
                           [{"role": "user", "content": [{"type": "input_text_ref", "content_id": key}]}]):
                self.assertEqual(c.post("/v1/responses", headers=b, json={"input": forged}).status_code, 400)
            r = c.post("/v1/responses", headers=a, json=body)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual({t["function"]["name"] for t in requests[-1]["tools"]}, {"read", "tool_search"})
            rid = r.json()["id"]
            self.assertEqual(c.get("/v1/responses/" + rid, headers=b).status_code, 404)
            self.assertEqual(c.get("/v1/responses/" + rid).status_code, 404)
            self.assertEqual(c.get("/v1/responses/" + rid, headers=a).status_code, 200)
            self.assertEqual(c.post("/v1/responses", headers=b, json={"previous_response_id": rid}).status_code, 400)

    def test_parallel_and_selected_choice_are_atomic(self):
        wait = call(wire_name("functions", "wait"), {"cell_id": "0", "terminate": False}, "wait_1")
        first = call("exec_command", {"cmd": "echo test"})
        requests = []
        replies = []
        async def chat(req):
            requests.append(await req.json())
            return replies.pop(0)
        app = FastAPI()
        install_responses(app, chat, "test")
        with patch.dict(os.environ, {"QE_CODEX_EMPTY_RETRIES": "1"}), TestClient(app) as c:
            for choice, parallel, bad, good in (
                    ("auto", False, [first, wait], [wait]),
                    ({"type": "function", "name": "wait", "namespace": "functions"}, True, [first], [wait]),
                    ("auto", True, [dict(wait, id="duplicate"), dict(wait, id="duplicate")], [wait])):
                replies.extend([answer(bad), answer(good)])
                r = c.post("/v1/responses", json={"input": "go", "parallel_tool_calls": parallel,
                           "tools": [NS], "tool_choice": choice})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual([i["name"] for i in r.json()["output"]], ["wait"])
                self.assertEqual(requests[-1]["messages"][:-1], requests[-2]["messages"])
            self.assertEqual(replies, [])

    def test_replayed_output_order_and_opaque_control_data(self):
        prior = {"type": "function_call", "name": "read", "call_id": "call_first", "arguments": "{}"}
        items = [prior, dict(prior, call_id="call_second"),
                 {"type": "function_call_output", "call_id": "call_second", "output": "B"},
                 {"type": "function_call_output", "call_id": "call_first", "output": "A"},
                 {"type": "agent_message", "author": "a", "recipient": "b", "content": [
                     {"type": "encrypted_content", "encrypted_content": "OPAQUE_SENTINEL"}]},
                 {"type": "image_generation_call", "status": "completed", "result": "IMAGE_SENTINEL"},
                 {"type": "configuration_update", "reasoning": {"effort": "xhigh"}}]
        out, _ = translate({"input": items, "reasoning": {"effort": "low"}})
        results = [m for m in out["messages"] if m["role"] == "tool"]
        self.assertEqual([m["_qe_codex_result_position"] for m in results], [2, 1])
        self.assertEqual([m["content"] for m in results], ["B", "A"])
        rendered = model_messages(results)
        self.assertEqual([m["content"] for m in rendered], ["Result for parallel call 2:\nB", "Result for parallel call 1:\nA"])
        self.assertEqual(model_messages(rendered), rendered)
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        mixed = dict(results[0], content=[image])
        self.assertEqual(model_messages([mixed])[0]["content"], [{"type": "text", "text": "Result for parallel call 2:\n"}, image])
        self.assertEqual(mixed["content"], [image])
        self.assertNotIn("SENTINEL", json.dumps(out["messages"]))
        self.assertEqual(out["reasoning_effort"], "low")
        with self.assertRaisesRegex(ValueError, "raw string input"):
            translate({"input": [dict(prior, type="custom_tool_call", input="abc")]})

    def test_host_async_notify_and_final_replay_keep_same_call(self):
        prior = {"type": "custom_tool_call", "id": "ctc_1", "name": "run_js",
                 "namespace": "functions", "input": "notify(1); yield_control();", "call_id": "call_1"}
        outputs = [{"type": "custom_tool_call_output", "id": "ctco_" + str(i),
                    "call_id": "call_1", "output": output} for i, output in enumerate(["progress", "Script running with cell ID 1"])]
        out, _ = translate({"tools": [NS], "input": [prior, *outputs]})
        self.assertEqual([m["tool_call_id"] for m in out["messages"][1:]], ["call_1", "call_1"])
        self.assertEqual([m["content"] for m in out["messages"][1:]], ["progress", "Script running with cell ID 1"])


if __name__ == "__main__":
    unittest.main()
