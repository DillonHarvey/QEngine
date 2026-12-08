"""CPU-only regression tests for Codex wire translation and goal replay."""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
import responses_api as api


def function(name):
    return {"type": "function", "name": name, "parameters": {"type": "object"}}


def namespace(name, *tools):
    return {"type": "namespace", "name": name, "tools": list(tools)}


class CodexToolTests(unittest.TestCase):
    def test_goal_context(self):
        objective = "Finish the project\n" + "長い目標🙂" * 600
        goal = {"type": "function_call_output", "id": "fco_1", "namespace": "agent",
                "name": "goal_objective", "output": objective}
        body = {"input": [{"role": "user", "content": "Continue"}, goal],
                "tools": [function("get_goal"), function("create_goal"), function("update_goal")]}
        r = api.convert_request(body)
        self.assertEqual(r["messages"][-1]["role"], "user")
        self.assertIn("goal_objective", r["messages"][-1]["content"])
        self.assertTrue(r["messages"][-1]["content"].endswith(objective))
        self.assertNotIn("tool_call_id", r["messages"][-1])
        self.assertNotIn("call_id", goal)
        goal2 = dict(goal, id="fco_2", call_id=None)
        self.assertEqual(api.convert_request(dict(body, input=[body["input"][0], goal2]))["messages"],
                         r["messages"])

    def test_standalone_structured_output(self):
        item = {"type": "function_call_output", "name": "send_message_to_thread",
                "namespace": "codex_tui", "output": [{"type": "output_text", "text": "result"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}
        msg = api.convert_request({"input": [item]})["messages"][0]
        self.assertEqual(msg["content"][1], {"type": "text", "text": "result"})
        self.assertEqual(msg["content"][2]["type"], "image_url")

    def test_invalid_ids_not_repaired(self):
        for value in ("", " ", 1, False, [], {}):
            with self.subTest(value=value), self.assertRaises(api.ResponseInputError):
                api.convert_request({"input": [{"type": "function_call_output",
                    "name": "goal_objective", "call_id": value, "output": "x"}]})
        for item in ({"type": "function_call_output", "output": "x"},
                     {"type": "custom_tool_call_output", "name": "patch", "output": "x"},
                     {"type": "function_call", "name": "update_goal", "arguments": "{}"}):
            with self.subTest(item=item), self.assertRaises(api.ResponseInputError):
                api.convert_request({"input": [item]})

    def test_goal_namespace_roundtrip_and_choice(self):
        tools = [namespace("goals", function("get_goal")), namespace("goals", function("update_goal"))]
        r = api.convert_request({"input": "Finish", "tools": tools,
            "tool_choice": {"type": "function", "namespace": "goals", "name": "update_goal"}})
        self.assertEqual([t["function"]["name"] for t in r["tools"]],
                         ["goals__get_goal", "goals__update_goal"])
        self.assertEqual(r["tool_choice"]["function"]["name"], "goals__update_goal")
        call = api.output_items("", [{"name": "goals__update_goal",
            "arguments": {"status": "complete"}}], r["_codex_tool_registry"])[0]
        self.assertEqual((call["namespace"], call["name"]), ("goals", "update_goal"))
        self.assertEqual(json.loads(call["arguments"]), {"status": "complete"})
        result = {"type": "function_call_output", "call_id": call["call_id"], "output": "complete"}
        replay = api.convert_request({"input": [call, result], "tools": tools})["messages"]
        self.assertEqual(replay[0]["tool_calls"][0]["function"]["name"], "goals__update_goal")
        self.assertEqual(replay[0]["tool_calls"][0]["id"], replay[1]["tool_call_id"])
        self.assertEqual(replay[1]["role"], "tool")

    def test_alias_collision(self):
        with self.assertRaisesRegex(api.ResponseInputError, "ambiguous tool alias"):
            api.convert_request({"input": "x", "tools": [function("goals__get_goal"),
                namespace("goals", function("get_goal"))]})

    def test_parallel_replay(self):
        calls = [{"type": "function_call", "name": "get_goal", "call_id": "call_" + str(i),
                  "arguments": "{}"} for i in range(2)]
        outputs = [{"type": "function_call_output", "call_id": c["call_id"], "output": "ok"}
                   for c in calls]
        msgs = api.convert_request({"input": calls + outputs})["messages"]
        self.assertEqual(len(msgs), 3)
        self.assertEqual([c["id"] for c in msgs[0]["tool_calls"]],
                         [m["tool_call_id"] for m in msgs[1:]])

    def test_custom_roundtrip_sse(self):
        tools = [namespace("edit", {"type": "custom", "name": "apply_patch",
                  "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}})]
        r = api.convert_request({"input": "patch", "tools": tools})
        patch = "*** Begin Patch\n*** End Patch\n"
        call = api.output_items("", [{"name": "edit__apply_patch", "arguments": {"input": patch}}],
                                r["_codex_tool_registry"])[0]
        self.assertEqual((call["type"], call["name"], call["namespace"]),
                         ("custom_tool_call", "apply_patch", "edit"))
        self.assertEqual(call["input"], patch)
        events = list(api.tool_item_events(call, 2))
        self.assertEqual([kind for kind, _ in events], ["response.output_item.added",
            "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done",
            "response.output_item.done"])
        self.assertEqual(events[0][1]["item"]["input"], "")
        self.assertEqual(events[1][1]["delta"], patch)
        self.assertEqual(events[2][1]["input"], patch)
        self.assertEqual(events[3][1]["item"]["call_id"], call["call_id"])
        replay = api.convert_request({"tools": tools, "input": [call,
            {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": "ok"}]})
        self.assertEqual(replay["messages"][0]["tool_calls"][0]["function"]["arguments"], {"input": patch})
        self.assertEqual(replay["messages"][1]["tool_call_id"], call["call_id"])
        with self.assertRaises(api.ToolOutputError):
            api.output_items("", [{"name": "edit__apply_patch", "arguments": {"input": 2}}],
                             r["_codex_tool_registry"])

    def test_ordinary_function_sse(self):
        item = api.output_items("", [{"name": "get_goal", "arguments": {}}])[0]
        events = list(api.tool_item_events(item, 0))
        self.assertEqual(events[1][0], "response.function_call_arguments.delta")
        self.assertEqual(events[2][1]["arguments"], "{}")

    def test_hosted_tools_still_rejected(self):
        with self.assertRaisesRegex(api.ResponseInputError, "hosted tool"):
            api.convert_request({"input": "x", "tools": [{"type": "web_search"}]})


if __name__ == "__main__":
    unittest.main()
