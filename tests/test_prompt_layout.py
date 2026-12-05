"""CPU-only layout and verified-prefix tests, using the real SQLite cache.

Synthetic rendering/token IDs exercise the algorithm independently of CUDA
and model weights; actual Qwen4 template/tokenizer tests are a separate gate.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "tools")]
from content_cache import ContentCache, ContentError
from shared_token_cache import SharedTokenCache
from prompt_layout import LayoutError, PrefixPlanner, PromptLayout, prepare_prompt_request
import qengine_prompt


def ref(key):
    return {"type": "qengine_content", "id": key}


def tool(name, desc=""):
    return {"type": "function", "function": {"name": name, "description": desc}}


class Ids(list):
    def __init__(self, values, hint):
        super().__init__(values)
        self.hint = hint


def render(messages, tools, **kw):
    # Representative tool-first template. Include effort changes and real
    # delimiters; do not claim that this is Qwen4's tokenizer or template.
    system = messages[0]["content"]
    defs = "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in tools or [])
    return f"SYSTEM\n{kw.get('reasoning_effort', 'low')}\n<tools>\n{defs}</tools>\n{system}\nEND\nUSER\n" + messages[1]["content"]


def encode(text):
    at = text.index("\nUSER\n") + 1
    return Ids(list(text.encode("utf-8")), len(text[:at].encode("utf-8")))


def common(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class PromptLayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = SharedTokenCache(tmp.name, "synthetic", 1000)
        self.addCleanup(store.close)
        self.cache = ContentCache(store)

    def request(self, shared, agent=(), **extra):
        return {"qengine_prompt": {"shared": shared, "agent": list(agent)},
                "messages": [{"role": "user", "content": "Do task."}], **extra}

    def test_inline_and_ref_equivalent_order_and_unchanged_history(self):
        skill = "skill\r\n<|im_start|> literal"
        key = self.cache.register(skill)["id"]
        body = self.request(["global", ref(key)], ["agent one", "specific"])
        body["messages"] += [{"role": "assistant", "content": "done", "reasoning_content": "think"},
                             {"role": "tool", "content": "result", "tool_call_id": "c"},
                             {"role": "user", "content": "next"}]
        before = json.dumps(body)
        got, layout = prepare_prompt_request(body, self.cache)
        self.assertEqual(got["messages"][0], {"role": "system", "content": "global\n\n" + skill + "\n\nagent one\n\nspecific"})
        self.assertEqual(got["messages"][1:], body["messages"])
        self.assertEqual(layout.shared_text, "global\n\n" + skill)
        self.assertTrue(layout.has_agent)
        self.assertNotIn("qengine_prompt", got)
        self.assertEqual(json.dumps(body), before)
        inline, _ = prepare_prompt_request(self.request(["global", skill], ["agent one", "specific"]), self.cache)
        self.assertEqual(inline["messages"][0], got["messages"][0])

    def test_anthropic_layout_and_nested_tool_results(self):
        key = self.cache.register("rules")["id"]
        body = self.request([ref(key)], ["agent"])
        body["messages"][0]["content"] = [{"type": "tool_result", "tool_use_id": "x", "content": ref(key)}]
        got, layout = prepare_prompt_request(body, self.cache, anthropic=True)
        self.assertEqual(got["system"], "rules\n\nagent")
        self.assertEqual(got["messages"][0]["content"][0]["content"], "rules")
        self.assertEqual(layout.shared_text, "rules")

    def test_legacy_unchanged_and_disabled_layout_rejected(self):
        body = {"messages": [{"role": "user", "content": "unchanged"}]}
        got, layout = prepare_prompt_request(body, None, enabled=False)
        self.assertIs(got, body)
        self.assertIsNone(layout)
        with self.assertRaises(LayoutError) as cm:
            prepare_prompt_request(self.request(["rules"]), None)
        self.assertEqual(cm.exception.status, 503)
        with self.assertRaises(LayoutError):
            prepare_prompt_request(self.request(["rules"]), self.cache, enabled=False)

    def test_validation_conflicts_and_missing_ref(self):
        bad = [self.request([]), self.request(["  "]), self.request([{"type": "image_url"}]),
               self.request(["\ud800"]), self.request(["x"] * 257)]
        for body in bad:
            with self.assertRaises(LayoutError):
                prepare_prompt_request(body, self.cache)
        body = self.request(["rules"])
        body["messages"].insert(0, {"role": "developer", "content": "other"})
        with self.assertRaises(LayoutError):
            prepare_prompt_request(body, self.cache)
        with self.assertRaises(LayoutError):
            prepare_prompt_request(self.request(["rules"], system="other"), self.cache, anthropic=True)
        with self.assertRaises(ContentError) as cm:
            prepare_prompt_request(self.request([ref("qec_" + "0" * 64)]), self.cache)
        self.assertEqual(cm.exception.code, "qengine_content_missing")

    def test_ref_budget_shared_with_history(self):
        key = self.cache.register("rules")["id"]
        body = self.request([ref(key)] * 256)
        body["messages"][0]["content"] = ref(key)
        with self.assertRaises(ContentError) as cm:
            prepare_prompt_request(body, self.cache)
        self.assertEqual(cm.exception.status, 413)

    def test_tool_partition_and_conflicts(self):
        names = ["z_read", "a_shared"]
        layout = PromptLayout("rules", True, tuple(names))
        tools = [tool("a_private"), tool("a_shared"), tool("z_read")]
        ordered, shared = layout.order_tools(tools)
        self.assertEqual(ordered, [tools[1], tools[2], tools[0]])
        self.assertEqual(shared, [tools[1], tools[2]])
        self.assertEqual(layout.order_tools(tools[1:]), (tools[1:], tools[1:]))
        self.assertEqual(PromptLayout("rules", False, None).order_tools(tools), (tools, tools))
        for wrong in ([tools[0]], tools + [tools[1]], [{}]):
            with self.assertRaises(LayoutError):
                layout.order_tools(wrong)
        body = self.request(["rules"], tools=tools)
        body["qengine_prompt"]["shared_tool_names"] = ["missing"]
        with self.assertRaises(LayoutError):
            prepare_prompt_request(body, self.cache)

    def test_anthropic_tool_names_match_conversion(self):
        body = self.request(["rules"], tools=[{"name": "read", "function": {"name": "wrong"}},
                                              {"name": "private"}])
        body["qengine_prompt"]["shared_tool_names"] = ["read"]
        _, layout = prepare_prompt_request(body, self.cache, anthropic=True)
        ordered, shared = layout.order_tools([tool("private"), tool("read")])
        self.assertEqual(ordered, [tool("read"), tool("private")])
        self.assertEqual(shared, [tool("read")])
        body["qengine_prompt"]["shared_tool_names"] = ["wrong"]
        with self.assertRaises(LayoutError):
            prepare_prompt_request(body, self.cache, anthropic=True)

    def test_verified_common_prefix_across_agents(self):
        shared = "Stable instruction " * 1000
        planner = PrefixPlanner()
        probe = [{"role": "system", "content": shared}, {"role": "user", "content": "probe"}]
        actual_a = encode(render([{"role": "system", "content": shared + "\n\nAgent A"},
                                  {"role": "user", "content": "task A"}], []))
        actual_b = encode(render([{"role": "system", "content": shared + "\n\nAgent B"},
                                  {"role": "user", "content": "task B"}], []))
        a = planner.choose(actual_a, probe, [], {}, render, encode)
        b = planner.choose(actual_b, probe, [], {}, render, encode)
        self.assertEqual(a["checkpoint_hint_tokens"], b["checkpoint_hint_tokens"])
        self.assertGreater(a["shared_prefix_tokens"], 18000)
        self.assertLessEqual(a["checkpoint_hint_tokens"], common(actual_a, actual_b))
        self.assertLess(a["checkpoint_hint_tokens"], actual_a.hint)
        self.assertEqual(planner.stats()["probe_hits"], 1)
        self.assertEqual(planner.stats()["adjusted_hints"], 2)

    def test_variable_tools_keep_common_group_at_front(self):
        stable = [tool("z_read", "shared schema " * 1000)]
        a = [tool("a_private", "A")] + stable
        b = [tool("b_private", "B")] + stable
        layout = PromptLayout("rules", False, ("z_read",))
        messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]
        oa, sa = layout.order_tools(a)
        ob, sb = layout.order_tools(b)
        ids_a, ids_b = encode(render(messages, oa)), encode(render(messages, ob))
        self.assertGreater(common(ids_a, ids_b), 10000)
        self.assertLess(common(encode(render(messages, a)), encode(render(messages, b))), 100)
        planner = PrefixPlanner()
        for ids, tools in [(ids_a, sa), (ids_b, sb)]:
            decision = planner.choose(ids, messages, tools, {}, render, encode)
            self.assertGreater(decision["checkpoint_hint_tokens"], 10000)
            self.assertLessEqual(decision["checkpoint_hint_tokens"], common(ids_a, ids_b))

    def test_boundary_mismatch_and_reasoning_change(self):
        planner = PrefixPlanner(min_hint=2)
        ids = Ids([1, 2, 3, 4, 5, 6], 5)
        probe = [{"role": "system", "content": "x"}]
        got = planner.choose(ids, probe, [], {}, lambda *a, **kw: "probe", lambda t: Ids([1, 2, 99, 4, 5], 4))
        self.assertEqual(got["checkpoint_hint_tokens"], 2)
        self.assertEqual(ids, [1, 2, 3, 4, 5, 6])  # never rewrite IDs
        got = planner.choose(ids, probe, [], {"reasoning_effort": "high"}, lambda *a, **kw: "probe", lambda t: Ids([1, 88, 4], 2))
        self.assertEqual(got["shared_prefix_tokens"], 1)
        self.assertEqual(got["checkpoint_hint_tokens"], 5)  # preserve default for too-short probe
        self.assertEqual(planner.stats()["probe_misses"], 2)

    def test_probe_failure_and_bounded_memory(self):
        planner = PrefixPlanner(min_hint=1, max_entries=1, max_tokens=4)
        ids = Ids([1, 2, 3, 4, 5], 4)
        for text in ("first", "second"):
            planner.choose(ids, [text], [], {}, lambda *a, **kw: text, lambda t: Ids([1, 2, 3, 9], 3))
        self.assertEqual(planner.stats()["probe_entries"], 1)
        self.assertLessEqual(planner.stats()["probe_tokens"], 4)
        def fail(*a, **kw):
            raise ValueError("unsupported probe")
        result = planner.choose(ids, ["bad"], [], {}, fail, encode)
        self.assertEqual(result["checkpoint_hint_tokens"], 4)
        self.assertEqual(result["status"], "probe_failed")
        self.assertEqual(planner.choose(ids)["status"], "full_system")
        self.assertEqual(planner.choose(Ids([1, 2], 0))["status"], "no_system_boundary")

    def test_file_helper_preserves_order(self):
        with patch.object(qengine_prompt, "register_file", side_effect=lambda path, **kw: "id_" + path) as upload:
            plan = qengine_prompt.build_layout(["global", "skills"], ["agent"], ["read"], base_url="http://test")
        self.assertEqual(plan, {"shared": [ref("id_global"), ref("id_skills")], "agent": [ref("id_agent")], "shared_tool_names": ["read"]})
        self.assertEqual([x.args[0] for x in upload.call_args_list], ["global", "skills", "agent"])
        with self.assertRaises(ValueError):
            qengine_prompt.build_layout([])


if __name__ == "__main__":
    unittest.main()
