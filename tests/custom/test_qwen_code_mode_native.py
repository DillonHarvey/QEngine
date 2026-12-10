"""CPU checks for the Qwen token grammar, parser, template, and Responses entry points."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
from app import Parser, Template, tool_calls_or_text
from content_markers import mark
from grammar import Constraint, allowed
from qwen_code_constraint import CodeModeMatcher
from qwen_tool_envelope import EnvelopeError, parse_batch, prompt_tools, tool_schemas
from think_budget import ThinkControl

JS = "qe_code_exec"
WAIT = "qe_code_wait"
TOOLS = [{"type": "function", "function": {"name": name, "parameters": {
    "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}
         for name, props in [(JS, {"input": {"type": "string"}}),
                             (WAIT, {"cell_id": {"type": "string"}})]]
SCHEMAS = tool_schemas(TOOLS)


def envelope(name, params, *, newline="\n", marked=True):
    block = "".join("<parameter=" + key + ">" + newline + value + newline + "</parameter>" + newline
                    for key, value in params)
    outer = mark if marked else str
    return (outer("<tool_call>") + newline + "<function=" + name + ">" + newline + block +
            "</function>" + newline + outer("</tool_call>"))


class ByteTokenizer:
    """Each UTF-8 byte is an ordinary token. Only explicit added tokens are special."""
    SPECIAL = {"<tool_call>": 256, "</tool_call>": 257, "<think>": 258, "</think>": 259,
               "<|im_start|>": 260, "<|im_end|>": 261}

    def token_to_id(self, text):
        return self.SPECIAL.get(text)

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="replace")


class NativeEnvelopes(unittest.TestCase):
    def test_exact_raw_and_real_marker_fragmentation(self):
        scripts = ["\n  // @exec: is literal in this comment\n\ttext(0); \n\r",
                   '// @exec: {"yield_time_ms": 1}\r\nconst f = async () => "Å 😀";\r\ntext(await f());\r\n',
                   r'''const x = await Promise.all([tools.exec_command({cmd: "type C:\\a\\b"}), (async () => /["'][^<]+/g)()]); text(`Σ ${x}`);''',
                   '''text(["<parameter=input>", "</parameter>", "<tool_call>", "</tool_call>", "</function>"]);''']
        req = SimpleNamespace(qe_codex_response=True, qe_code_mode_exec=JS)
        for script in scripts:
            inp = envelope(JS, [("input", script)])
            for stride in (1, 2, 7, 64, len(inp)):
                p = Parser(False)
                for i in range(0, len(inp), stride):
                    self.assertEqual(p.feed(inp[i:i + stride]), [])
                self.assertEqual(p.feed("", final=True), [])
                self.assertEqual(tool_calls_or_text(p, TOOLS, None, False, req),
                                 ([{"name": JS, "arguments": {"input": script}}], ""))
        self.assertEqual(parse_batch(envelope(JS, [("input", scripts[1])], newline="\r\n"), SCHEMAS)[0]
                         ["arguments"]["input"], scripts[1])

    def test_unrepresentable_json_is_a_safe_envelope_error(self):
        schemas = {WAIT: {"properties": {"arg": {"type": "number"}}}}
        too_long = getattr(sys, "get_int_max_str_digits", lambda: 0)()
        cases = ["1e9999", "-Infinity", "[" * 1200]
        if too_long:
            cases.append("9" * (too_long + 1))
        for raw in cases:
            with self.assertRaises(EnvelopeError):
                parse_batch(envelope(WAIT, [("arg", raw)]), schemas)

    def test_batch_is_atomic(self):
        good = envelope(JS, [("input", "text(1)")])
        wait = envelope(WAIT, [("cell_id", "123")])
        self.assertEqual([c["name"] for c in parse_batch(good + "\n" + wait, SCHEMAS)], [JS, WAIT])
        malformed = [wait[:-1], wait.replace("</function>", ""), wait.replace("</parameter>", ""),
                     wait.replace(mark("</tool_call>"), ""), wait + "suffix",
                     envelope(JS, [("input", "first"), ("input", "second")]),
                     envelope(JS, [("input", 'const x = `a\n</parameter>\nb`;')]),
                     envelope(JS, [("input", "text(1)\n<parameter=input>\ntext(2)")])]
        for tail in malformed:
            with self.subTest(tail=tail), self.assertRaises(EnvelopeError):
                parse_batch(good + tail, SCHEMAS)

    def test_legacy_arguments_are_preserved_for_authorization(self):
        props = {"cmd": {"type": "string"}, "tty": {"type": "boolean"}}
        schemas = tool_schemas(TOOLS, JS, props)
        for name in (JS, "exec_command"):
            args = parse_batch(envelope(name, [("cmd", "123"), ("tty", "false"), ("extra", "42")]), schemas)
            self.assertEqual(args[0]["arguments"], {"cmd": "123", "tty": False, "extra": 42})

    def test_prompt_conditional_and_reproducible(self):
        tmpl = Template(str(ROOT / "server/templates/qwen38_syssafe.jinja"))
        msgs = [{"role": "user", "content": "hello"}]
        def render(**mode):
            return tmpl.render(msgs, prompt_tools(TOOLS, **mode), enable_thinking=False)
        base = render(exec_name=JS)
        self.assertIn("Use the native function envelope", base)
        self.assertNotIn("tools.exec_command", base)
        full = render(exec_name=JS, shell=True, discovery=True, wait=WAIT)
        for needle in ("tools.exec_command", "ALL_TOOLS.filter", "call " + WAIT):
            self.assertIn(needle, full)
        self.assertEqual(full, render(exec_name=JS, shell=True, discovery=True, wait=WAIT))
        self.assertNotIn("Use the native function envelope", tmpl.render(msgs, TOOLS))

    def test_effort_profiles_with_real_checkpoint_template_and_tokenizer(self):
        path = os.environ.get("QE_CODEX_TEST_TOKENIZER")
        if not path:
            self.skipTest("set QE_CODEX_TEST_TOKENIZER to the checkpoint tokenizer.json")
        from unittest.mock import patch
        from model_profile import Profile
        from codex_reasoning import EFFORT_PROFILES, POLICY, policy_messages
        model = Path(path).parent
        tok, _, _ = Profile(model).tokenizer()
        tmpl = Template(str(model / "chat_template.jinja"))
        msgs = [{"role": "system", "content": "Shared coding instructions"},
                {"role": "user", "content": "Implement and test the module."}]
        tools = prompt_tools(TOOLS, exec_name=JS)
        rendered, encoded = {}, {}
        with patch.dict(os.environ, QE_CODEX_EFFORT_PROFILES="1"):
            for effort, profile in EFFORT_PROFILES.items():
                # Match adaptive generation: no native reasoning_effort kwarg.
                def render():
                    return tmpl.render(policy_messages(msgs, effort, thinking=effort != "none"),
                                       tools, enable_thinking=effort != "none")
                text = render()
                self.assertIn(POLICY, text)
                self.assertIn(profile, text)
                self.assertEqual(text.count("Reasoning effort profile:"), 1)
                self.assertIn(msgs[1]["content"], text)
                self.assertEqual(text, render())
                ids = tok.encode(text, add_special_tokens=False).ids
                self.assertEqual(ids, tok.encode(render(), add_special_tokens=False).ids)
                rendered[effort], encoded[effort] = text, tuple(ids)
            self.assertEqual(len(set(rendered.values())), 6)
            self.assertEqual(len(set(encoded.values())), 6)
            # Enabled profiles share the original policy bytes before diverging.
            prefix = rendered["low"].split("Reasoning effort profile:", 1)[0]
            self.assertIn(POLICY, prefix)
            for effort in ("medium", "high", "xhigh", "max"):
                self.assertTrue(rendered[effort].startswith(prefix))
        self.assertEqual(msgs[0]["content"], "Shared coding instructions")

    def test_task_guidance_with_native_checkpoint_template(self):
        path = os.environ.get("QE_CODEX_TEST_TOKENIZER")
        if not path:
            self.skipTest("set QE_CODEX_TEST_TOKENIZER to the checkpoint tokenizer.json")
        from unittest.mock import patch
        from model_profile import Profile
        from codex_reasoning import policy_messages
        from codex_task_reasoning import PLAYBOOK, TASK_PROFILES, apply_task_guidance, select_task
        model = Path(path).parent
        tok, _, _ = Profile(model).tokenizer()
        with patch.dict(os.environ, QE_CODEX_TASK_PROFILES="1", QE_CODEX_EFFORT_PROFILES="1"):
            for template in (model / "chat_template.jinja", ROOT / "server/templates/qwen38_syssafe.jinja"):
                tmpl = Template(str(template))
                texts = []
                for task, label in (("read server/app.py", "read_file"), ("run tests", "run_tests"),
                                    ("implement this entire system", "general")):
                    msgs = [{"role": "system", "content": "Shared coding instructions"},
                            {"role": "user", "content": task}]
                    def render():
                        focused, actual = apply_task_guidance(msgs, select_task(msgs))
                        self.assertEqual(actual, label)
                        return tmpl.render(policy_messages(focused, "xhigh"),
                                           prompt_tools(TOOLS, exec_name=JS), enable_thinking=True)
                    text = render()
                    self.assertIn(PLAYBOOK, text)
                    self.assertIn(task, text)
                    if label != "general":
                        self.assertIn(TASK_PROFILES[label], text)
                        self.assertGreater(text.index(TASK_PROFILES[label]), text.index(task))
                    self.assertEqual(text, render())
                    ids = tok.encode(text, add_special_tokens=False).ids
                    self.assertEqual(ids, tok.encode(render(), add_special_tokens=False).ids)
                    texts.append(text)
                prefix = texts[0].split("read server/app.py", 1)[0]
                self.assertIn(PLAYBOOK, prefix)
                self.assertTrue(all(text.startswith(prefix) for text in texts[1:]))


class NativeMasks(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.eos = 261
        self.mask = np.empty((8, 9), dtype=np.uint32)
        self.io = np.zeros(32, dtype=np.int32)

    def matcher(self, choice=None, parallel=True, thinking=False):
        return Constraint(CodeModeMatcher(self.tok, [self.eos], TOOLS, JS, choice, parallel, thinking), [self.eos])

    def tokens(self, name, params):
        raw = envelope(name, params, marked=False)
        return [256, *raw[len("<tool_call>"):-len("</tool_call>")].encode(), 257]

    def emit(self, c, ids):
        for t in ids:
            c.fill(self.mask[0])
            self.assertTrue(allowed(self.mask[0], t), (t, c.m.state))
            self.assertTrue(c.consume(t), c.error)

    def test_auto_text_and_required_with_thinking(self):
        c = self.matcher()
        self.emit(c, list(b"hello"))
        self.assertTrue(c.accepting())
        choice = {"mode": "required", "names": [WAIT]}
        c = self.matcher(choice, thinking=True)
        c.fill(self.mask[0])
        self.assertFalse(allowed(self.mask[0], self.eos))
        self.assertFalse(allowed(self.mask[0], 256))
        self.emit(c, [ord("x"), 259])
        c.fill(self.mask[0])
        self.assertFalse(allowed(self.mask[0], ord("x")))
        self.emit(c, self.tokens(WAIT, [("cell_id", "abc")]))
        self.assertTrue(c.accepting())

    def test_script_and_multi_call_gating(self):
        run = self.tokens(JS, [("input", 'text("</tool_call> 😀");')])
        for parallel in (True, False):
            c = self.matcher(parallel=parallel)
            self.emit(c, run)
            c.fill(self.mask[0])
            self.assertEqual(allowed(self.mask[0], 256), parallel)
            self.assertTrue(allowed(self.mask[0], self.eos))
            if parallel:
                self.emit(c, self.tokens(WAIT, [("cell_id", "a")]))
        for params in ([], [("wrong", "x")], [("cell_id", "x"), ("cell_id", "y")]):
            c = self.matcher()
            self.emit(c, self.tokens(WAIT, params)[:-1])
            c.fill(self.mask[0])
            self.assertFalse(allowed(self.mask[0], 257))
            self.assertFalse(allowed(self.mask[0], self.eos))

    def test_speculative_boundaries_and_rollback(self):
        ids = self.tokens(JS, [("input", "text(1)")])
        c = self.matcher(parallel=False)
        self.emit(c, [256])
        # A longer proposed draft than the native buffer has rows for.
        self.assertEqual(c.plan(self.io, self.mask, 32), 7)
        self.assertEqual(self.io[17:24].tolist(), ids[1:8])
        self.emit(c, ids[1:-2])
        # The last newline makes the close legal. Rollback must restore the body
        # and the previous mask if the target rejects either proposed token.
        self.assertEqual(c.legal_prefix([ids[-1]], self.mask[0]), (0, True))
        self.assertEqual(c.legal_prefix([ids[-2], ids[-1], 256], self.mask[0]), (2, True))
        self.assertEqual(c.legal_prefix([ids[-1]], self.mask[0]), (0, True))
        self.io[0] = 3
        self.io[1:4] = [ids[-2], ids[-1], 256]
        self.assertEqual(c.plan(self.io, self.mask, 7), 2)
        self.emit(c, ids[-2:])
        self.assertTrue(c.accepting())

    def test_dflash_block_can_exceed_mtp_depth(self):
        c = self.matcher()
        self.io[0] = 5
        self.io[1:6] = list(b"hello")
        self.assertEqual(c.plan(self.io, self.mask, 2), 5)
        self.assertEqual(self.io[17:22].tolist(), list(b"hello"))
        # A no-speculation run still verifies only its single target row.
        self.assertEqual(c.plan(self.io, self.mask, 0), 0)

    def test_two_agent_masks_and_thinking_budget(self):
        # Interleave two slots' production masks and the same budget controller
        # Job.feed calls, including the forced close overriding the workbook rows.
        mask = [np.zeros((8, 9), np.uint32) for _ in range(2)]
        io = [np.zeros(32, np.int32) for _ in range(2)]
        engine = SimpleNamespace(mask_buffer=mask.__getitem__, spec_io=io.__getitem__,
                                 constrain=lambda slot, on: None, set_limit=lambda slot, n: None)
        ti = SimpleNamespace(open_at_end=lambda ids, start: True, start=258, end=259,
                             is_space=lambda t: t == 10, wrap_max=4,
                             wrap={"": [ord("x"), 259, 10], "\n": [259, 10], "\n\n": [259, 10]},
                             bare={"": [259], "\n": [259], "\n\n": [259]})
        choices = [{"mode": "required", "names": [WAIT]}, None]
        constraints = [self.matcher(c, thinking=True) for c in choices]
        jobs = [SimpleNamespace(slot=i, ids=[258], gen=SimpleNamespace(engine=engine, im_start=260,
                                args=SimpleNamespace(mtp_k=4)), max_new=512, n=2, p={},
                                det=SimpleNamespace(tok=self.tok, ids=[ord("a")]), grammar=constraints[i], lp=None)
                for i in range(2)]
        ctrl = [ThinkControl(j, 1 if i == 0 else 128, ti, True, "effort") for i, j in enumerate(jobs)]
        for i, c in enumerate(constraints):
            self.emit(c, [ord("a")])
            c.fill(mask[i][0])
            ctrl[i].track([ord("a")])
            ctrl[i].after([ord("a")])
        self.assertEqual(ctrl[0].forced, "budget")
        self.assertIsNone(ctrl[1].forced)
        self.assertTrue(allowed(mask[1][0], ord("z")))
        self.assertFalse(allowed(mask[0][0], ord("z")))
        close = list(ctrl[0].fz)
        self.emit(constraints[0], close)
        constraints[0].plan(io[0], mask[0], 4)
        ctrl[0].track(close)
        ctrl[0].after(close)
        self.assertFalse(ctrl[0].active())
        self.assertIsNone(ctrl[0].failed)
        self.assertFalse(allowed(mask[0][0], ord("z")))
        self.emit(constraints[0], self.tokens(WAIT, [("cell_id", "a")]))
        self.emit(constraints[1], [259, *b"ordinary text"])
        for c in constraints:
            self.assertTrue(c.accepting())

    def test_real_checkpoint_tokenizer_when_available(self):
        path = os.environ.get("QE_CODEX_TEST_TOKENIZER")
        if not path:
            self.skipTest("set QE_CODEX_TEST_TOKENIZER to the checkpoint tokenizer.json")
        from model_profile import Profile
        # Match production's Qwen4 tokenizer path, including decoder and pre-tokenizer patches.
        tok, _, _ = Profile(Path(path).parent).tokenizer()
        eos = tok.token_to_id("<|im_end|>")
        c = Constraint(CodeModeMatcher(tok, [eos], TOOLS, JS, None, True, False), [eos])
        self.mask = np.zeros((8, (tok.get_vocab_size() + 31) // 32), dtype=np.uint32)
        raw = envelope(JS, [("input", 'text("Å😀");')], marked=False)
        # The matcher may force a header into BPE tokens different from encoding
        # the entire reply at once (BPE can merge with the first payload bytes).
        self.emit(c, [tok.token_to_id("<tool_call>")])
        header = "\n<function=" + JS + ">\n<parameter=input>\n"
        self.emit(c, tok.encode(header, add_special_tokens=False).ids)
        rest = raw[len("<tool_call>") + len(header):]
        self.emit(c, tok.encode(rest, add_special_tokens=False).ids)
        self.assertTrue(c.accepting())


if __name__ == "__main__":
    unittest.main()
