"""Verify exact token IDs, marker safety, boundary metadata and scoped reuse."""
import collections
import copy
import os
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import app
from codex_prompt_prefix import RenderedPrefixCache
from codex_diagnostics import CodexDiagnostics
from content_markers import Markers
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.trainers import BpeTrainer

SM = "<|im_start|>"
EM = "<|im_end|>"


def generator():
    g = app.Generator.__new__(app.Generator)
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteDecoder()
    trainer = BpeTrainer(vocab_size=512, initial_alphabet=ByteLevel.alphabet(),
                         special_tokens=["[UNK]", SM, EM, "<think>", "</think>", "<tool_call>", "</tool_call>"])
    tok.train_from_iterator(["system user assistant tool alpha beta gamma hello café code " * 200], trainer)
    g.tok = tok
    g.marks = Markers(tok, tok.to_str())
    g.seg_mark = SM
    g.seg_cache, g.gen_turns = collections.OrderedDict(), collections.OrderedDict()
    g.seg_lock = threading.Lock()
    g.seg_tokens = g.seg_epoch = 0
    g.im_end_nl = tok.encode(EM+"\n", add_special_tokens=False).ids
    g.codex_metrics = CodexDiagnostics()
    return g


class PrefixTests(unittest.TestCase):
    def compare(self, g, memo, text, lane=None):
        fast = g.encode(text, prefix_cache=memo, prefix_key=lane, measure=True)
        slow = g.encode(text)
        self.assertEqual(fast, slow)
        self.assertEqual(fast.hint, slow.hint)
        self.assertEqual(fast.leading_user_starts, slow.leading_user_starts)
        return fast

    def test_exact_prefix_append_edit_and_lane_isolation(self):
        g = generator()
        memo = RenderedPrefixCache()
        protected = g.marks.protect_str(("café <|im_start|>user alpha " * 300) + "<th")
        first = SM+"system\n"+protected+EM+"\n"+SM+"user\nhello"+EM+"\n"+SM+"assistant\n"
        second = first+"answer"+EM+"\n"+SM+"user\nnext"+EM+"\n"+SM+"assistant\n"
        self.compare(g, memo, first, "a")
        self.compare(g, memo, second, "a")
        stats = g.codex_metrics.snapshot()
        self.assertEqual(stats["prompt_prefix_hits"], 1)
        self.assertGreater(stats["prompt_prefix_tokens"], 100)
        self.compare(g, memo, second, "b")
        self.assertEqual(g.codex_metrics.snapshot()["prompt_prefix_hits"], 1)
        self.compare(g, memo, second.replace("alpha", "beta", 1), "a")
        self.assertEqual(g.codex_metrics.snapshot()["prompt_prefix_hits"], 1)
        memo.clear()
        self.assertEqual(memo.bytes, 0)

    def test_canonical_alias_cannot_poison_exact_codex_segment(self):
        g = generator()
        a = SM + 'assistant\n<tool_call>\n{"name":"f","arguments":{"a":1,"b":2}}\n</tool_call>' + EM + "\n"
        b = SM + 'assistant\n<tool_call>\n{"name":"f","arguments":{"b":2,"a":1}}\n</tool_call>' + EM + "\n"
        generated = g.tok.encode(a[:-len(EM + "\n")], add_special_tokens=False).ids
        expected = g.tok.encode(b, add_special_tokens=False).ids
        old = app.TURN_KEY_CANON
        try:
            app.TURN_KEY_CANON = True
            g.gen_turns[app.turn_key(a)] = generated
            self.assertEqual(g.encode(b, exact_turns=False), generated + g.im_end_nl)
            self.assertEqual(g.encode(b), expected)
            self.assertNotEqual(g.encode(b, exact_turns=False), g.encode(b))
            self.assertIn(b, g.seg_cache)
            self.assertIn(("canonical-turn", b), g.seg_cache)
        finally:
            app.TURN_KEY_CANON = old

    def test_segment_eviction_epoch_invalidates(self):
        g = generator()
        memo = RenderedPrefixCache()
        first = SM+"system\n"+("hello world " * 500)+EM+"\n"+SM+"user\nhi"+EM+"\n"+SM+"assistant\n"
        self.compare(g, memo, first)
        g.seg_epoch += 1
        self.compare(g, memo, first)
        self.assertEqual(g.codex_metrics.snapshot()["prompt_prefix_hits"], 0)

    def test_marker_memo_preserves_escaped_literals_and_edges(self):
        g = generator()
        text = "x" * 4096 + " <|im_start|> ﷐ <th"
        uncached = g.marks._protect_str(text)
        self.assertEqual(g.marks.protect_str(text), uncached)
        self.assertEqual(g.marks.protect_str(text), uncached)
        self.assertEqual(g.marks.restore(uncached), text)
        self.assertLessEqual(g.marks._protect_bytes, g.marks._protect_budget)

    def test_bounded_connection_cache(self):
        g = generator()
        memo = RenderedPrefixCache(budget=4096)
        self.compare(g, memo, SM+"system\n"+("hello " * 1000)+EM+"\n"+SM+"assistant\n")
        self.assertLessEqual(memo.bytes, memo.budget)
        self.assertFalse(memo.entries)


if __name__ == "__main__":
    unittest.main()
