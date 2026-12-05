"""CPU-only generated replay tests: no CUDA, model or tokenizers dependency."""
import hashlib
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from generated_turn_cache import GeneratedTurnReplay, ids_key, text_key
from shared_token_cache import SharedTokenCache, pack_ids


class Tokenizer:
    """Synthetic byte/text IDs plus protocol tokens and alternate BPE splits."""
    pieces = {1: "<|im_start|>", 2: "<|im_end|>", 3: "<think>", 4: "</think>",
              5: "<tool_call>", 6: "</tool_call>", 7: "<|endoftext|>",
              8: "assistant\n", 9: "\n", 10: "plan ", 11: "A B", 12: "A ",
              13: "B", 14: "<tool_call>", 15: "AB", 16: "answer", 17: "user\n",
              18: "question", 19: "other", 20: "\ufffd", 21: "\n\n"}
    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)


class Markers:
    atom_id = {Tokenizer.pieces[i]: i for i in range(1, 8)}
    atoms_rx = re.compile("(" + "|".join(map(re.escape, atom_id)) + ")")

    @staticmethod
    def restore(text):
        return text.replace("\ufdd0A", "<tool_call>")


TOK, MARKS = Tokenizer(), Markers()
BEFORE = [1, 17, 18, 2, 9]
HEAD = [1, 8, 3, 9]
OUT = [10, 11, 4, 21, 16]
END = [2, 9]
SEG = TOK.decode(HEAD + OUT + END)


class GeneratedReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make(self, ns="tok-v1", **limits):
        store = SharedTokenCache(self.root, ns, 100)
        self.addCleanup(store.close)
        return GeneratedTurnReplay(store, TOK, MARKS, 1, END, {2, 7}, **limits)

    @staticmethod
    def prefix(replay, tokens=BEFORE):
        h = replay.begin()
        replay.advance(h, tokens)
        return h

    def test_restart_exact_reasoning_and_tokenization(self):
        a = self.make()
        self.assertTrue(a.remember(BEFORE + HEAD, OUT))
        b = self.make()
        self.assertEqual(b.get(self.prefix(b), SEG), HEAD + OUT + END)
        self.assertEqual(b.store.stats()["generated_tokens_loaded"], len(HEAD + OUT + END))
        self.assertEqual(b.get(self.prefix(b), SEG), HEAD + OUT + END)
        self.assertEqual(b.store.stats()["generated_ram_hits"], 1)
        self.assertIsNone(b.get(self.prefix(b, [1, 17, 19, 2, 9]), SEG))

    def test_exact_text_and_control_boundaries(self):
        a = self.make()
        self.assertTrue(a.remember(BEFORE + HEAD, OUT))
        for changed in (SEG.replace("A B", "AB"), SEG.replace("A B", "A  B"),
                        SEG.replace("plan A B", ""), SEG[:-1], SEG.replace("answer", "other")):
            self.assertIsNone(a.get(self.prefix(a), changed))
        quoted = [10, 14, 4, 21, 16]
        self.assertTrue(a.remember(BEFORE + HEAD, quoted))
        literal = TOK.decode(HEAD + quoted + END).replace("plan <tool_call>", "plan \ufdd0A")
        self.assertEqual(a.get(self.prefix(a), literal), HEAD + quoted + END)
        self.assertIsNone(a.get(self.prefix(a), TOK.decode(HEAD + quoted + END)))

    def test_ambiguous_tokenization_tombstone_across_connections(self):
        a, b = self.make(), self.make()
        self.assertTrue(a.remember(BEFORE + HEAD, OUT))
        self.assertEqual(a.get(self.prefix(a), SEG), HEAD + OUT + END)
        alt = [10, 12, 13, 4, 21, 16]
        self.assertEqual(TOK.decode(alt), TOK.decode(OUT))
        self.assertFalse(b.remember(BEFORE + HEAD, alt))
        self.assertIsNone(a.get(self.prefix(a), SEG))
        self.assertFalse(a.remember(BEFORE + HEAD, OUT))
        c = self.make()
        self.assertIsNone(c.get(self.prefix(c), SEG))

    def test_corruption_swapped_row_and_namespace(self):
        a = self.make()
        self.assertTrue(a.remember(BEFORE + HEAD, OUT))
        key = text_key(hashlib.sha256(pack_ids(BEFORE)).digest(), SEG, MARKS)
        with a.store.db:
            a.store.db.execute("UPDATE entries SET payload=? WHERE key=?", (b"bad", key))
        b = self.make()
        self.assertIsNone(b.get(self.prefix(b), SEG))
        self.assertTrue(b.remember(BEFORE + HEAD, OUT))
        from shared_token_cache import sha
        wrong = pack_ids(HEAD + [19] + END)
        with b.store.db:
            b.store.db.execute("UPDATE entries SET payload=?,digest=? WHERE key=?", (wrong, sha(wrong), key))
        c = self.make()
        self.assertIsNone(c.get(self.prefix(c), SEG))
        d = self.make("new-tokenizer")
        self.assertIsNone(d.get(self.prefix(d), SEG))

    def test_invalid_and_abandoned_boundaries(self):
        a = self.make()
        for out in ([], [1], [2], [7], [20]):
            self.assertFalse(a.remember(BEFORE + HEAD, out))
        self.assertFalse(a.remember(BEFORE, OUT))
        self.assertIsNone(a.get(self.prefix(a), SEG))

    def test_ram_bound_and_incremental_prefix(self):
        a = self.make(max_tokens=15, max_entries=1)
        self.assertTrue(a.remember(BEFORE + HEAD, OUT))
        second_before = BEFORE + HEAD + OUT + END + [1, 17, 19, 2, 9]
        self.assertTrue(a.remember(second_before + HEAD, OUT))
        self.assertLessEqual(a.ram_tokens, 15)
        self.assertLessEqual(len(a.ram), 1)
        h = self.prefix(a)
        a.advance(h, HEAD + OUT + END)
        a.advance(h, [1, 17, 19, 2, 9])
        self.assertEqual(h.digest(), hashlib.sha256(pack_ids(second_before)).digest())
        self.assertEqual(a.get(h, SEG), HEAD + OUT + END)
        self.assertEqual(a.get(self.prefix(a), SEG), HEAD + OUT + END)


if __name__ == "__main__":
    unittest.main()
