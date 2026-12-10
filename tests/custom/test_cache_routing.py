"""CPU regression: independent Codex requests route to a warm replica, without session affinity."""
import os
import sys
import unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".." , "..", "server"))
from cache_routing import prefix_chain, cached_match


class CacheRoutingTests(unittest.TestCase):
    def test_short_identical_prompt(self):
        a = prefix_chain({"input": "hey", "metadata": {"session_id": "a"}, "store": False})
        b = prefix_chain({"input": "hey", "metadata": {"session_id": "b"}, "store": False})
        self.assertEqual(a, b)
        match, full = cached_match(b, {h: {1: 0} for h, _ in a}, [0, 1])
        self.assertEqual(full, {1})
        self.assertGreater(match[1], match[0])

    def test_header_survives_different_first_messages(self):
        a = {"instructions": "Shared developer instructions " * 300,
             "tools": [{"name": "read", "type": "function"}, {"name": "write", "type": "function"}],
             "input": [{"role": "user", "content": "session A"}]}
        b = dict(a, tools=list(reversed(a["tools"])), input=[{"role": "user", "content": "session B"}])
        aa, bb = prefix_chain(a), prefix_chain(b)
        self.assertEqual(aa[0], bb[0])
        self.assertNotEqual(aa[-1], bb[-1])
        match, full = cached_match(bb, {h: {1: 0} for h, _ in aa}, [0, 1])
        self.assertEqual(full, set())
        self.assertGreater(match[1], 4000)

    def test_shared_message_ignores_wire_item_identity(self):
        a = {"input": [{"type": "message", "id": "msg_a", "role": "user",
                        "content": "AGENTS.md " * 2000}, {"role": "user", "content": "task A"}]}
        b = {"input": [dict(a["input"][0], id="msg_b", status="completed"),
                       {"role": "user", "content": "task B"}]}
        aa, bb = prefix_chain(a), prefix_chain(b)
        self.assertEqual(aa[0], bb[0])
        self.assertNotEqual(aa[-1], bb[-1])
        match, _ = cached_match(bb, {h: {1: 0} for h, _ in aa}, [0, 1])
        self.assertGreater(match[1], 4000)

    def test_no_match_after_instruction_change(self):
        a = prefix_chain({"instructions": "A", "input": "hey"})
        b = prefix_chain({"instructions": "B", "input": "hey"})
        self.assertEqual(cached_match(b, {h: {1: 0} for h, _ in a}, [0, 1]), ({0: 0, 1: 0}, set()))

    def test_offline_worker_not_used(self):
        chain = prefix_chain({"input": "hey"})
        self.assertEqual(cached_match(chain, {h: {1: 0} for h, _ in chain}, [0]), ({0: 0}, set()))


if __name__ == "__main__":
    unittest.main()
