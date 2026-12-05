"""CPU-only tests for the persistent token and toolset store."""
import concurrent.futures
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from shared_token_cache import (CacheError, SharedTokenCache, eligible, namespace,
                                pack_ids, resolve_toolset, sha, unpack_ids)


class SharedTokenCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def store(self, ns="model-v1", **kwargs):
        return SharedTokenCache(self.root, ns, 1000, **kwargs)

    def test_restart_exact_segment_and_namespace(self):
        segment = "<|im_start|>system\n" + "工具 café " * 300
        ids = [1, 2, 999, 0] * 250
        cache = self.store()
        self.assertIsNone(cache.get_segment(segment))
        self.assertTrue(cache.put_segment(segment, ids))
        cache.close()
        cache = self.store()
        self.addCleanup(cache.close)
        self.assertEqual(cache.get_segment(segment), ids)
        self.assertIsNone(cache.get_segment(segment + "!"))
        self.assertEqual(cache.stats()["segment_tokens_loaded"], len(ids))
        other = self.store("model-v2")
        self.addCleanup(other.close)
        self.assertIsNone(other.get_segment(segment))

    def test_corruption_and_vocab_bounds(self):
        cache = self.store()
        self.addCleanup(cache.close)
        self.assertTrue(cache.put_segment("segment", [2, 3]))
        with cache.db:
            cache.db.execute("UPDATE entries SET payload=?", (b"broken",))
        self.assertIsNone(cache.get_segment("segment"))
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertIsNone(unpack_ids(pack_ids([1000]), 1000))
        self.assertIsNone(unpack_ids(b"x", 1000))
        self.assertFalse(cache.put_segment("bad", [-1]))
        self.assertEqual(pack_ids([0x12345678]), b"\x78\x56\x34\x12")

    def test_toolset_restart_and_request_resolution(self):
        tools = [{"type": "function", "function": {"name": "read", "description": "Read café"}}]
        cache = self.store()
        ref = cache.register_tools(tools)
        self.assertEqual(ref, cache.register_tools(tools))
        self.assertNotEqual(ref, cache.register_tools([{"type": "function", "function": {"name": "write"}}]))
        cache.close()
        cache = self.store("new-tokenizer")
        self.addCleanup(cache.close)
        body = {"messages": [], "qengine_toolset": ref}
        self.assertEqual(resolve_toolset(body, cache), {"messages": [], "tools": tools})
        self.assertEqual(body["qengine_toolset"], ref)
        self.assertEqual(cache.stats()["toolset_hits"], 1)
        for bad in ("bad", "qetool_" + "0" * 64):
            with self.assertRaises(CacheError):
                cache.get_tools(bad)
        with self.assertRaises(CacheError):
            resolve_toolset(dict(body, tools=tools), cache)
        with self.assertRaises(CacheError):
            resolve_toolset(body, None)
        with self.assertRaises(CacheError):
            cache.register_tools([{"type": "function", "function": {}}])

    def test_bounded_eviction(self):
        cache = self.store(db_limit=1 << 20, payload_limit=4096)
        self.addCleanup(cache.close)
        ids = [1] * 375
        for key in ("old", "middle", "new"):
            self.assertTrue(cache.put_segment(key, ids))
        self.assertIsNone(cache.get_segment("old"))
        self.assertEqual(cache.get_segment("middle"), ids)
        self.assertEqual(cache.get_segment("new"), ids)
        self.assertLessEqual(cache.stats()["logical_bytes"], 4096)
        self.assertLessEqual(cache.stats()["database_bytes"], 1 << 20)
        self.assertFalse(cache.put_segment("oversize", [1] * 2000))

    def test_multiple_connections_share_budget(self):
        a = self.store(db_limit=1 << 20, payload_limit=8192)
        b = self.store(db_limit=1 << 20, payload_limit=8192)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        def write(i):
            return (a if i % 2 else b).put_segment(str(i), [i] * 250)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            self.assertTrue(all(pool.map(write, range(30))))
        self.assertLessEqual(a.stats()["logical_bytes"], 8192)
        self.assertEqual(a.stats()["entries"], b.stats()["entries"])

    def test_namespace_and_eligibility(self):
        args = ["tokenizer", "0.1", b"template", "marker", b"markers"]
        base = namespace(*args)
        for i, value in enumerate(args):
            changed = args.copy()
            changed[i] = value + (b"!" if isinstance(value, bytes) else "!")
            self.assertNotEqual(namespace(*changed), base)
        self.assertTrue(eligible("x" * 256))
        self.assertFalse(eligible("x" * 255))
        self.assertFalse(eligible("<|im_start|>assistant" + "x" * 300))
        complete = "<|im_start|>assistant\n" + "x" * 300 + "<|im_end|>\n"
        self.assertFalse(eligible(complete))
        self.assertTrue(eligible(complete, allow_assistant=True))
        self.assertFalse(eligible(complete[:-len("<|im_end|>\n")], allow_assistant=True))
        self.assertEqual(len(sha(b"hello")), 64)


if __name__ == "__main__":
    unittest.main()
