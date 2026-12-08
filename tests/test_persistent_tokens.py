"""CPU-only regression tests: python tests/test_persistent_tokens.py"""
import concurrent.futures
import hashlib
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
from persistent_tokens import PersistentTokenCache, namespace, pack_ids, shared_prefix_target


class PersistentTokens(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.scope = namespace("tokenizer", "marker", "1", b"encoder", "model")
        self.cache = self.open()
        self.ids = list(range(256))

    def open(self, scope=None, mb=4):
        return PersistentTokenCache(self.tmp.name, scope or self.scope, 100000, mb)

    def tearDown(self):
        self.cache.close()
        self.tmp.cleanup()

    def test_restart_and_exact_file_identity(self):
        text = "file:\n" + "print('hello')\n" * 200
        key = self.cache.key(text)
        self.cache.put(key, self.ids)
        self.cache.close()
        self.cache = self.open()
        self.assertEqual(self.cache.get(key), self.ids)
        for variant in (text + " ", text.replace("hello", "world"), text.replace("\n", "\r\n")):
            self.assertIsNone(self.cache.get(self.cache.key(variant)))
        self.assertEqual(self.cache.snapshot()["tokens"], len(self.ids))

    def test_namespace_and_context(self):
        k = self.cache.key("assistant", "replay", hashlib.sha256(pack_ids([1, 2])).digest())
        self.cache.put(k, [3, 4], replay=True)
        self.assertEqual(self.cache.get(k, replay=True), [3, 4])
        self.assertIsNone(self.cache.get(self.cache.key("assistant", "replay", hashlib.sha256(pack_ids([1, 9])).digest())))
        other = self.open(namespace("changed tokenizer", "marker", "1", b"encoder", "model"))
        try:
            self.assertIsNone(other.get(other.key("assistant", "replay", hashlib.sha256(pack_ids([1, 2])).digest())))
        finally:
            other.close()

    def test_corrupt_payload(self):
        k = self.cache.key("file")
        self.cache.put(k, self.ids)
        with self.cache.db:
            self.cache.db.execute("UPDATE tokens SET payload=? WHERE k=?", (b"bad", k))
        self.assertIsNone(self.cache.get(k))
        self.cache.put(k, self.ids)
        self.assertEqual(self.cache.get(k), self.ids)

    def test_concurrent_workers(self):
        other = self.open()
        try:
            def worker(i):
                c = self.cache if i % 2 else other
                k = c.key("content " + str(i))
                c.put(k, self.ids)
                return c.get(k)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                got = list(ex.map(worker, range(24)))
            # Busy database is allowed to fail open, never to return wrong tokens.
            self.assertTrue(any(x is not None for x in got))
            self.assertTrue(all(x is None or x == self.ids for x in got))
        finally:
            other.close()

    def test_budget_and_invalid_ids(self):
        self.cache.close()
        self.cache = self.open(mb=1)
        for i in range(80):
            self.cache.put(self.cache.key(str(i)), [i] * 8192)
        self.assertLessEqual(os.path.getsize(self.cache.path), 1 << 20)
        k = self.cache.key("invalid")
        self.cache.put(k, [100000] * 128)
        self.assertIsNone(self.cache.get(k))
        self.assertGreater(self.cache.snapshot()["evicted"], 0)

    def test_different_marker_encoding(self):
        other = self.open(namespace("tokenizer", "marker", "1", b"new encoder", "model"))
        try:
            self.assertNotEqual(other.key("same"), self.cache.key("same"))
        finally:
            other.close()

    def test_shared_prefix(self):
        a = list(range(5000)) + [7] * 500
        b = list(range(5000)) + [8] * 100
        self.assertEqual(shared_prefix_target(a, b, 0, 0, 1024, 3000), 3000)
        self.assertEqual(shared_prefix_target(a, b, 3000, 3000, 1024, 3000), 5000)
        self.assertEqual(shared_prefix_target(a, b, 4500, 4500, 1024), 0)
        self.assertEqual(shared_prefix_target(a, b, 0, 5000, 1024), 0)
        self.assertEqual(shared_prefix_target(a, [9] * 5500, 0, 0, 1024), 0)
        self.assertEqual(shared_prefix_target(a, a, 0, 0, 1024), len(a) - 1)


if __name__ == "__main__":
    unittest.main()
