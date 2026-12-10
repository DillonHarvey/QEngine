"""Independent CPU tests of the durable Codex stores; never use production cache paths."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import closing

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_cache_identity import prompt_cache_signature
from codex_content_store import ContentStore
from codex_response_store import ResponseStore
from codex_token_cache import TokenCache


class FakeTokenizer:
    def __init__(self, identity="tok-a"):
        self.identity = identity

    def to_str(self):
        return self.identity


class ContentTests(unittest.TestCase):
    def test_unicode_dedup_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            store = ContentStore(d)
            value = "AGENTS.md\n café 日本語 🚀"
            expected = "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
            try:
                self.assertEqual(store.put(value), expected)
                self.assertEqual(store.put(value), expected)
                self.assertEqual(store.db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0], 1)
            finally:
                store.close()
            store = ContentStore(d)
            try:
                self.assertEqual(store.get(expected), value)
            finally:
                store.close()

    def test_bound_and_eviction(self):
        store = ContentStore(budget=8)
        self.addCleanup(store.close)
        a = store.put("aaaaa")
        b = store.put("bbbbb")
        with self.assertRaises(ValueError):
            store.get(a)
        self.assertEqual(store.get(b), "bbbbb")
        with self.assertRaises(ValueError):
            store.put("123456789")
        with self.assertRaises(ValueError):
            store.put({"path": "AGENTS.md"})
        self.assertEqual(store.get(b), "bbbbb")

    def test_corrupt_or_missing_content_rejected(self):
        store = ContentStore()
        self.addCleanup(store.close)
        key = store.put("original")
        with store.db:
            store.db.execute("UPDATE blobs SET data=? WHERE id=?", (b"tampered", key))
        for invalid in (key, "sha256:missing", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                store.get(invalid)


class ResponseTests(unittest.TestCase):
    def test_model_isolation_restart_and_exact_replay(self):
        with tempfile.TemporaryDirectory() as d:
            history = [{"role": "user", "content": "one"}]
            response = {"id": "resp_a", "output": [{"type": "custom_tool_call", "call_id": "call_a", "input": "text(1)\n"}]}
            replay = {"opaque": {"call_id": "call_a", "namespace": "functions"}}
            store = ResponseStore(d, "model-a")
            try:
                store.put("resp_a", history, response, replay)
            finally:
                store.close()
            for model in ("model-b", "model-a"):
                store = ResponseStore(d, model)
                try:
                    result = store.get("resp_a")
                    if model == "model-b":
                        self.assertIsNone(result)
                    else:
                        self.assertEqual((result[0], result[1], result[3]), (history, response, replay))
                        self.assertGreater(result[2], 0)
                finally:
                    store.close()

    def test_bounded_count_and_oversized_payload(self):
        with tempfile.TemporaryDirectory() as d:
            store = ResponseStore(d, "model", budget=512, limit=2)
            try:
                for rid in ("old", "middle", "new"):
                    store.put(rid, [], {"id": rid})
                self.assertIsNone(store.get("old"))
                self.assertIsNotNone(store.get("middle"))
                self.assertIsNotNone(store.get("new"))
                store.put("oversized", [], {"text": "x" * 1024})
                self.assertIsNone(store.get("oversized"))
                self.assertIsNotNone(store.get("new"))
                with store.db:
                    store.db.execute("UPDATE responses SET payload=? WHERE id=?", (b"invalid json", "new"))
                self.assertIsNone(store.get("new"))
            finally:
                store.close()

    def test_same_tick_replacement_and_backward_clock_after_restart(self):
        with tempfile.TemporaryDirectory() as d:
            with closing(ResponseStore(d, "model", limit=2)) as store:
                with patch("codex_response_store.time.time_ns", return_value=100):
                    for rid in ("old", "middle", "new"):
                        store.put(rid, [], {"id": rid})
                    self.assertIsNone(store.get("old"))
                    self.assertIsNotNone(store.get("middle"))
                    self.assertIsNotNone(store.get("new"))
                    store.put("middle", [], {"id": "middle", "updated": True})
                    store.put("latest", [], {"id": "latest"})
                self.assertIsNone(store.get("new"))
                self.assertTrue(store.get("middle")[1]["updated"])
                self.assertIsNotNone(store.get("latest"))
            with closing(ResponseStore(d, "model", limit=2)) as store:
                with patch("codex_response_store.time.time_ns", return_value=50):
                    store.put("after_restart", [], {"id": "after_restart"})
                self.assertIsNone(store.get("middle"))
                self.assertIsNotNone(store.get("latest"))
                self.assertIsNotNone(store.get("after_restart"))

    def test_existing_tied_rows_are_evicted_in_write_order(self):
        with tempfile.TemporaryDirectory() as d:
            with closing(ResponseStore(d, "model", limit=2)) as store:
                # Simulate a database written by an earlier release.
                with store.db:
                    for rid in ("old", "middle"):
                        store.db.execute("INSERT INTO responses VALUES (?,?,?,?)",
                                         (rid, store.namespace, b'[[],{},{}]', 100))
                with patch("codex_response_store.time.time_ns", return_value=100):
                    store.put("new", [], {"id": "new"})
                self.assertIsNone(store.get("old"))
                self.assertIsNotNone(store.get("middle"))
                self.assertIsNotNone(store.get("new"))


class TokenTests(unittest.TestCase):
    def test_restart_exact_ids_and_protected_namespace(self):
        with tempfile.TemporaryDirectory() as d:
            store = TokenCache(d, FakeTokenizer(), marker_namespace="markers-a")
            try:
                self.assertIsNone(store.get("shared"))
                store.put("shared", [1, 2, 3])
                store.put("shared", [4, 5], protected=True)
                self.assertEqual(store.get("shared"), [1, 2, 3])
                self.assertEqual(store.get("shared", protected=True), [4, 5])
                self.assertEqual(store.stats()["tokens_reused"], 5)
            finally:
                store.close()
            for tokenizer, marker, ordinary, protected in [
                ("tok-b", "markers-a", None, None),
                ("tok-a", "markers-b", [1, 2, 3], None),
                ("tok-a", "markers-a", [1, 2, 3], [4, 5]),
            ]:
                store = TokenCache(d, FakeTokenizer(tokenizer), marker_namespace=marker)
                try:
                    self.assertEqual(store.get("shared"), ordinary)
                    self.assertEqual(store.get("shared", protected=True), protected)
                finally:
                    store.close()

    def test_budget_and_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            store = TokenCache(d, FakeTokenizer(), budget=145)
            try:
                for key in ("a", "b", "c"):
                    store.put(key, [1, 2, 3])
                self.assertLessEqual(store.stats()["payload_bytes"], 145)
                self.assertIsNone(store.get("a"))
                self.assertEqual(store.get("c"), [1, 2, 3])
                with store.db:
                    store.db.execute("UPDATE segments SET tokens=? WHERE key=?", (b"corrupt", store.key("c")))
                self.assertIsNone(store.get("c"))
                for ids in ([True], [-1], [2**31]):
                    store.put("invalid", ids)
                    self.assertIsNone(store.get("invalid"))
                store.put("huge", list(range(500)))
                self.assertIsNone(store.get("huge"))
            finally:
                store.close()


class IdentityTests(unittest.TestCase):
    def test_cache_identity_tracks_runtime_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d)
            template = model / "chat_template.jinja"
            template.write_text("first", encoding="utf-8")
            config = model / "config.json"
            config.write_text("{}", encoding="utf-8")
            shard = model / "model-01.safetensors"
            shard.write_bytes(b"one")
            def signature(tokenizer="tokenizer-a"):
                return prompt_cache_signature(model, tokenizer, template)
            first = signature()
            self.assertEqual(first, signature())
            self.assertNotEqual(first, signature("tokenizer-b"))
            template.write_text("second", encoding="utf-8")
            second = signature()
            self.assertNotEqual(first, second)
            config.write_text('{"changed":true}', encoding="utf-8")
            third = signature()
            self.assertNotEqual(second, third)
            shard.write_bytes(b"replacement weights")
            self.assertNotEqual(third, signature())


if __name__ == "__main__":
    unittest.main()
