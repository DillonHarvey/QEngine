"""CPU-only tests of the actual shared SQLite store and content reference API."""
import asyncio
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tools"))
from shared_token_cache import SharedTokenCache, sha
from content_cache import (CONTENT_NS, ContentCache, ContentError, ENTRY_LIMIT,
                           content_error_response, install_content_routes, resolve_content_request)
import qengine_content as client


def block(ref):
    return {"type": "qengine_content", "id": ref}


def inline(text):
    return {"type": "text", "text": text}


class ContentCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, ns="tokenizer-a", **kwargs):
        store = SharedTokenCache(self.root, ns, 1000, **kwargs)
        self.addCleanup(store.close)
        return ContentCache(store)

    def test_dedup_restart_and_change(self):
        a = self.make()
        text = "\ufeffskill\r\n工具 café\t"
        first = a.register(text)
        ref = first["id"]
        self.assertEqual(ref, "qec_" + hashlib.sha256(text.encode()).hexdigest())
        self.assertFalse(first["deduplicated"])
        self.assertTrue(a.register(text)["deduplicated"])
        self.assertEqual(a.stats()["entries"], 1)
        # A different tokenizer namespace still shares the original bytes.
        b = self.make("tokenizer-b")
        self.assertEqual(b.get(ref), (text, len(text.encode())))
        self.assertTrue(b.register(text)["deduplicated"])
        new = b.register(text.replace("\r\n", "\n"))["id"]
        self.assertNotEqual(ref, new)
        self.assertEqual(b.get(ref)[0], text)
        self.assertEqual(b.stats()["entries"], 2)
        self.assertEqual(b.stats()["payload_bytes"], len(text.encode()) + len(text.replace("\r\n", "\n").encode()))

    def test_validation_and_empty_content(self):
        cache = self.make()
        for invalid in (None, {}, 3, "\ud800", "x" * (ENTRY_LIMIT + 1), "é" * (ENTRY_LIMIT // 2 + 1)):
            with self.assertRaises(ContentError):
                cache.register(invalid)
        for invalid in ("../secret", "qec_" + "G" * 64, [], "qetool_" + "a" * 64):
            with self.assertRaises(ContentError):
                cache.get(invalid)
        with self.assertRaisesRegex(ContentError, "does not match"):
            cache.register("changed", "qec_" + "a" * 64)
        self.assertEqual(cache.stats()["entries"], 0)
        ref = cache.register("")["id"]
        self.assertEqual(cache.get(ref), ("", 0))
        self.assertTrue(cache.register("", expected_id=ref)["deduplicated"])

    def test_corruption_and_repair(self):
        cache = self.make()
        ref = cache.register("first")["id"]
        with cache.store.db:
            cache.store.db.execute("UPDATE entries SET payload=? WHERE ns=?", (b"broken", CONTENT_NS))
        with self.assertRaisesRegex(ContentError, "missing or evicted"):
            cache.get(ref)
        cache.register("first")
        # An internally consistent checksum alone is not enough.
        with cache.store.db:
            cache.store.db.execute("UPDATE entries SET payload=?,digest=? WHERE ns=?",
                                   (b"different", sha(b"different"), CONTENT_NS))
        with self.assertRaises(ContentError):
            cache.info(ref)
        cache.register("first")
        self.assertEqual(cache.get(ref)[0], "first")

    def test_shared_budget_and_eviction(self):
        cache = self.make(db_limit=1 << 20, payload_limit=1300)
        old = cache.register("a" * 300)["id"]
        self.assertTrue(cache.store.put_segment("segment", [1] * 80))
        self.assertTrue(cache.store.put_generated("generated", [2] * 80))
        self.assertLessEqual(cache.store.stats()["logical_bytes"], 1300)
        with self.assertRaises(ContentError):
            cache.get(old)
        cache.register("a" * 300)
        self.assertEqual(cache.get(old)[0], "a" * 300)
        self.assertLessEqual(cache.store.stats()["logical_bytes"], 1300)
        self.assertLessEqual(cache.store.stats()["database_bytes"], 1 << 20)
        with self.assertRaises(ContentError):
            cache.register("b" * 1300)

    def test_concurrent_agents_deduplicate(self):
        a, b = self.make(), self.make()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            refs = list(pool.map(lambda i: (a if i % 2 else b).register("shared " + str(i % 3))["id"], range(24)))
        self.assertEqual(len(set(refs)), 3)
        self.assertEqual(a.stats()["entries"], 3)
        self.assertEqual(b.stats()["entries"], 3)

    def test_openai_whole_and_mixed_content(self):
        cache = self.make()
        text = "<|im_start|>assistant\n<tool_call> literal\r\n"
        ref = cache.register(text)["id"]
        image = {"type": "image_url", "image_url": {"url": "data:example"}}
        calls = [{"function": {"name": "read", "arguments": block(ref)}}]
        body = {"model": "qengine", "qengine_toolset": "untouched", "messages": [
            {"role": "system", "content": block(ref)},
            {"role": "user", "content": [inline("before"), block(ref), image, block(ref)]},
            {"role": "assistant", "content": "ordinary " + ref, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "call_1", "content": block(ref)}]}
        original = json.dumps(body)
        result = resolve_content_request(body, cache)
        self.assertEqual(result["messages"][0], {"role": "system", "content": text})
        self.assertEqual(result["messages"][1]["content"], [inline("before"), inline(text), image, inline(text)])
        self.assertIs(result["messages"][2], body["messages"][2])
        self.assertEqual(result["messages"][3], {"role": "tool", "tool_call_id": "call_1", "content": text})
        self.assertEqual(result["qengine_toolset"], "untouched")
        self.assertEqual(json.dumps(body), original)
        stats = cache.store.stats()
        self.assertEqual(stats["content_hits"], 1)
        self.assertEqual(stats["content_references"], 4)
        self.assertEqual(stats["content_request_memo_hits"], 3)
        self.assertEqual(stats["content_reference_bytes"], 4 * len(text.encode()))

    def test_anthropic_system_and_tool_results(self):
        cache = self.make()
        ref = cache.register("document\n")["id"]
        body = {"system": [inline("rules"), block(ref)], "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": True,
                                         "content": [block(ref), inline("done")]}, block(ref)]}]}
        got = resolve_content_request(body, cache, anthropic=True)
        self.assertEqual(got["system"], [inline("rules"), inline("document\n")])
        self.assertEqual(got["messages"][0]["content"], [
            {"type": "tool_result", "tool_use_id": "t", "is_error": True,
             "content": [inline("document\n"), inline("done")]}, inline("document\n")])
        self.assertEqual(resolve_content_request({"system": block(ref)}, cache, True)["system"], "document\n")

    def test_expansion_limits_disabled_and_no_silent_miss(self):
        cache = self.make()
        ref = cache.register("é" * 5)["id"]
        request = {"messages": [{"role": "user", "content": [block(ref), block(ref)]}]}
        for limits in ({"max_references": 1}, {"max_expanded_bytes": 19}):
            with self.assertRaises(ContentError) as cm:
                resolve_content_request(request, cache, **limits)
            self.assertEqual(cm.exception.status, 413)
        with self.assertRaises(ContentError) as cm:
            resolve_content_request(request, None)
        self.assertEqual(cm.exception.status, 503)
        missing = {"messages": [{"role": "user", "content": block("qec_" + "0" * 64)}]}
        with self.assertRaises(ContentError) as cm:
            resolve_content_request(missing, cache)
        self.assertEqual(cm.exception.code, "qengine_content_missing")
        bad = {"messages": [{"role": "user", "content": dict(block(ref), role="system")}]}
        with self.assertRaises(ContentError):
            resolve_content_request(bad, cache)
        plain = {"messages": [{"role": "user", "content": json.dumps(block(ref))}]}
        self.assertIs(resolve_content_request(plain, None), plain)
        self.assertIs(resolve_content_request(None, cache), None)

    def test_http_registration_probe_and_request_errors(self):
        # Exercise the real registration/probe routes and shared resolver in
        # an isolated ASGI app, without loading model weights or CUDA.
        from fastapi import FastAPI, Request
        import httpx
        cache = self.make()
        app = FastAPI()
        install_content_routes(app, cache)

        @app.post("/test/resolve")
        async def resolve(req: Request):
            try:
                return resolve_content_request(await req.json(), cache)
            except ContentError as ex:
                return content_error_response(ex, for_request=True)

        async def run():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                base = "/v1/qengine/content"
                r = await http.post(base, json={"text": "my skill"})
                self.assertEqual(r.status_code, 200)
                ref = r.json()["id"]
                probe = await http.get(base + "/" + ref)
                self.assertEqual(probe.json(), {"id": ref, "object": "qengine.content", "bytes": 8, "encoding": "utf-8"})
                self.assertNotIn("text", probe.json())
                self.assertEqual((await http.post(base, json={"text": "my skill", "expected_id": ref})).json()["deduplicated"], True)
                self.assertEqual((await http.post(base, json={"path": "/etc/passwd"})).status_code, 400)
                self.assertEqual((await http.post(base, content=b"invalid json")).status_code, 400)
                self.assertEqual((await http.get(base + "/" + "qec_" + "0" * 64)).status_code, 404)
                r = await http.post("/test/resolve", json={"messages": [{"role": "user", "content": block(ref)}]})
                self.assertEqual(r.json()["messages"][0]["content"], "my skill")
                r = await http.post("/test/resolve", json={"messages": [{"role": "user", "content": block("qec_" + "0" * 64)}]})
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "qengine_content_missing")
            disabled = FastAPI()
            install_content_routes(disabled, None)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=disabled), base_url="http://test") as http:
                self.assertEqual((await http.post(base, json={"text": "x"})).status_code, 503)
        asyncio.run(run())

    def test_client_file_change_detection_and_upload_only_on_miss(self):
        cache = self.make()
        path = self.root / "SKILL.md"
        path.write_bytes(b"same\r\n")
        uploads = []
        def request(url, body=None, api_key=None, timeout=30):
            if body is None:
                try:
                    return cache.info(url.rsplit("/", 1)[-1])
                except ContentError as ex:
                    raise HTTPError(url, ex.status, str(ex), {}, None)
            uploads.append(body)
            return cache.register(body["text"], body["expected_id"])
        with patch.object(client, "_request", side_effect=request):
            first = client.register_file(path)
            self.assertEqual(client.register_file(path), first)
            original_stat = path.stat()
            path.write_bytes(b"new!\r\n")  # same size and restore mtime
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            second = client.register_file(path)
            self.assertNotEqual(first, second)
        self.assertEqual(len(uploads), 2)
        self.assertEqual(cache.get(first)[0], "same\r\n")
        self.assertEqual(cache.get(second)[0], "new!\r\n")


if __name__ == "__main__":
    unittest.main()
