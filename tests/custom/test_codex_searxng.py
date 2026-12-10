"""Offline SearXNG HTTP and actual stdio MCP framing tests (no GPU or internet)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

SERVER = Path(__file__).resolve().parents[2] / "server"
sys.path.insert(0, str(SERVER))
from codex_searxng import DEFAULT_URL, SearchError, local_base, search
from codex_profile import install_profile
from codex_models import model_catalog
from think_budget import QWEN4_RULES


class Fixture(BaseHTTPRequestHandler):
    def do_GET(self):
        query = parse_qs(urlsplit(self.path).query)
        self.server.calls.append((urlsplit(self.path).path, query))
        term = query.get("q", [""])[0]
        code = {"forbidden": 403, "rate": 429, "redirect": 302}.get(term, 200)
        self.send_response(code)
        if code == 302:
            self.send_header("Location", "/should-not-follow")
        self.end_headers()
        if code != 200:
            return
        if term == "malformed":
            self.wfile.write(b"not JSON")
        elif term == "empty":
            self.wfile.write(b'{"results":[],"unresponsive_engines":[["test","timeout"]]}')
        elif term == "oversize":
            self.wfile.write(b" " * (2 * 1024 * 1024 + 1))
        else:
            valid = {"url": "https://example.org/docs", "title": "Official &amp; docs",
                     "content": "A useful snippet " + "x" * 2000}
            self.wfile.write(json.dumps({"results": [
                {"url": "javascript:alert(1)"}, valid, valid,
                {"url": "https://example.org/second", "title": "Second"}]}).encode())

    def log_message(self, *args):
        pass


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        self.server.calls = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:" + str(self.server.server_port)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def test_search_params_and_bounded_results(self):
        result = search(self.base, {"query": "Qwen & café", "limit": 2, "time_range": "month"})
        self.assertEqual(self.server.calls, [("/search", {"q": ["Qwen & café"], "format": ["json"],
                                                        "categories": ["general"], "time_range": ["month"]})])
        self.assertEqual([x["url"] for x in result["results"]],
                         ["https://example.org/docs", "https://example.org/second"])
        self.assertEqual(result["results"][0]["title"], "Official & docs")
        self.assertEqual(len(result["results"][0]["snippet"]), 800)
        self.assertEqual(len(search(self.base, {"query": "a", "limit": 1})["results"]), 1)

    def test_errors_no_redirect_and_empty(self):
        for term, expected in (("forbidden", "403"), ("rate", "429"), ("redirect", "Redirects"),
                               ("malformed", "valid JSON"), ("oversize", "size limit")):
            with self.subTest(term=term), self.assertRaisesRegex(SearchError, expected):
                search(self.base, {"query": term})
        self.assertNotIn("/should-not-follow", [path for path, _ in self.server.calls])
        result = search(self.base, {"query": "empty"})
        self.assertEqual(result["results"], [])
        self.assertIn("warning", result)
        self.assertIn("note", result)

    def test_validation_and_loopback_only(self):
        for args in ({}, {"query": " "}, {"query": "x", "limit": True}, {"query": "x", "limit": 11},
                     {"query": "x", "time_range": []}, {"query": "x", "url": "http://example.org"}):
            with self.assertRaises(SearchError):
                search(self.base, args)
        self.assertEqual(self.server.calls, [])
        for url in ("https://localhost:8888", "http://example.org:8888", "http://localhost:8888/search",
                    "http://user@localhost:8888", "http://localhost:8888?x=y"):
            with self.assertRaises(ValueError):
                local_base(url)

    def test_stdio_protocol_and_tool_error(self):
        requests = [
            {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"method": "notifications/initialized"},
            {"id": 2, "method": "tools/list"},
            {"id": 3, "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "café"}}},
            {"id": 4, "method": "tools/call", "params": {"name": "web_search", "arguments": {"query": "forbidden"}}},
            {"id": 5, "method": "ping"},
        ]
        wire = "\n".join(json.dumps(dict(r, jsonrpc="2.0")) for r in requests) + "\n"
        proc = subprocess.run([sys.executable, str(SERVER / "codex_searxng.py"), "--base-url", self.base],
                              input=wire, encoding="utf-8", capture_output=True, timeout=20, check=True)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4, 5])
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(replies[1]["result"]["tools"][0]["name"], "web_search")
        result = json.loads(replies[2]["result"]["content"][0]["text"])
        self.assertEqual(result["query"], "café")
        self.assertTrue(result["results"])
        self.assertTrue(replies[3]["result"]["isError"])
        self.assertEqual(replies[4]["result"], {})

    def test_unavailable(self):
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaisesRegex(SearchError, "Cannot reach"):
            search(self.base, {"query": "unavailable"})


class ProfileTests(unittest.TestCase):
    def test_profile_managed_search_and_opt_out(self):
        catalog, _ = model_catalog("qwen4", QWEN4_RULES, 131072)
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {}, clear=True):
            home = Path(d)
            root = home / "config.toml"
            root.write_text('[mcp_servers.other]\ncommand = "untouched"\n', encoding="utf-8")
            _, profile = install_profile(catalog, home)
            original = profile.read_bytes()
            config = tomllib.loads(original.decode())
            entry = config["mcp_servers"]["qengine_searxng"]
            self.assertEqual(config["web_search"], "disabled")
            self.assertTrue(entry["enabled"])
            self.assertEqual(Path(entry["command"]), Path(sys.executable))
            self.assertEqual(Path(entry["args"][0]), SERVER / "codex_searxng.py")
            self.assertEqual(entry["args"][1:], ["--base-url", DEFAULT_URL])
            install_profile(catalog, home)
            self.assertEqual(original, profile.read_bytes())
            self.assertEqual(tomllib.loads(root.read_text())["mcp_servers"]["other"]["command"], "untouched")
            import tomlkit
            doc = tomlkit.parse(profile.read_text())
            doc["mcp_servers"]["qengine_searxng"]["enabled"] = False
            profile.write_text(tomlkit.dumps(doc), encoding="utf-8")
            with patch.dict(os.environ, {"QE_SEARXNG_URL": "http://127.0.0.1:9999"}):
                install_profile(catalog, home)
            entry = tomllib.loads(profile.read_text())["mcp_servers"]["qengine_searxng"]
            self.assertFalse(entry["enabled"])
            self.assertEqual(entry["args"][-1], "http://127.0.0.1:9999")

    def test_ephemeral_profile_not_modified(self):
        catalog, _ = model_catalog("qwen4", QWEN4_RULES, 131072)
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {}, clear=True):
            _, path = install_profile(catalog, d, "http://127.0.0.1:9123/v1")
            self.assertNotIn("mcp_servers", tomllib.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
