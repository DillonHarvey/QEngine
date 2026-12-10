"""CPU-only Codex model discovery, preset routing and profile installation."""
import json
import os
from unittest.mock import patch
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))

from codex_models import model_catalog, route_model, openai_list, merge_replica_catalogs
from codex_profile import install_local_windows_profile, install_profile, local_base
from think_budget import QWEN4_RULES, QWEN_RULES
from codex_responses import install_responses

class CatalogTests(unittest.TestCase):
    def test_windows_native_launcher_only_writes_local_qwen_endpoint(self):
        catalog, _ = model_catalog("q", QWEN4_RULES, 1048576)
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"CODEX_HOME": d}):
            profile = Path(d) / "qwen.config.toml"
            for host, port in (("0.0.0.0", 8080), ("127.0.0.1", 9227)):
                install_local_windows_profile(catalog, host, port)
                self.assertFalse(profile.exists())
            with patch.dict(os.environ, {"QENGINE_CODEX_AUTO_PROFILE": "0"}):
                install_local_windows_profile(catalog, "localhost", 8080)
                self.assertFalse(profile.exists())
            install_local_windows_profile(catalog, "::1", 8080)
            provider = tomllib.loads(profile.read_text())["model_providers"]["qengine_local"]
            self.assertEqual(provider["base_url"], "http://[::1]:8080/v1")

    def test_websocket_profile_capability_and_opt_out(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            catalog, _ = model_catalog("qwen4", QWEN4_RULES, 131072)
            catalog["supports_websockets"] = True
            with patch.dict(os.environ, {"QE_CODEX_WEBSOCKETS": "1"}):
                _, path = install_profile(catalog, d)
                self.assertTrue(tomllib.loads(path.read_text())["model_providers"]["qengine_local"]["supports_websockets"])
            with patch.dict(os.environ, {"QE_CODEX_WEBSOCKETS": "0"}):
                _, path = install_profile(catalog, d)
                self.assertFalse(tomllib.loads(path.read_text())["model_providers"]["qengine_local"]["supports_websockets"])

    def test_compact_tool_mode_defaults_and_explicit_override(self):
        with patch.dict(os.environ, {}, clear=True):
            for rules in (QWEN4_RULES, QWEN_RULES):
                catalog, _ = model_catalog("qwen", rules, 1048576)
                self.assertTrue(all(m["tool_mode"] == "code_mode_only" for m in catalog["models"]))
                self.assertTrue(all(m["supports_search_tool"] for m in catalog["models"]))
            direct, _ = model_catalog("qwen", QWEN4_RULES, 1048576, tool_mode="direct")
            self.assertTrue(all(m["tool_mode"] == "direct" for m in direct["models"]))
            self.assertTrue(all(not m["supports_search_tool"] for m in direct["models"]))
            with self.assertRaises(ValueError):
                model_catalog("qwen", QWEN4_RULES, 1048576, tool_mode="invalid")
            with self.assertRaises(ValueError):
                merge_replica_catalogs([catalog, direct])
        with patch.dict(os.environ, {"QENGINE_CODEX_TOOL_MODE": "direct"}):
            catalog, _ = model_catalog("qwen", QWEN4_RULES, 1048576)
            self.assertEqual(catalog["models"][0]["tool_mode"], "direct")

    def test_compact_profile_refresh_preserves_global_and_structured_features(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            root = '[features]\ncode_mode_only = false\n[features.code_mode]\nenabled = false\ndefault_exec_yield_time_ms = 1234\n'
            (home / "config.toml").write_text(root, encoding="utf-8")
            (home / "qwen.config.toml").write_text('[features.code_mode_host]\nenabled = false\ndisable_in_process_fallback = true\n', encoding="utf-8")
            catalog, _ = model_catalog("qwen", QWEN4_RULES, 1048576, tool_mode="code_mode_only")
            _, path = install_profile(catalog, home)
            config = tomllib.loads(path.read_text())
            features = config["features"]
            self.assertTrue(features["code_mode"]["enabled"])
            self.assertEqual(features["code_mode"]["default_exec_yield_time_ms"], 1234)
            self.assertTrue(features["code_mode_host"]["enabled"])
            self.assertTrue(features["code_mode_host"]["disable_in_process_fallback"])
            self.assertTrue(features["code_mode_only"])
            self.assertTrue(features["code_mode_tool_search"])
            self.assertEqual((home / "config.toml").read_text(), root)
            saved = home / "qwen.models.json"
            saved.write_text(json.dumps({"models": []}), encoding="utf-8")
            install_profile(catalog, home)
            self.assertEqual(json.loads(saved.read_text()), catalog)
            self.assertTrue(list(home.glob("qwen.models.json.qengine-*.bak")))
            self.assertEqual((home / "config.toml").read_text(), root)

    def test_qwen4_catalog(self):
        c, aliases = model_catalog("qwen4", QWEN4_RULES, 1048576)
        self.assertEqual([m["slug"] for m in c["models"]],
                         ["qwen4", "qwen4-off", "qwen4-low", "qwen4-medium", "qwen4-high", "qwen4-xhigh", "qwen4-max"])
        self.assertEqual(c["models"][0]["default_reasoning_level"], "xhigh")
        self.assertEqual([x["effort"] for x in c["models"][0]["supported_reasoning_levels"]],
                         ["none", "low", "medium", "high", "xhigh", "max"])
        self.assertTrue(all(m["max_context_window"] == 1048576 for m in c["models"]))
        self.assertTrue(all(m["auto_compact_token_limit"] < 1048576 for m in c["models"]))
        self.assertEqual(aliases["qwen4-off"], "none")
        self.assertFalse(c["models"][0]["supports_reasoning_effort_updates"])

    def test_picker_lists_only_primary_for_both_qwen_families(self):
        for rules in (QWEN4_RULES, QWEN_RULES):
            catalog, aliases = model_catalog("qwen", rules, 1048576)
            visible = [m for m in catalog["models"] if m["visibility"] == "list"]
            self.assertEqual([m["slug"] for m in visible], ["qwen"])
            self.assertEqual([level["effort"] for level in visible[0]["supported_reasoning_levels"]],
                             ["none", "low", "medium", "high", "xhigh", "max"])
            hidden = {m["slug"]: m for m in catalog["models"] if m["visibility"] == "hide"}
            self.assertEqual(set(hidden), set(aliases))
            for slug, effort in aliases.items():
                self.assertTrue(hidden[slug]["supported_in_api"])
                self.assertEqual(hidden[slug]["default_reasoning_level"], effort)
            with tempfile.TemporaryDirectory() as d:
                home = Path(d)
                install_profile(catalog, home)
                saved = json.loads((home / "qwen.models.json").read_text())
                self.assertEqual(saved, catalog)

    def test_refresh_migrates_alias_and_preserves_provider_options(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            catalog, _ = model_catalog("test-qwen", QWEN4_RULES, 1048576)
            (home / "qwen.config.toml").write_text(
                'model = "test-qwen-low"\nmodel_reasoning_summary = "detailed"\n'
                'hide_agent_reasoning = true\n[model_providers.qengine_local]\n'
                'stream_idle_timeout_ms = 170000\nrequest_max_retries = 2\n')
            _, path = install_profile(catalog, home)
            first = path.read_bytes()
            install_profile(catalog, home)
            self.assertEqual(path.read_bytes(), first)
            data = tomllib.loads(first.decode())
            self.assertEqual(data["model"], "test-qwen")
            self.assertEqual(data["model_reasoning_effort"], "low")
            self.assertEqual(data["plan_mode_reasoning_effort"], "low")
            self.assertEqual(data["model_reasoning_summary"], "detailed")
            self.assertTrue(data["hide_agent_reasoning"])
            provider = data["model_providers"]["qengine_local"]
            self.assertEqual(provider["request_max_retries"], 2)
            self.assertEqual(provider["stream_idle_timeout_ms"], 170000)

    def test_refresh_removes_retired_summary_override_from_named_profile(self):
        catalog, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
        for stale_value in ("true", "false"):
            for summary in (None, "auto", "concise", "detailed", "none"):
                with self.subTest(stale_value=stale_value, summary=summary):
                    with tempfile.TemporaryDirectory() as d:
                        home = Path(d)
                        profile = home / "qwen.config.toml"
                        original = f'model_supports_reasoning_summaries = {stale_value}\n'
                        if summary is not None:
                            original += f'model_reasoning_summary = "{summary}"\n'
                        original += '[agents]\nmax_concurrent_threads_per_session = 15\n'
                        profile.write_text(original, encoding="utf-8")
                        root = home / "config.toml"
                        root.write_text('suppress_unstable_features_warning = false\n', encoding="utf-8")
                        root_before = root.read_bytes()
                        install_profile(catalog, home)
                        config = tomllib.loads(profile.read_text(encoding="utf-8"))
                        self.assertNotIn("model_supports_reasoning_summaries", config)
                        self.assertEqual(config["model_reasoning_summary"], summary or "auto")
                        self.assertEqual(config["agents"]["max_concurrent_threads_per_session"], 15)
                        self.assertEqual(root.read_bytes(), root_before)
                        models = json.loads((home / "qwen.models.json").read_text(encoding="utf-8"))["models"]
                        self.assertTrue(models[0]["supports_reasoning_summaries"])
                        self.assertTrue(models[0]["supports_reasoning_summary_parameter"])
                        self.assertEqual(models[0]["default_reasoning_summary"], "auto")
                        self.assertTrue(config["features"]["code_mode_only"])
                        backups = list(home.glob("qwen.config.toml.qengine-*.bak"))
                        self.assertEqual(len(backups), 1)
                        self.assertEqual(backups[0].read_text(encoding="utf-8"), original)
                        before = profile.read_bytes()
                        install_profile(catalog, home)
                        self.assertEqual(profile.read_bytes(), before)
                        self.assertEqual(list(home.glob("qwen.config.toml.qengine-*.bak")), backups)

    def test_refresh_removes_retired_summary_override_imported_from_legacy_profile(self):
        catalog, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
        for modern_exists in (False, True):
            with self.subTest(modern_exists=modern_exists):
                with tempfile.TemporaryDirectory() as d:
                    home = Path(d)
                    root = home / "config.toml"
                    root.write_text(
                        '[profiles.qwen]\nmodel_supports_reasoning_summaries = true\n'
                        'model_reasoning_summary = "detailed"\n'
                        '[profiles.other]\nmodel_reasoning_summary = "concise"\n',
                        encoding="utf-8")
                    if modern_exists:
                        (home / "qwen.config.toml").write_text(
                            'model_reasoning_summary = "none"\n', encoding="utf-8")
                    _, profile = install_profile(catalog, home)
                    config = tomllib.loads(profile.read_text(encoding="utf-8"))
                    self.assertNotIn("model_supports_reasoning_summaries", config)
                    self.assertEqual(config["model_reasoning_summary"], "none" if modern_exists else "detailed")
                    self.assertEqual(tomllib.loads(root.read_text(encoding="utf-8"))["profiles"],
                                     {"other": {"model_reasoning_summary": "concise"}})
                    self.assertTrue(list(home.glob("config.toml.qengine-*.bak")))

    def test_refresh_migrates_every_fixed_alias_and_preserves_flexible_efforts(self):
        catalog, aliases = model_catalog("qwen4", QWEN4_RULES, 1048576)
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            profile = home / "qwen.config.toml"
            saved = home / "qwen.models.json"
            for slug, effort in aliases.items():
                old_catalog = {"models": [dict(m, visibility="list") for m in catalog["models"]]}
                saved.write_text(json.dumps(old_catalog), encoding="utf-8")
                profile.write_text(f'model = "{slug}"\nmodel_reasoning_effort = "xhigh"\n'
                                   'plan_mode_reasoning_effort = "high"\n', encoding="utf-8")
                install_profile(catalog, home)
                config = tomllib.loads(profile.read_text())
                self.assertEqual(config["model"], "qwen4")
                self.assertEqual(config["model_reasoning_effort"], effort)
                self.assertEqual(config["plan_mode_reasoning_effort"], effort)
                self.assertEqual(json.loads(saved.read_text()), catalog)
                before = profile.read_bytes()
                install_profile(catalog, home)
                self.assertEqual(profile.read_bytes(), before)
            profile.write_text('model = "qwen4"\nmodel_reasoning_effort = "medium"\n'
                               'plan_mode_reasoning_effort = "max"\n', encoding="utf-8")
            install_profile(catalog, home)
            config = tomllib.loads(profile.read_text())
            self.assertEqual(config["model_reasoning_effort"], "medium")
            self.assertEqual(config["plan_mode_reasoning_effort"], "max")

    def test_mixed_replica_catalogs_do_not_reveal_hidden_aliases(self):
        current, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
        old = {"models": [dict(m, visibility="list") for m in current["models"]]}
        for catalogs in ([old, current], [current, old]):
            merged = merge_replica_catalogs(catalogs)
            self.assertEqual(merged, current)
        self.assertTrue(all(m["visibility"] == "list" for m in old["models"]))

    def test_replica_transport_capability_intersection(self):
        old, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
        new = dict(old, supports_websockets=True, supports_prefill_only=True)
        ws_only = dict(old, supports_websockets=True, supports_prefill_only=False)
        self.assertEqual(merge_replica_catalogs([old, old]), old)
        self.assertEqual(merge_replica_catalogs([new, new]), new)
        mixed = merge_replica_catalogs([new, old])
        self.assertFalse(mixed["supports_websockets"])
        self.assertFalse(mixed["supports_prefill_only"])
        mixed = merge_replica_catalogs([new, ws_only])
        self.assertTrue(mixed["supports_websockets"])
        self.assertFalse(mixed["supports_prefill_only"])

    def test_qwen38_and_openai_list(self):
        c, aliases = model_catalog("qwen38", QWEN_RULES, 262144)
        self.assertIn("qwen38-medium", aliases)
        self.assertIn("qwen38-high", aliases)
        self.assertIn("qwen38-max", aliases)
        result = openai_list(c, {"max_model_len": 262144, "kv_pool_tokens": 900000})
        self.assertEqual(result["object"], "list")
        self.assertEqual(len(result["data"]), len(c["models"]))
        self.assertTrue(all(m["max_model_len"] == 262144 for m in result["data"]))

    def test_fixed_alias_precedence(self):
        _, aliases = model_catalog("qwen4", QWEN4_RULES, 1048576)
        body = {"model": "qwen4-low", "reasoning_effort": "xhigh",
                "reasoning": {"effort": "xhigh", "summary": "auto"}}
        routed = route_model(body, aliases)
        self.assertEqual(routed["chat_template_kwargs"]["reasoning_effort"], "low")
        self.assertEqual(routed["reasoning"]["effort"], "low")
        self.assertEqual(body["reasoning"]["effort"], "xhigh")
        off = route_model(dict(body, model="qwen4-off"), aliases)
        self.assertFalse(off["enable_thinking"])
        base = dict(body, model="qwen4")
        self.assertIs(route_model(base, aliases), base)

    def test_budget_presets_survive_native_template_mapping(self):
        from codex_guard import reasoning_limit
        for rules in (QWEN4_RULES, QWEN_RULES):
            _, aliases = model_catalog("q", rules, 1048576)
            for effort, native, budget in (
                    ("low", "low", 4096),
                    ("medium", "high" if rules is QWEN4_RULES else "medium", 8192),
                    ("high", "high" if rules is QWEN4_RULES else "xhigh", 16384),
                    ("xhigh", "xhigh", 32768),
                    ("max", "xhigh", 65536)):
                routed = route_model({"model": "q-" + effort, "reasoning_effort": "low"}, aliases)
                raw = routed["reasoning_effort"]
                kw = rules.client_effort(dict(routed["chat_template_kwargs"]))
                self.assertEqual(rules.level(kw["reasoning_effort"]), native)
                self.assertEqual(reasoning_limit(raw), budget)

    def test_responses_preset_output_limits(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        c, aliases = model_catalog("q", QWEN4_RULES, 1048576)
        seen = []

        async def chat(req):
            seen.append(await req.json())
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        app = FastAPI()
        install_responses(app, chat, "q", models={m["slug"] for m in c["models"]},
                          model_aliases=aliases, default_effort="xhigh")
        with patch.dict(os.environ, {}, clear=True), TestClient(app) as client:
            for effort in ("none", "low", "medium", "high", "xhigh", "max"):
                slug = "q-" + ("off" if effort == "none" else effort)
                limit = 262144 if effort == "max" else 131072
                for model, wire_effort in (("q", effort), (slug, "low")):
                    response = client.post("/v1/responses", json={
                        "model": model, "input": "Implement a test", "reasoning": {"effort": wire_effort}})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(seen[-1]["reasoning_effort"], effort)
                    self.assertEqual(seen[-1]["max_tokens"], limit)
            response = client.post("/v1/responses", json={
                "model": "q-max", "input": "Implement a test", "max_output_tokens": 9000})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(seen[-1]["max_tokens"], 9000)
            self.assertEqual(seen[-1]["reasoning_effort"], "max")

    def test_replicas_use_smallest_window(self):
        a, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
        b, _ = model_catalog("qwen4", QWEN4_RULES, 655360)
        b["models"].pop()
        merged = merge_replica_catalogs([a, b])
        self.assertEqual(len(merged["models"]), 6)
        self.assertTrue(all(m["context_window"] == 655360 for m in merged["models"]))
        self.assertEqual(a["models"][0]["context_window"], 1048576)

    def test_profile_migration_and_refresh(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "config.toml").write_text('profile = "qwen"\nmodel = "other"\n[profiles.qwen]\napproval_policy = "on-request"\n[profiles.other]\nmodel = "other"\n[mcp_servers.example]\ncommand = "example"\n', encoding="utf-8")
            c, _ = model_catalog("qwen4", QWEN4_RULES, 1048576)
            main, path = install_profile(c, home)
            config = tomllib.loads(path.read_text())
            self.assertEqual(config["model"], "qwen4")
            self.assertEqual(config["model_reasoning_effort"], "xhigh")
            self.assertEqual(config["model_reasoning_summary"], "auto")
            self.assertEqual(config["model_context_window"], 1048576)
            self.assertEqual(config["approval_policy"], "on-request")
            self.assertEqual(config["model_providers"]["qengine_local"]["wire_api"], "responses")
            self.assertFalse(config["model_providers"]["qengine_local"]["requires_openai_auth"])
            self.assertEqual(json.loads(Path(config["model_catalog_json"]).read_text())["models"], c["models"])
            root = tomllib.loads((home / "config.toml").read_text())
            self.assertNotIn("profile", root)
            self.assertNotIn("qwen", root["profiles"])
            self.assertIn("other", root["profiles"])
            self.assertIn("example", root["mcp_servers"])
            self.assertTrue(list(home.glob("config.toml.qengine-*.bak")))
            path.write_text(path.read_text() + '\n[some_user_preferences]\nvalue = "preserve"\n')
            smaller, _ = model_catalog("qwen4", QWEN4_RULES, 655360)
            install_profile(smaller, home)
            refreshed = tomllib.loads(path.read_text())
            self.assertEqual(refreshed["model_context_window"], 655360)
            self.assertEqual(refreshed["some_user_preferences"]["value"], "preserve")
            self.assertTrue(list(home.glob("qwen.config.toml.qengine-*.bak")))

    def test_profile_rejects_bad_catalog_and_remote_url(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                install_profile({"models": []}, d)
            self.assertFalse((Path(d) / "qwen.config.toml").exists())
        with self.assertRaises(ValueError):
            local_base("https://example.com/v1")

    def test_responses_model_not_found(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        async def chat(req):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        app = FastAPI()
        install_responses(app, chat, "qwen4", models={"qwen4", "qwen4-low"})
        with TestClient(app) as client:
            for path in ("/v1/responses", "/v1/responses/compact"):
                result = client.post(path, json={"model": "not-loaded", "input": "hi"})
                self.assertEqual(result.status_code, 404)
                self.assertEqual(result.json()["error"]["code"], "model_not_found")
            result = client.post("/v1/responses", json={"model": "qwen4-low", "input": "hi"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["model"], "qwen4-low")

if __name__ == "__main__":
    unittest.main()
