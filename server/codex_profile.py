"""Refresh the user's named Codex profile from a ready local QEngine instance.

Only the qwen profile, its catalog, and (when present) the obsolete qwen
legacy profile are modified. No login credentials or permissions are changed.
"""
import argparse
import copy
from collections.abc import Mapping
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

import tomlkit

PROVIDER = "qengine_local"
DEFAULT_BASE = "http://127.0.0.1:8080/v1"
MAX_CATALOG = 8 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_base(base):
    base = base.rstrip("/")
    u = urllib.parse.urlsplit(base)
    if (u.scheme != "http" or u.hostname not in {"localhost", "127.0.0.1", "::1"}
            or u.username is not None or u.password is not None or u.query or u.fragment or u.path != "/v1"):
        raise ValueError("expected a local HTTP QEngine base URL ending in /v1")
    return base


def fetch_catalog(base):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    url = local_base(base) + "/codex/models"
    with opener.open(url, timeout=3) as response:
        raw = response.read(MAX_CATALOG + 1)
    if len(raw) > MAX_CATALOG:
        raise ValueError("catalog is too large")
    return json.loads(raw)


def checked_models(catalog):
    if not isinstance(catalog, dict) or not isinstance(catalog.get("models"), list) or not catalog["models"]:
        raise ValueError("missing Codex model catalog")
    slugs = set()
    for m in catalog["models"]:
        if not isinstance(m, dict):
            raise ValueError("invalid model entry")
        slug = m.get("slug")
        window = m.get("context_window")
        compact = m.get("auto_compact_token_limit")
        levels = m.get("supported_reasoning_levels")
        if (not isinstance(slug, str) or not slug or slug in slugs
                or type(window) is not int or window <= 0
                or type(compact) is not int or not 0 < compact < window
                or not isinstance(levels, list)
                or m.get("default_reasoning_level") not in [l.get("effort") for l in levels if isinstance(l, dict)]):
            raise ValueError("invalid model identifier, context window, or reasoning metadata")
        slugs.add(slug)
    return sorted(catalog["models"], key=lambda m: int(m.get("priority", 99)))


def atomic_text(path, text, backup=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    if backup and path.exists():
        dest = path.with_name(path.name + ".qengine-" + str(time.time_ns()) + ".bak")
        shutil.copy2(path, dest)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)



def configure_web_search(profile, base):
    """Register a host-owned, local search tool without changing global MCP settings."""
    from codex_searxng import DEFAULT_URL, local_base as searxng_base

    name = "qengine_searxng"
    servers = profile.get("mcp_servers", {})
    configured = os.environ.get("QE_SEARXNG_URL")
    # Keep disposable/ephemeral test profiles isolated unless explicitly requested.
    if urllib.parse.urlsplit(base).port != 8080 and not configured and name not in servers:
        return
    endpoint = searxng_base(configured or DEFAULT_URL)
    if "mcp_servers" not in profile:
        profile["mcp_servers"] = tomlkit.table()
    servers = profile["mcp_servers"]
    if name not in servers:
        servers[name] = tomlkit.table()
    entry = servers[name]
    script = Path(__file__).resolve().with_name("codex_searxng.py")
    entry["command"] = sys.executable
    entry["args"] = [str(script), "--base-url", endpoint]
    if "enabled" not in entry:
        entry["enabled"] = True
    if "tool_timeout_sec" not in entry:
        entry["tool_timeout_sec"] = 30


def install_profile(catalog, home, base=DEFAULT_BASE):
    base = local_base(base)
    models = checked_models(catalog)
    primary = models[0]
    home = Path(home).expanduser().resolve()
    profile_path = home / "qwen.config.toml"
    catalog_path = home / "qwen.models.json"
    root_path = home / "config.toml"

    # Parse first, so a malformed existing file cannot be silently overwritten.
    root = tomlkit.parse(root_path.read_text(encoding="utf-8")) if root_path.exists() else None
    legacy = root.get("profiles", {}).get("qwen") if root is not None else None
    profile = tomlkit.parse(profile_path.read_text(encoding="utf-8")) if profile_path.exists() else tomlkit.document()
    # Modern named profiles supersede the old inline [profiles.qwen] table.
    # Preserve non-managed preferences, favoring the existing modern profile.
    if legacy is not None:
        for key, value in legacy.items():
            if key not in profile:
                profile.add(key, copy.deepcopy(value))

    # Modern Codex obtains summary capability from the model catalog, not this
    # retired TOML override. Remove it after importing any legacy qwen settings
    # so neither an existing named profile nor a legacy profile can retain it.
    # Preserve the user's independent model_reasoning_summary preference.
    if "model_supports_reasoning_summaries" in profile:
        del profile["model_supports_reasoning_summaries"]

    # Migrate a formerly visible fixed-effort alias to the flexible primary model.
    # Both effort settings used to be overridden by the fixed slug on the server.
    selected = next((m for m in models if m["slug"] == profile.get("model")), primary)
    fixed = selected["default_reasoning_level"]
    primary_efforts = {level["effort"] for level in primary["supported_reasoning_levels"]}
    alias_slug = primary["slug"] + "-" + ("off" if fixed == "none" else fixed)
    if (selected["slug"] == alias_slug and selected.get("visibility") == "hide"
            and [level["effort"] for level in selected["supported_reasoning_levels"]] == [fixed]
            and fixed in primary_efforts):
        selected = primary
        profile["model_reasoning_effort"] = fixed
        profile["plan_mode_reasoning_effort"] = fixed
    efforts = {level["effort"] for level in selected["supported_reasoning_levels"]}
    for key in ("model_reasoning_effort", "plan_mode_reasoning_effort"):
        if profile.get(key) not in efforts:
            profile[key] = selected["default_reasoning_level"]
    for key, value in {
        "model": selected["slug"],
        "model_provider": PROVIDER,
        "model_context_window": primary["context_window"],
        "model_auto_compact_token_limit": primary["auto_compact_token_limit"],
        "model_catalog_json": catalog_path.as_posix(),
        "web_search": "disabled",
    }.items():
        profile[key] = value
    if "model_reasoning_summary" not in profile:
        profile["model_reasoning_summary"] = "auto"
    if "hide_agent_reasoning" not in profile:
        profile["hide_agent_reasoning"] = False

    # Scope Code Mode to Qwen, not the global config. The catalog is authoritative.
    mode = primary.get("tool_mode", "direct")
    if mode in ("code_mode", "code_mode_only"):
        if "features" not in profile:
            profile["features"] = tomlkit.table()
        features = profile["features"]
        inherited = root.get("features", {}) if root is not None else {}
        for key in ("code_mode", "code_mode_host"):
            current = features.get(key, inherited.get(key))
            if isinstance(current, Mapping):
                # Preserve structured options, including yield and namespace rules.
                if key not in features:
                    features[key] = copy.deepcopy(current)
                features[key]["enabled"] = True
            else:
                features[key] = True
        features["code_mode_only"] = mode == "code_mode_only"
        features["code_mode_tool_search"] = True

    if "model_providers" not in profile:
        profile["model_providers"] = tomlkit.table()
    if PROVIDER not in profile["model_providers"]:
        profile["model_providers"][PROVIDER] = tomlkit.table()
    provider = profile["model_providers"][PROVIDER]
    provider.update({
        "name": "QEngine (local Qwen)",
        "base_url": base,
        "wire_api": "responses",
        "requires_openai_auth": False,
        "supports_websockets": (catalog.get("supports_websockets") is True
                                and os.environ.get("QE_CODEX_WEBSOCKETS", "1") != "0"),
    })
    if "stream_idle_timeout_ms" not in provider:
        provider["stream_idle_timeout_ms"] = 900000

    configure_web_search(profile, base)
    profile_text = tomlkit.dumps(profile)
    tomlkit.parse(profile_text)
    atomic_text(catalog_path, json.dumps({"models": models}, ensure_ascii=False, indent=2) + "\n", backup=True)
    atomic_text(profile_path, profile_text, backup=True)
    # Migrate only the obsolete qwen entries; keep other providers, settings and profiles.
    if root is not None and (legacy is not None or root.get("profile") == "qwen"):
        if legacy is not None:
            del root["profiles"]["qwen"]
            if not root["profiles"]:
                del root["profiles"]
        if root.get("profile") == "qwen":
            del root["profile"]
        atomic_text(root_path, tomlkit.dumps(root), backup=True)
    return primary, profile_path


def refresh(base, home):
    catalog = fetch_catalog(base)
    primary, path = install_profile(catalog, home, base)
    print(f"[Codex] Updated {path}", flush=True)
    print(f"[Codex] {primary['slug']} | context {primary['context_window']:,} | "
          f"reasoning {primary['default_reasoning_level']} | summaries auto | "
          f"tools {primary.get('tool_mode', 'direct')}", flush=True)
    print("[Codex] Open a new terminal: codex --profile qwen  (then /model)", flush=True)
    if not (shutil.which("codex") or shutil.which("codex.cmd")):
        print("[Codex] CLI not found on PATH. Install it separately before using the profile.", flush=True)


def install_local_windows_profile(catalog, host, port):
    """Refresh the personal launcher endpoint, excluding swap workers on ephemeral ports."""
    if (host not in {"127.0.0.1", "localhost", "::1"} or port != 8080
            or os.environ.get("QENGINE_CODEX_AUTO_PROFILE", "1") == "0"):
        return
    try:
        home = os.environ.get("CODEX_HOME") or Path.home() / ".codex"
        address = "[::1]" if host == "::1" else host
        _, path = install_profile(catalog, home, f"http://{address}:{port}/v1")
        print(f"[Codex] Local model catalog and profile ready: {path}", flush=True)
    except (OSError, ValueError, TypeError, tomlkit.exceptions.TOMLKitError) as exc:
        print(f"[Codex] Local profile refresh failed: {exc}", file=sys.stderr, flush=True)


def launch_server(base, home, server_args, wait_seconds):
    u = urllib.parse.urlsplit(base)
    # Do not accidentally configure a profile from an unrelated server already on this port.
    try:
        with socket.create_connection((u.hostname, u.port or 80), timeout=1):
            raise RuntimeError(f"Port {u.port or 80} is already occupied; stop the existing server first")
    except OSError:
        pass
    app = Path(__file__).resolve().with_name("app.py")
    # The supervisor owns this refresh (possibly for a custom --home).
    child = subprocess.Popen([sys.executable, str(app), *server_args],
                             env=dict(os.environ, QENGINE_CODEX_AUTO_PROFILE="0"))
    deadline = time.monotonic() + wait_seconds
    last = None
    try:
        while child.poll() is None and time.monotonic() < deadline:
            try:
                refresh(base, home)
                break
            except (OSError, ValueError, urllib.error.URLError) as ex:
                last = ex
                time.sleep(2)
            except Exception as ex:
                print(f"[Codex] Profile update failed: {ex}", file=sys.stderr, flush=True)
                break
        else:
            if child.poll() is None:
                print(f"[Codex] Catalog not ready; run server/codex_profile.py manually after startup ({last})",
                      file=sys.stderr, flush=True)
        return child.wait()
    except KeyboardInterrupt:
        # The Windows child shares the console and receives Ctrl+C directly.
        # Give the native server its usual graceful shutdown and persistence path.
        try:
            return child.wait()
        except KeyboardInterrupt:
            child.terminate()
            return child.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--home", default=os.environ.get("CODEX_HOME") or str(Path.home() / ".codex"))
    ap.add_argument("--wait-seconds", type=int, default=1800)
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    base = local_base(args.base_url)
    if args.launch:
        rest = args.server_args
        if rest and rest[0] == "--":
            rest = rest[1:]
        return launch_server(base, args.home, rest, max(1, args.wait_seconds))
    if args.server_args:
        ap.error("server arguments require --launch")
    refresh(base, args.home)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
