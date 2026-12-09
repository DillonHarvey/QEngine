"""Drive the app-server goal RPC used by the Codex TUI; wait for actual goal completion."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
import tomllib


def exercise_app_server(codex, project, settings, timeout, *, synthetic_home=None, goal=True):
    # app-server has no --profile flag. Use the live local provider and catalog from
    # the generated profile; root user permissions and MCP configuration still apply.
    home = synthetic_home or Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    profile = tomllib.loads((home / "qwen.config.toml").read_text(encoding="utf-8"))
    provider = profile["model_providers"]["qengine_local"]
    overrides = {key: profile[key] for key in ("model", "model_provider", "model_catalog_json",
                 "model_reasoning_effort", "model_reasoning_summary", "model_context_window",
                 "model_auto_compact_token_limit", "web_search") if key in profile}
    overrides.update({"model_providers.qengine_local." + key: provider[key] for key in
                      ("name", "wire_api", "requires_openai_auth", "supports_websockets", "base_url")})
    flags = [arg for key, value in overrides.items() for arg in ("-c", key + "=" + json.dumps(value))]
    proc = subprocess.Popen([codex, "app-server", "--stdio", "--enable", "goals", "--enable", "code_mode",
                             "--enable", "code_mode_only", "--enable", "code_mode_host",
                             "--enable", "code_mode_tool_search", *flags, *settings],
                            cwd=project, env=dict(os.environ, CODEX_HOME=str(home)), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    incoming = queue.Queue()

    def reader():
        for line in proc.stdout:
            incoming.put(json.loads(line))
        incoming.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    pending_notifications = []

    def send(method, params, request_id=None):
        payload = {"method": method, "params": params}
        if request_id is not None:
            payload["id"] = request_id
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

    def read():
        message = incoming.get(timeout=max(0.01, deadline - time.monotonic()))
        if message is None:
            raise RuntimeError("Codex app-server ended before the goal completed")
        if "id" in message and "method" in message:
            # This synthetic task never needs an elevated permission or connector approval.
            raise RuntimeError("Goal requested user interaction: " + message["method"])
        return message

    def result(request_id):
        while True:
            message = read()
            if message.get("id") == request_id:
                if "error" in message:
                    raise RuntimeError("Goal RPC failed: " + str(message["error"].get("code")))
                return message["result"]
            pending_notifications.append(message)

    try:
        send("initialize", {"clientInfo": {"name": "qengine_acceptance", "version": "1"},
                            "capabilities": {"experimentalApi": True}}, 1)
        result(1)
        send("initialized", {})
        send("thread/start", {"cwd": str(project), "environments": [], "sandbox": "read-only"}, 2)
        thread_id = result(2)["thread"]["id"]
        if not goal:
            send("turn/start", {"threadId": thread_id, "input": [{"type": "text", "text": "Check the JavaScript host."}]}, 3)
        else:
            send("thread/goal/set", {"threadId": thread_id, "objective":
                 "Compute 23 times 17 using JavaScript, report the result and mark this goal complete."}, 3)
        result(3)
        complete = correct = False
        answer = ""
        while not (complete and correct):
            note = pending_notifications.pop(0) if pending_notifications else read()
            params = note.get("params", {})
            if params.get("threadId") != thread_id:
                continue
            if note.get("method") == "thread/goal/updated":
                status = params["goal"]["status"]
                if status in {"blocked", "paused", "budgetLimited"}:
                    raise AssertionError("Goal stopped: " + status)
                complete = status == "complete"
            if note.get("method") == "item/completed":
                item = params["item"]
                if item.get("type") == "agentMessage":
                    answer = item.get("text", "")
                    correct |= "391" in answer
            if note.get("method") == "turn/completed":
                if params["turn"]["status"] != "completed":
                    raise AssertionError("App-server turn failed")
                if not goal:
                    return answer
        return answer
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=6)
        thread.join(timeout=2)
        proc.stdout.close()
