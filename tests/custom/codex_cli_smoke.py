"""Real Codex client and JS host against QEngine's HTTP adapter with scripted inference."""
import argparse
from contextlib import contextmanager
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_models import model_catalog
from codex_profile import install_profile
from codex_responses import install_responses
from think_budget import QWEN4_RULES
from codex_live_goal import exercise_app_server
from codex_nested_fixture import NestedFixture

VERSION = "0.174.0"
SCRIPT = '// @exec: {"yield_time_ms": 1}\ntext("begin"); await new Promise(r => setTimeout(r, 500));\nconst name = "QEngine"; text(name + "_" + (19 * 7));'
RESULT = "QEngine_133"
FINAL = "Verified the host result."


def sanitized_shape(body):
    """Structural captures omit source paths, environment, instructions and tool arguments."""
    def tool(t):
        result = {k: t[k] for k in ("type", "execution", "name", "namespace", "format") if k in t}
        if "tools" in t:
            result["tools"] = [tool(x) for x in t["tools"]]
        if t.get("name") == "wait" and "parameters" in t:
            result["parameters"] = t["parameters"]
        return result

    return {
        "keys": sorted(body),
        "model": body["model"],
        "stream": body.get("stream"),
        "tools": [tool(t) for t in body.get("tools", [])],
        "input": [
            {**{k: item[k] for k in ("type", "role", "name", "namespace") if k in item},
             **({"tools": [tool(t) for t in item["tools"]]} if "tools" in item else {}),
             **({"call_id": item["call_id"] if item["call_id"] in ("call_cli_smoke", "call_cli_wait", "call_nested_1", "call_nested_2", "call_nested_3")
                 else "<other>"} if "call_id" in item else {})}
            for item in body["input"]
        ],
    }


def stream(delta, finish):
    async def chunks():
        for choice in ({"delta": delta, "finish_reason": None}, {"delta": {}, "finish_reason": finish}):
            yield "data: " + json.dumps({"choices": [choice]}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(chunks(), media_type="text/event-stream")


@contextmanager
def isolated_temp():
    # The real app-server can briefly leave a plugin clone child behind at
    # shutdown. Retry cleanup of this disposable directory, not the test.
    temp = tempfile.TemporaryDirectory(prefix="qe-codex-smoke-")
    try:
        yield temp.name
    finally:
        for attempt in range(50):
            try:
                # TemporaryDirectory also clears read-only Git pack attributes
                # on Windows; plain shutil.rmtree does not.
                temp.cleanup()
                break
            except FileNotFoundError:
                break
            except OSError:
                if attempt == 49:
                    raise
                time.sleep(.2)


def smoke(codex, expected_version=VERSION, capture=None, no_environment=False, goal=False, prompt_fixture=None, nested=False, websocket=False):
    executable = shutil.which(codex)
    if not executable:
        raise RuntimeError("Codex CLI not found: " + codex)
    version = subprocess.check_output([executable, "--version"], text=True).strip().split()[-1]
    if version != expected_version:
        raise RuntimeError(f"Expected Codex {expected_version}, found {version}")

    app = FastAPI()
    captures, steps, requests = [], [], []
    delegated = NestedFixture() if nested else None
    catalog, _ = model_catalog("qwen-smoke", QWEN4_RULES, 131072, tool_mode="code_mode_only")
    catalog["supports_websockets"] = websocket

    @app.middleware("http")
    async def capture_request(request: Request, call_next):
        if request.method == "POST" and request.url.path == "/v1/responses":
            body = await request.json()
            shape = sanitized_shape(body)
            if delegated:
                scope = delegated.scope(request.headers)
                shape["thread"] = "parent" if delegated.root_scope in (None, scope) else "child"
            captures.append(shape)
            if prompt_fixture:
                requests.append(body)
        return await call_next(request)

    async def inference(request):
        body = await request.json()
        if delegated:
            return await delegated.generate(request, body, steps, stream, FINAL)
        outputs = [m for m in body["messages"] if m["role"] == "tool"]
        if not steps:
            spec = next(t["function"] for t in body["tools"]
                        if "Run JavaScript" in t["function"].get("description", ""))
            steps.append("custom")
            script = SCRIPT
            if goal:
                script = ('const t = ALL_TOOLS.find(t => t.name === "update_goal" || t.name.endsWith("__update_goal"));'
                          'text(23 * 17); text(await tools[t.name]({status:"complete"}));')
            call = {"index": 0, "id": "call_cli_smoke", "type": "function",
                    "function": {"name": spec["name"], "arguments": json.dumps({"input": script})}}
            delta = {"tool_calls": [call]}
            if not (no_environment or goal):
                delta.update(content="Preparing a JavaScript check.", phase="commentary")
            return stream(delta, "tool_calls")
        if len(steps) == 1 and outputs and outputs[-1]["tool_call_id"] == "call_cli_smoke":
            if goal:
                assert "391" in json.dumps(outputs[-1]["content"]), "Real host did not compute the goal result"
                steps.append("goal")
                return stream({"content": "391. " + FINAL}, "stop")
            output = outputs[-1]["content"]
            cell = re.search(r"Script running with cell ID ([^\s]+)", output)
            assert cell, "Real host did not yield"
            wait = next(t["function"]["name"] for t in body["tools"]
                        if "cell_id" in t["function"].get("parameters", {}).get("properties", {}))
            steps.append("wait")
            call = {"index": 0, "id": "call_cli_wait", "type": "function",
                    "function": {"name": wait, "arguments": json.dumps({"cell_id": cell[1]})}}
            delta = {"tool_calls": [call]}
            if not no_environment:
                delta.update(content="The host yielded a cell; the result is pending.", phase="partial_answer")
            return stream(delta, "tool_calls")
        if (len(steps) == 2 and outputs and outputs[-1]["tool_call_id"] == "call_cli_wait"
                and RESULT in json.dumps(outputs[-1]["content"])):
            steps.append("replay")
            return stream({"content": FINAL, "phase": "final_answer"}, "stop")
        raise AssertionError("Missing or incorrect real host output")

    install_responses(app, inference, "qwen-smoke", models={"qwen-smoke"})

    with isolated_temp() as temp, socket.socket() as sock:
        project, home = Path(temp) / "project", Path(temp) / "home"
        project.mkdir()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        install_profile(catalog, home, f"http://127.0.0.1:{port}/v1")
        env = dict(os.environ, CODEX_HOME=str(home))
        # The fixture uses a fresh config, ordinary read-only permissions, and an HTTP provider.
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 8
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.025)
            if not server.started:
                raise RuntimeError("CPU HTTP server failed to start")
            if no_environment or goal or delegated:
                settings = delegated.settings(temp) if delegated else []
                answer = exercise_app_server(executable, project, settings, 90, synthetic_home=home, goal=goal)
                run = subprocess.CompletedProcess([], 0, answer, "")
            else:
                run = subprocess.run(
                    [executable, "exec", "--profile", "qwen", "--sandbox", "read-only", "--ephemeral",
                     "--skip-git-repo-check", "--json", "-"], input="Check the JavaScript host.",
                    cwd=project, env=env, capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=120,
                )
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/codex/diagnostics", timeout=5) as response:
                metrics = json.load(response)
        finally:
            server.should_exit = True
            thread.join(5)
        if capture:
            Path(capture).write_text(json.dumps({"version": version, "requests": captures}, indent=2) + "\n",
                                     encoding="utf-8")
        if prompt_fixture:
            Path(prompt_fixture).write_text(json.dumps(requests, ensure_ascii=False), encoding="utf-8")
        expected_steps = ["custom", "goal"] if goal else ["custom", "wait", "replay"]
        if delegated:
            expected_steps = delegated.expected
        if run.returncode or steps != expected_steps or FINAL not in run.stdout:
            # The test uses an isolated synthetic workspace and CODEX_HOME.
            raise AssertionError(f"CLI exit={run.returncode} steps={steps}\n{run.stdout[-1500:]}\n{run.stderr[-2000:]}")
        observed = {key: metrics[key] for key in ("native_js_calls", "first_attempt_native_calls", "bridge_calls",
                    "invalid_tool_attempts", "tool_retries", "stream_failures", "stream_disconnects", "validated_calls")}
        expected_native = 3 if delegated else 1
        expected_calls = 3 if delegated else (1 if goal else 2)
        assert observed == dict(native_js_calls=expected_native, first_attempt_native_calls=expected_native, bridge_calls=0,
                                invalid_tool_attempts=0, tool_retries=0, stream_failures=0,
                                stream_disconnects=0, validated_calls=expected_calls), observed
        if websocket:
            assert metrics["websocket_connections"] >= 1, metrics
            assert metrics["websocket_requests"] >= 3, metrics
            assert metrics["websocket_continuations"] >= 1, metrics
            assert metrics["websocket_errors"] == 0, metrics
        print(f"Codex {version}: real host completed {steps}, returned the final answer. {observed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--expect-version", default=VERSION)
    parser.add_argument("--capture", help="write sanitized structural request captures")
    parser.add_argument("--no-environment", action="store_true", help="exercise a read-only app-server thread without filesystem environments")
    parser.add_argument("--goal", action="store_true", help="exercise the public thread/goal/set app-server flow")
    parser.add_argument("--prompt-fixture", help="transient isolated synthetic smoke requests for local token counts")
    parser.add_argument("--nested", action="store_true", help="discover and call a real fixture MCP, then spawn and await a Codex child")
    parser.add_argument("--websocket", action="store_true", help="require native Responses WebSocket continuation")
    args = parser.parse_args()
    smoke(args.codex, args.expect_version, args.capture, args.no_environment, args.goal, args.prompt_fixture, args.nested, args.websocket)
