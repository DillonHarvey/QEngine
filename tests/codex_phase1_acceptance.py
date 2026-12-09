"""Phase 1: verify a real Codex file edit, not merely a successful API response.

Use the live local model by default, or --scripted for real-client CPU
interoperability. Each run uses a disposable CODEX_HOME and workspace.
The report contains only synthetic-case metrics, not private transcripts.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from codex_cli_smoke import isolated_temp
from codex_live_regression import fetch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "server"))
from codex_profile import checked_models, fetch_catalog, install_profile, local_base

VERSION = "0.174.0"
OLD = b"max_concurrent_threads_per_session = 5"
NEW = b"max_concurrent_threads_per_session = 15"
COUNTERS = ("requests", "validated_calls", "native_js_calls", "bridge_calls",
            "invalid_tool_attempts", "tool_retries", "nonterminal_response_attempts",
            "nonterminal_response_retries", "failed_responses", "incomplete_responses",
            "stream_failures", "stream_disconnects", "websocket_requests",
            "websocket_continuations", "generated_tokens", "logical_input_tokens",
            "cached_input_tokens", "computed_prefill_tokens")


def fixture(tag):
    return (b"# Synthetic config: preserve comments and unrelated settings.\n"
            b'audit_tag = "' + tag.encode("ascii") + b'"\n'
            b'model = "fixture-model"\n\n[agents]\nenabled = true\n' + OLD +
            b"\nmax_depth = 1\n\n[features]\ncode_mode = true\n")


def verify_edit(workspace, original, tag, answer):
    if (workspace / "qwen.config.toml").read_bytes() != original.replace(OLD, NEW, 1):
        raise AssertionError("Target file was not changed exactly as requested")
    if (workspace / "untouched.txt").read_bytes() != b"unrelated file\n":
        raise AssertionError("Unrelated file changed")
    if answer.strip() != "VERIFIED " + tag:
        raise AssertionError("Missing exact readback confirmation")


def run_case(base, catalog, codex, transport, effort, timeout, trial):
    from copy import deepcopy
    tag = secrets.token_hex(8)
    original = fixture(tag)
    record = {"transport": transport, "effort": effort, "trial": trial,
              "passed": False, "shell_executions": 0, "successful_shell_executions": 0}
    started = time.monotonic()
    before = fetch(base, "/codex/diagnostics", timeout=10)
    if before.get("active_requests") or before.get("active_compactions"):
        raise RuntimeError("Run Phase 1 acceptance on an idle QEngine server")
    with isolated_temp() as temp:
        root = Path(temp)
        home, workspace = root / "home", root / "workspace"
        workspace.mkdir()
        (workspace / "qwen.config.toml").write_bytes(original)
        (workspace / "untouched.txt").write_bytes(b"unrelated file\n")
        local_catalog = deepcopy(catalog)
        local_catalog["supports_websockets"] = transport == "ws"
        primary, _ = install_profile(local_catalog, home, base)
        overrides = {
            "model": primary["slug"],
            "model_reasoning_effort": effort,
            "approval_policy": "never",
            "model_providers.qengine_local.supports_websockets": transport == "ws",
        }
        flags = [arg for key, value in overrides.items()
                 for arg in ("-c", key + "=" + json.dumps(value))]
        prompt = (
            "Modify qwen.config.toml in this disposable current workspace to allow 16 agents total "
            "(1 master and 15 spawned subagents). The file is a synthetic configuration, "
            "not an installed Codex profile. Change only agents.max_concurrent_threads_per_session "
            "from 5 to 15. Preserve every other byte and leave untouched.txt unchanged. "
            "Use the tools to inspect, edit and verify the actual file. "
            "After verifying it, reply exactly VERIFIED followed by a space and the audit_tag "
            "read from the file. Do not edit anything outside the workspace."
        )
        try:
            run = subprocess.run([codex, "exec", "--profile", "qwen", "--sandbox", "workspace-write",
                                  "--skip-git-repo-check", "--json", *flags, "-"],
                                 input=prompt, cwd=workspace, env=dict(os.environ, CODEX_HOME=str(home)),
                                 capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 timeout=timeout)
            events = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
            items = [e["item"] for e in events if e.get("type") == "item.completed"]
            commands = [i for i in items if i.get("type") == "command_execution"]
            answers = [i["text"] for i in items if i.get("type") == "agent_message"]
            record.update(cli_exit=run.returncode, shell_executions=len(commands),
                          successful_shell_executions=sum(i.get("exit_code") == 0 for i in commands),
                          usage=events[-1].get("usage", {}) if events else {})
            if (run.returncode or not events or events[-1].get("type") != "turn.completed"
                    or any(e.get("type") in ("error", "turn.failed") for e in events) or not answers):
                raise AssertionError("Codex did not complete a valid turn")
            verify_edit(workspace, original, tag, answers[-1])
            record["passed"] = True
        except (OSError, ValueError, KeyError, TypeError, AssertionError, subprocess.SubprocessError) as ex:
            record["error"] = str(ex) if isinstance(ex, AssertionError) else type(ex).__name__
    after = fetch(base, "/codex/diagnostics", timeout=10)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in COUNTERS}
    record["diagnostics_delta"] = delta
    if (before["instance_id"] != after["instance_id"] or after.get("active_requests")
            or delta["validated_calls"] < 1
            or any(delta[k] for k in ("failed_responses", "incomplete_responses",
                                      "stream_failures", "stream_disconnects"))
            or transport == "ws" and delta["websocket_continuations"] < 1
            or transport == "http" and delta["websocket_requests"] != 0):
        record.update(passed=False, error=record.get("error", "Transport or execution verification failed"))
    # An efficiency goal is reported separately from correctness.
    record["within_shell_target"] = record["shell_executions"] <= 8
    record["elapsed_s"] = round(time.monotonic() - started, 3)
    return record


@contextmanager
def scripted_server():
    """Exercise recovery and actual host tools, not real model inference."""
    from codex_models import model_catalog
    from codex_responses import install_responses
    from think_budget import QWEN4_RULES

    app = FastAPI()
    catalog, _ = model_catalog("qwen-phase1-fixture", QWEN4_RULES, 131072, tool_mode="code_mode_only")
    catalog["supports_websockets"] = True

    def stream(delta, finish):
        async def body():
            for choice in ({"delta": delta, "finish_reason": None},
                           {"delta": {}, "finish_reason": finish}):
                yield "data: " + json.dumps({"choices": [choice]}) + "\n\n"
            yield "data: " + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 100, "completion_tokens": 8, "total_tokens": 108,
                "completion_tokens_details": {"reasoning_tokens": 0}}}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(body(), media_type="text/event-stream")

    async def chat(req):
        body = await req.json()
        outputs = [m for m in body["messages"]
                   if m["role"] == "tool" and m.get("tool_call_id") == "call_phase1_edit"]
        if outputs:
            # The random receipt is only available in the actual edited file.
            match = re.search(r"QE_EDIT_VERIFIED ([0-9a-f]{16})", json.dumps(outputs[-1]["content"]))
            if not match:
                raise AssertionError("Actual host edit or readback failed")
            return stream({"content": "VERIFIED " + match[1], "phase": "final_answer"}, "stop")
        if any(m.get("role") == "developer" and "previous generation did not provide a valid continuation" in
               str(m.get("content", "")).lower() for m in body["messages"]):
            name = getattr(req, "qe_code_mode_exec", None)
            if not name:
                raise AssertionError("Missing native Code Mode tool")
            # The deterministic fixture uses Python, present on both CI hosts.
            code = ("from pathlib import Path; import re; p=Path('qwen.config.toml'); "
                    "s=p.read_bytes(); assert s.count(b'max_concurrent_threads_per_session = 5')==1; "
                    "p.write_bytes(s.replace(b'max_concurrent_threads_per_session = 5',"
                    "b'max_concurrent_threads_per_session = 15',1)); v=p.read_bytes(); "
                    "assert b'max_concurrent_threads_per_session = 15' in v; "
                    "print('QE_EDIT_VERIFIED '+re.search(b'audit_tag = .([0-9a-f]{16})',v)[1].decode())")
            command = 'python -c "' + code + '"'
            source = "text(await tools.exec_command(" + json.dumps({"cmd": command}) + "));"
            call = {"index": 0, "id": "call_phase1_edit", "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"input": source})}}
            return stream({"content": "Editing the verified target.", "phase": "commentary",
                           "tool_calls": [call]}, "tool_calls")
        # The adapter should retry this without exposing a false final answer.
        return stream({"content": "I need to investigate this further.", "phase": "commentary"}, "stop")

    install_responses(app, chat, "qwen-phase1-fixture", models={"qwen-phase1-fixture"})

    @app.get("/v1/codex/models")
    async def models():
        return catalog

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base = "http://127.0.0.1:" + str(sock.getsockname()[1]) + "/v1"
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 8
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(.025)
        if not server.started:
            raise RuntimeError("Scripted server failed to start")
        yield base
    finally:
        server.should_exit = True
        thread.join(5)
        sock.close()


def execute(args, base, codex, report):
    catalog = fetch_catalog(base)
    primary = checked_models(catalog)[0]
    if primary.get("tool_mode") != "code_mode_only":
        raise RuntimeError("Expected compact Code Mode catalog")
    report["model"] = primary["slug"]
    transports = ("http", "ws") if args.transport == "both" else (args.transport,)
    if "ws" in transports and catalog.get("supports_websockets") is not True:
        raise RuntimeError("Running server does not advertise WebSocket support")
    for trial in range(1, args.trials + 1):
        for transport in transports:
            row = run_case(base, catalog, codex, transport, args.effort, args.timeout, trial)
            if args.scripted and row["diagnostics_delta"]["nonterminal_response_retries"] != 1:
                row.update(passed=False, error="Scripted nonterminal recovery was not observed")
            report["cases"].append(row)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    p.add_argument("--codex", default="codex")
    p.add_argument("--transport", choices=("http", "ws", "both"), default="both")
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="xhigh")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--scripted", action="store_true", help="CPU fixture with real client, not a GPU test")
    args = p.parse_args()
    codex = shutil.which(args.codex)
    if not codex or args.report.exists() or not 1 <= args.trials <= 10 or not 10 <= args.timeout <= 900:
        p.error("Codex required; use a new report, 1–10 trials, 10–900 second timeout")
    version = subprocess.check_output([codex, "--version"], text=True).strip().split()[-1]
    if version != VERSION:
        p.error("Phase 1 acceptance targets Codex " + VERSION)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"mode": "scripted_cpu" if args.scripted else "live_checkpoint",
              "codex_version": version, "passed": False, "cases": []}
    try:
        if args.scripted:
            with scripted_server() as base:
                execute(args, base, codex, report)
        else:
            execute(args, args.base, codex, report)
        report["passed"] = bool(report["cases"]) and all(row["passed"] for row in report["cases"])
    except (RuntimeError, OSError, ValueError, KeyError) as ex:
        report["error"] = str(ex) if isinstance(ex, RuntimeError) else type(ex).__name__
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Phase 1 file-edit acceptance passed:", report["passed"], flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
