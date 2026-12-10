"""Phase 1: verify a real Codex file edit, not merely a successful API response.

Use the live local model by default, or --scripted for real-client CPU
interoperability. Each run uses a disposable CODEX_HOME and workspace.
The report contains only synthetic-case metrics, not private transcripts.
"""
import argparse
import base64
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from codex_live_regression import fetch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "server"))
from codex_profile import checked_models, fetch_catalog, install_profile, local_base

from codex_host_version import BASELINE_VERSION as VERSION, HostVersionBlocked, require_host_version
OLD = b"max_concurrent_threads_per_session = 5"
NEW = b"max_concurrent_threads_per_session = 15"
COUNTERS = ("requests", "validated_calls", "native_js_calls", "native_patch_calls",
            "first_attempt_patch_calls", "native_patch_available_requests", "native_patch_alias_requests", "bridge_calls",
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


def stress_payload(large=False):
    # LF on disk; CRLF wire preservation is tested independently because the
    # upstream patch engine owns file line-ending policy.
    lines = [
        'const path = "C:\\\\Users\\\\Dillon\\\\file.json";',
        'const template = ' + chr(96) + chr(36) + '{value}' + chr(96) + ';',
        '{"key":"quoted \\"value\\"","path":"C:\\\\temp"}',
        '@"', 'literal "quotes" and \\ backslashes', '"@',
        "@'", "literal 'quotes'", "'@",
        chr(96) * 3 + "markdown", "# Unicode 雪 😀 café", chr(96) * 3,
        "</parameter>", "<function=literal>", "", "  trailing space  ",
    ]
    if large:
        lines += [f"// source line {i:04d} " + "0123456789abcdef" * 8 for i in range(256)]
    return ("\n".join(lines) + "\n").encode("utf-8")


def stress_patch(large=False):
    payload = stress_payload(large).decode("utf-8")
    return ("\n".join(["*** Begin Patch", "*** Update File: qwen.config.toml", "@@",
                       "-" + OLD.decode(), "+" + NEW.decode(), "*** Add File: payload.txt",
                       *("+" + line for line in payload[:-1].split("\n")), "*** End Patch"]) + "\n")


def verify_edit(workspace, original, tag, answer, payload=None):
    if (workspace / "qwen.config.toml").read_bytes() != original.replace(OLD, NEW, 1):
        raise AssertionError("Target file was not changed exactly as requested")
    if (workspace / "untouched.txt").read_bytes() != b"unrelated file\n":
        raise AssertionError("Unrelated file changed")
    if payload is not None:
        path = workspace / "payload.txt"
        if not path.is_file() or path.read_bytes() != payload:
            raise AssertionError("Native patch payload file differs byte-for-byte")
    if answer.strip() != "VERIFIED " + tag:
        raise AssertionError("Missing exact readback confirmation")


def error_record(ex, stage):
    """Keep error location and OS codes without publishing paths or raw messages."""
    data = {"stage": stage, "type": type(ex).__name__}
    for key in ("errno", "winerror"):
        value = getattr(ex, key, None)
        if isinstance(value, int):
            data[key] = value
    return data


def record_harness_error(record, ex, stage):
    record.setdefault("harness_errors", []).append(error_record(ex, stage))
    record["passed"] = False
    record.setdefault("error", type(ex).__name__)


@contextmanager
def case_workspace(record, keep=False, parent=None):
    """Create only a new disposable directory, optionally outside the system temp tree."""
    temp = tempfile.mkdtemp(prefix="qe-codex-acceptance-", dir=parent) if keep else None
    owner = None if keep else tempfile.TemporaryDirectory(prefix="qe-codex-acceptance-", dir=parent)
    root = temp if keep else owner.name
    try:
        yield root
    except OSError as ex:
        record_harness_error(record, ex, record.get("harness_stage", "workspace"))
    finally:
        if keep:
            print("Retained synthetic fixture locally:", root, file=sys.stderr, flush=True)
        else:
            for attempt in range(20):
                try:
                    owner.cleanup()
                    break
                except FileNotFoundError:
                    break
                except OSError as ex:
                    if attempt == 19:
                        record_harness_error(record, ex, "workspace_cleanup")
                        print("Synthetic fixture cleanup failed:", root, file=sys.stderr, flush=True)
                    else:
                        time.sleep(.2)


def file_state(path, expected, original=None):
    try:
        actual = path.read_bytes()
    except FileNotFoundError:
        return "missing"
    except PermissionError:
        return "permission_denied"
    except OSError:
        return "read_error"
    if actual == expected:
        return "exact"
    if original is not None and actual == original:
        return "unchanged"
    if actual.replace(b"\r\n", b"\n") == expected.replace(b"\r\n", b"\n"):
        return "line_endings_only"
    return "different"


def host_result_signals(value):
    """Fixed keyword observations, not a claim of a particular host error."""
    s = json.dumps(value, ensure_ascii=False).lower()
    terms = {
        "permission_or_access_denied": ("access is denied", "permission denied", "access denied", "os error 5"),
        "sandbox": ("sandbox", "restricted token"),
        "patch_rejected": ("failed to apply", "patch failed", "invalid patch", "failed to find expected lines"),
        "environment": ("environment id", "environment not found", "no environment", "environment unavailable"),
        "tool_unavailable": ("unknown tool", "not a function", "tool not found", "not available", "not enabled"),
        "execution_error": ("execution failed", "failed to execute", "error:", "exception", "failed to start"),
        "file_not_found": ("filenotfounderror", "no such file or directory", "cannot find the file"),
        "file_write_failed": ("failed to write file",),
        "reported_success": ("successfully applied", "success. updated", "patch applied"),
    }
    return {key for key, variants in terms.items() if any(phrase in s for phrase in variants)}


def capture_scripted_host(body, evidence):
    """Record client-replayed results in the CPU fixture, not on the sandboxed disk."""
    for message in body.get("messages", []):
        for call in message.get("tool_calls") or []:
            if call.get("id") == "call_p0_patch":
                source = json.loads(call["function"]["arguments"])["input"]
                prefix = "text(await tools.apply_patch("
                exact = (source.startswith(prefix) and source.endswith("));")
                         and json.loads(source[len(prefix):-3]) == stress_patch(large=True))
                evidence["patch_replay_exact"] = bool(exact)
        if message.get("role") == "tool":
            cid = message.get("tool_call_id")
            if cid in ("call_p0_preflight", "call_p0_patch", "call_phase1_edit"):
                evidence[cid] = message.get("content")


def apply_scripted_evidence(record, evidence, host_details=False):
    if "patch_replay_exact" in evidence:
        record["server_observed_patch_replay_exact"] = evidence["patch_replay_exact"]
    for cid, label in (("call_p0_preflight", "preflight"), ("call_p0_patch", "patch"), ("call_phase1_edit", "readback")):
        if cid in evidence:
            value = evidence[cid]
            record["server_observed_" + label + "_signals"] = sorted(host_result_signals(value))
            if cid == "call_p0_preflight":
                output = json.dumps(value, ensure_ascii=False)
                for marker, key in (("QE_CWD_MATCH", "cwd_matches"),
                                    ("QE_RELATIVE_VISIBLE", "relative_target_visible"),
                                    ("QE_ABSOLUTE_VISIBLE", "absolute_target_visible"),
                                    ("QE_ORIGINAL_READABLE", "original_readable")):
                    match = re.search(marker + r"=(True|False)", output)
                    record["host_preflight_" + key] = None if not match else match[1] == "True"
            if host_details:
                # Explicit local-only opt-in; synthetic tool output can contain local paths.
                record["server_observed_" + label + "_output"] = (
                    value[:4096] if isinstance(value, str) else json.dumps(value, ensure_ascii=False)[:4096])


def fixture_cli_args(codex, workspace, flags, full_access=False):
    # Default to restricted workspace-write. The explicit full-access mode
    # is reserved for deterministic scripted host diagnostics, not inference.
    mode = "danger-full-access" if full_access else "workspace-write"
    roots = [] if full_access else ["--add-dir", str(workspace)]
    return [codex, "exec", "--profile", "qwen", "--sandbox", mode,
            "--cd", str(workspace), *roots, "--skip-git-repo-check", "--json", *flags, "-"]


def fixture_permission_settings(windows_sandbox, full_access, scripted, native_patch, platform):
    if full_access and not (scripted and native_patch):
        raise ValueError("--full-access requires --scripted --native-patch")
    if full_access and windows_sandbox not in (None, "default"):
        raise ValueError("--full-access cannot be combined with a Windows sandbox backend")
    if platform != "nt":
        return {}, "not_applicable"
    if full_access:
        # The isolated profile must NOT request the restricted token backend.
        return {}, "not_requested"
    mode = windows_sandbox or "unelevated"
    return ({} if mode == "default" else {"windows.sandbox": mode}), mode


def scripted_exec_source(code, workspace=None):
    args = {"cmd": 'python -c "' + code + '"'}
    if workspace is not None:
        args["workdir"] = str(workspace)
    return "text(await tools.exec_command(" + json.dumps(args) + "));"


def preflight_code(workspace):
    # Encode only the path, not the file contents. The shell receives ASCII
    # Python source; spaces, quotes and backslashes in the path stay data.
    root = base64.b64encode(str(workspace).encode("utf-8")).decode("ascii")
    return (
        "from pathlib import Path; import base64; "
        "root=Path(base64.b64decode('" + root + "').decode('utf-8')); "
        "p=root/'qwen.config.toml'; "
        "print('QE_CWD_MATCH='+str(Path.cwd()==root)); "
        "print('QE_RELATIVE_VISIBLE='+str(Path('qwen.config.toml').is_file())); "
        "print('QE_ABSOLUTE_VISIBLE='+str(p.is_file())); "
        "print('QE_ORIGINAL_READABLE='+str(b'max_concurrent_threads_per_session = 5' in p.read_bytes()))"
    )


def live_stop_reason(before, current, transport, max_requests, max_tokens):
    """Global counters require an exclusive test server. Never guess which session sent them."""
    if before["instance_id"] != current["instance_id"]:
        return "server_restarted"
    delta = {k: current.get(k, 0) - before.get(k, 0) for k in COUNTERS}
    if transport == "http" and delta["websocket_requests"]:
        return "transport_mismatch_or_concurrent_traffic"
    if delta["invalid_tool_attempts"] or delta["tool_retries"]:
        return "model_envelope_or_adapter_validation"
    if any(delta[k] for k in ("failed_responses", "incomplete_responses", "stream_failures", "stream_disconnects")):
        return "response_transport_failure"
    if max_requests and delta["requests"] >= max_requests:
        return "request_budget_reached"
    if max_tokens and delta["generated_tokens"] >= max_tokens:
        return "generated_token_budget_reached"
    return None


def terminate_tree(proc):
    """Bound process cleanup without waiting for descendants to close inherited pipes."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    proc.wait(timeout=5)


def run_cli_bounded(command, prompt, workspace, home, root, timeout, monitor=None):
    """Use files, not pipes; retain partial JSONL events on timeout or early abort."""
    stdin, stdout, stderr = [root / name for name in ("prompt.txt", "cli.stdout", "cli.stderr")]
    stdin.write_bytes(prompt.encode("utf-8"))
    deadline = time.monotonic() + timeout
    stop = None
    with stdin.open("rb") as source, stdout.open("wb") as out, stderr.open("wb") as err:
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        proc = subprocess.Popen(command, cwd=workspace, env=dict(os.environ, CODEX_HOME=str(home)),
                                stdin=source, stdout=out, stderr=err, **options)
        try:
            next_check = time.monotonic()
            while proc.poll() is None:
                now = time.monotonic()
                if now >= deadline:
                    stop = "wall_timeout"
                    break
                if monitor and now >= next_check:
                    stop = monitor()
                    next_check = time.monotonic() + 1
                    if stop:
                        break
                time.sleep(min(.1, max(0, deadline - time.monotonic())))
        finally:
            terminate_tree(proc)
    events = []
    with stdout.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                if stop:
                    continue  # the killed process may leave one partial JSONL line
                raise
            if isinstance(event, dict):
                events.append(event)
    return proc.returncode, events, stop


def run_case(base, catalog, codex, transport, effort, timeout, trial, native_patch=False,
             scripted=False, max_requests=0, max_tokens=0, evidence=None,
             host_details=False, keep_fixture=False, windows_sandbox=None, fixture_parent=None,
             full_access=False):
    from copy import deepcopy
    permissions, effective_windows_backend = fixture_permission_settings(
        windows_sandbox, full_access, scripted, native_patch, os.name)
    tag = secrets.token_hex(8)
    original = fixture(tag)
    payload = stress_payload(large=scripted) if native_patch else None
    record = {"transport": transport, "effort": effort, "trial": trial,
              "native_patch_case": native_patch, "payload_bytes": len(payload) if payload else 0,
              "requested_sandbox": "danger-full-access" if full_access else "workspace-write",
              "code_mode": "code_mode_only",
              "passed": False, "shell_executions": 0, "successful_shell_executions": 0}
    started = time.monotonic()
    before = fetch(base, "/codex/diagnostics", timeout=10)
    if before.get("active_requests") or before.get("active_compactions"):
        raise RuntimeError("Run Phase 1 acceptance on an idle QEngine server")
    if native_patch and "native_patch_alias_requests" not in before:
        raise RuntimeError("The running server lacks P0 alias diagnostics; update and restart QEngine first.")
    if evidence is not None:
        evidence.clear()
    record["harness_stage"] = "workspace_setup"
    record["fixture_location"] = "explicit_parent" if fixture_parent is not None else "system_temp"
    with case_workspace(record, keep_fixture, fixture_parent) as temp:
        root = Path(temp).resolve()
        home, workspace = root / "home", root / "workspace"
        workspace.mkdir()
        if evidence is not None:
            evidence["workspace"] = str(workspace)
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
        overrides.update(permissions)
        if os.name == "nt":
            record["windows_sandbox"] = effective_windows_backend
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
        if native_patch:
            prompt += (" Also create payload.txt with the exact UTF-8 contents between the following "
                       "markers, using LF line endings and preserving all whitespace. Use the advertised "
                       "apply_patch tool directly for file edits, not shell writes or JavaScript wrappers. Read-only shell inspection is allowed. "
                       "The markers are not file contents.\nPAYLOAD_START\n" +
                       payload.decode("utf-8") + "PAYLOAD_END\n")
        def monitor():
            try:
                current = fetch(base, "/codex/diagnostics", timeout=1)
                return live_stop_reason(before, current, transport, max_requests, max_tokens)
            except (OSError, ValueError):
                return "diagnostics_unavailable"
        record["harness_stage"] = "cli_execution"
        try:
            exit_code, events, stop = run_cli_bounded(
                fixture_cli_args(codex, workspace, flags, full_access),
                prompt, workspace, home, root, timeout,
                monitor=monitor if native_patch and not scripted else None)
            items = [e["item"] for e in events if e.get("type") == "item.completed"]
            commands = [i for i in items if i.get("type") == "command_execution"]
            answers = [i["text"] for i in items if i.get("type") == "agent_message"]
            record.update(cli_exit=exit_code, shell_executions=len(commands),
                          successful_shell_executions=sum(i.get("exit_code") == 0 for i in commands),
                          observed_cli_events=len(events),
                          usage=events[-1].get("usage", {}) if events else {})
            if stop:
                record["stop_reason"] = stop
                raise AssertionError("Acceptance stopped: " + stop)
            if (exit_code or not events or events[-1].get("type") != "turn.completed"
                    or any(e.get("type") in ("error", "turn.failed") for e in events) or not answers):
                raise AssertionError("Codex did not complete a valid turn")
            if answers[-1].strip() == "HOST_EDIT_OR_READBACK_FAILED":
                record["failure_stage"] = "host_edit_or_readback"
            record["harness_stage"] = "file_verification"
            verify_edit(workspace, original, tag, answers[-1], payload)
            record["passed"] = True
        except (OSError, ValueError, KeyError, TypeError, AssertionError, subprocess.SubprocessError) as ex:
            record["error"] = str(ex) if isinstance(ex, AssertionError) else type(ex).__name__
            if isinstance(ex, OSError):
                record_harness_error(record, ex, record["harness_stage"])
        if native_patch:
            # Inspect only the isolated synthetic transcript. Never persist source or file contents by default.
            record["harness_stage"] = "transcript_read"
            scripts = []
            outputs = []
            try:
                for path in (home / "sessions").rglob("rollout-*.jsonl"):
                    with path.open(encoding="utf-8") as stream:
                        for line in stream:
                            try:
                                event = json.loads(line)
                            except ValueError:
                                continue
                            item = event.get("payload", {})
                            if event.get("type") == "response_item" and item.get("type") == "custom_tool_call":
                                scripts.append((item.get("call_id"), item.get("input", "")))
                            elif event.get("type") == "response_item" and item.get("type") == "custom_tool_call_output":
                                outputs.append((item.get("call_id"), item.get("output")))
            except OSError as ex:
                record_harness_error(record, ex, "transcript_read")
            prefix = "text(await tools.apply_patch("
            patches = []
            patch_ids = set()
            for call_id, source in scripts:
                if isinstance(source, str) and source.startswith(prefix) and source.endswith("));"):
                    try:
                        patches.append(json.loads(source[len(prefix):-3]))
                        if isinstance(call_id, str) and call_id:
                            patch_ids.add(call_id)
                    except ValueError:
                        pass
            record["client_custom_calls_observed"] = len(scripts)
            record["client_received_native_patch"] = bool(patches)
            record["scripted_wire_payload_exact"] = (patches == [stress_patch(large=True)] if scripted else None)
            patch_outputs = [value for cid, value in outputs if cid in patch_ids]
            record["native_patch_results_observed"] = len(patch_outputs)
            record["native_patch_result_signals"] = sorted(set().union(*(host_result_signals(v) for v in patch_outputs)))
            record["other_host_result_signals"] = sorted(set().union(*(host_result_signals(v) for cid, v in outputs if cid not in patch_ids)))
            record["harness_stage"] = "file_state_read"
            record["file_states"] = {
                "target": file_state(workspace / "qwen.config.toml", original.replace(OLD, NEW, 1), original),
                "payload": file_state(workspace / "payload.txt", payload),
                "unrelated": file_state(workspace / "untouched.txt", b"unrelated file\n"),
            }
            record["file_bytes_exact"] = all(state == "exact" for state in record["file_states"].values())
    record.pop("harness_stage", None)
    if evidence is not None:
        apply_scripted_evidence(record, evidence, host_details)
        if scripted and native_patch and not all(record.get("host_preflight_" + key) is True
                                                for key in ("cwd_matches", "relative_target_visible",
                                                            "absolute_target_visible", "original_readable")):
            record["passed"] = False
            record["host_preflight_failed"] = True
    try:
        after = fetch(base, "/codex/diagnostics", timeout=10)
    except (OSError, ValueError) as ex:
        record_harness_error(record, ex, "diagnostics_after")
        record.setdefault("failure_stage", "diagnostics_unavailable")
        record["diagnostics_delta"] = {}
        record["elapsed_s"] = round(time.monotonic() - started, 3)
        return record
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in COUNTERS}
    record["diagnostics_delta"] = delta
    if (before["instance_id"] != after["instance_id"] or after.get("active_requests")
            or delta["validated_calls"] < 1
            or any(delta[k] for k in ("failed_responses", "incomplete_responses",
                                      "stream_failures", "stream_disconnects"))
            or transport == "ws" and delta["websocket_continuations"] < 1
            or transport == "http" and delta["websocket_requests"] != 0):
        record.update(passed=False, error=record.get("error", "Transport or execution verification failed"))
    if native_patch:
        record["transport_mismatch"] = (transport == "http" and delta["websocket_requests"] != 0)
        if record.get("stop_reason"):
            record.update(passed=False, failure_stage=record["stop_reason"])
        elif record.get("harness_errors"):
            record.update(passed=False, failure_stage="acceptance_harness_error")
        elif delta["invalid_tool_attempts"] or delta["tool_retries"]:
            record.update(passed=False, failure_stage="model_envelope_or_adapter_validation")
        elif not delta["native_patch_calls"]:
            stage = ("native_patch_not_selected" if delta["native_patch_available_requests"] else
                     "native_patch_not_advertised_or_unsupported_server")
            record.update(passed=False, failure_stage=stage)
        elif not record.get("client_received_native_patch") or (scripted and not record.get("scripted_wire_payload_exact")):
            record.update(passed=False, failure_stage="delivery_or_client_replay")
        elif not record.get("file_bytes_exact"):
            record.update(passed=False, failure_stage="host_patch_execution_or_model_patch_content")
        elif record.get("host_preflight_failed"):
            record.update(passed=False, failure_stage="host_workspace_preflight")
        elif delta["first_attempt_patch_calls"] != delta["native_patch_calls"] or delta["bridge_calls"]:
            record.update(passed=False, failure_stage="non_native_or_retried_edit")
        elif not record["passed"]:
            record["failure_stage"] = "readback_or_turn_completion"
        if scripted and record.get("failure_stage") == "host_patch_execution_or_model_patch_content":
            record["failure_stage"] = "host_patch_execution"
    # An efficiency goal is reported separately from correctness.
    record["within_shell_target"] = record["shell_executions"] <= 8
    record["within_request_budget"] = not max_requests or delta["requests"] < max_requests
    record["within_token_budget"] = not max_tokens or delta["generated_tokens"] < max_tokens
    if not scripted and native_patch and not (record["within_request_budget"] and record["within_token_budget"]):
        record["passed"] = False
        record.setdefault("failure_stage", "efficiency_budget_exceeded")
    record["elapsed_s"] = round(time.monotonic() - started, 3)
    return record


@contextmanager
def scripted_server(native_patch=False, evidence=None):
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
        if evidence is not None:
            capture_scripted_host(body, evidence)
        outputs = [m for m in body["messages"]
                   if m["role"] == "tool" and m.get("tool_call_id") == "call_phase1_edit"]
        if outputs:
            # The random receipt is only available in the actual edited file.
            match = re.search(r"QE_EDIT_VERIFIED ([0-9a-f]{16})", json.dumps(outputs[-1]["content"]))
            if not match:
                # A host-side failure is a failed acceptance case, not a
                # fabricated provider stream error that the CLI should retry.
                return stream({"content": "HOST_EDIT_OR_READBACK_FAILED", "phase": "final_answer"}, "stop")
            return stream({"content": "VERIFIED " + match[1], "phase": "final_answer"}, "stop")
        workspace = evidence.get("workspace") if evidence is not None else None
        if native_patch:
            preflight = any(m.get("role") == "tool" and m.get("tool_call_id") == "call_p0_preflight"
                            for m in body["messages"])
            if workspace is not None and not preflight:
                name = getattr(req, "qe_code_mode_exec", None)
                if not name:
                    raise AssertionError("Missing native Code Mode tool")
                call = {"index": 0, "id": "call_p0_preflight", "type": "function",
                        "function": {"name": name, "arguments": json.dumps({
                            "input": scripted_exec_source(preflight_code(workspace), workspace)})}}
                return stream({"tool_calls": [call]}, "tool_calls")
            previous = [c for m in body["messages"] for c in (m.get("tool_calls") or [])
                        if c["id"] == "call_p0_patch"]
            name = getattr(req, "qe_code_mode_exec", None)
            if not name:
                raise AssertionError("Missing native Code Mode tool")
            if not previous:
                if not any(t["function"]["name"] == "apply_patch" for t in body["tools"]):
                    raise AssertionError("Model-visible native patch alias missing")
                call = {"index": 0, "id": "call_p0_patch", "type": "function",
                        "function": {"name": "apply_patch", "arguments": json.dumps({"input": stress_patch(large=True)})}}
                return stream({"tool_calls": [call]}, "tool_calls")
            source = json.loads(previous[-1]["function"]["arguments"])["input"]
            prefix = "text(await tools.apply_patch("
            if not (source.startswith(prefix) and source.endswith("));")
                    and json.loads(source[len(prefix):-3]) == stress_patch(large=True)):
                raise AssertionError("Raw patch changed on client replay")
            if not any(m.get("role") == "tool" and m.get("tool_call_id") == "call_p0_patch" for m in body["messages"]):
                raise AssertionError("Missing real host patch result")
            # Only read, never write, via the shell. The real host must perform all edits.
            code = ("from pathlib import Path; import re; v=Path('qwen.config.toml').read_bytes(); "
                    "assert b'max_concurrent_threads_per_session = 15' in v; "
                    "print('QE_EDIT_VERIFIED '+re.search(b'audit_tag = .([0-9a-f]{16})',v)[1].decode())")
            source = scripted_exec_source(code, workspace)
            call = {"index": 0, "id": "call_phase1_edit", "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"input": source})}}
            return stream({"tool_calls": [call]}, "tool_calls")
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
            source = scripted_exec_source(code, workspace)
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


def execute(args, base, codex, report, evidence=None):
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
            try:
                row = run_case(base, catalog, codex, transport, args.effort, args.timeout, trial,
                               args.native_patch, args.scripted,
                               args.max_requests if args.native_patch and not args.scripted else 0,
                               args.max_generated_tokens if args.native_patch and not args.scripted else 0,
                               evidence, args.host_details, args.keep_fixture, args.windows_sandbox,
                               args.fixture_parent, args.full_access)
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as ex:
                row = {"transport": transport, "effort": args.effort, "trial": trial,
                       "passed": False, "failure_stage": "acceptance_harness_error", "diagnostics_delta": {}}
                record_harness_error(row, ex, "case_setup_or_runner")
                if evidence is not None:
                    apply_scripted_evidence(row, evidence, args.host_details)
            if args.scripted and args.native_patch and row["diagnostics_delta"].get("native_patch_calls") != 1:
                row["passed"] = False
                row.setdefault("error", "Expected exactly one native patch")
            if args.scripted and not args.native_patch and row["diagnostics_delta"].get("nonterminal_response_retries") != 1:
                row["passed"] = False
                row.setdefault("error", "Scripted nonterminal recovery was not observed")
            report["cases"].append(row)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(row), flush=True)
            if not args.scripted and not args.keep_going and not row["passed"]:
                report["stopped_on_first_failure"] = True
                return


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    p.add_argument("--codex", default="codex")
    p.add_argument("--expect-version", default=VERSION, help="Exact Codex release or auto (known smoke-tested releases)")
    p.add_argument("--transport", choices=("http", "ws", "both"), default="both")
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="xhigh")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--max-requests", type=int, default=12, help="Live native patch request budget (0 disables)")
    p.add_argument("--max-generated-tokens", type=int, default=16384, help="Live native patch completed-generation token budget (0 disables)")
    p.add_argument("--keep-going", action="store_true", help="Continue live cases after a failure")
    p.add_argument("--host-details", action="store_true", help="Scripted only: include bounded raw host outputs (may contain local paths)")
    p.add_argument("--keep-fixture", action="store_true", help="Scripted only: retain disposable workspace and Codex logs locally")
    p.add_argument("--windows-sandbox", choices=("default", "unelevated", "elevated", "mxc"),
                   help="Windows restricted test backend (default: unelevated); does not change user settings")
    p.add_argument("--full-access", action="store_true",
                   help="Explicit scripted native-patch diagnostic only: request Codex danger-full-access; no live model")
    p.add_argument("--fixture-parent", type=Path,
                   help="Existing directory in which to create a fresh disposable fixture; default: system temp")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--scripted", action="store_true", help="CPU fixture with real client, not a GPU test")
    p.add_argument("--native-patch", action="store_true", help="P0 lossless native host edit and payload stress")
    args = p.parse_args()
    if (args.host_details or args.keep_fixture) and not args.scripted:
        p.error("--host-details and --keep-fixture require --scripted")
    try:
        fixture_permission_settings(args.windows_sandbox, args.full_access, args.scripted, args.native_patch, os.name)
    except ValueError as ex:
        p.error(str(ex))
    if args.full_access:
        print("Explicit full-access diagnostic: only deterministic local CPU fixture calls; no live inference. "
              "The Codex process is not filesystem-sandboxed.", file=sys.stderr, flush=True)
    if args.fixture_parent is not None:
        args.fixture_parent = args.fixture_parent.expanduser().resolve()
        if not args.fixture_parent.is_dir():
            p.error("--fixture-parent must be an existing directory")
    codex = shutil.which(args.codex)
    if (args.report.exists() or not 1 <= args.trials <= 10 or not 10 <= args.timeout <= 900
            or args.max_requests < 0 or args.max_generated_tokens < 0):
        p.error("Use a new report, 1–10 trials, 10–900 second timeout")
    try:
        version = require_host_version(codex, args.expect_version)
    except HostVersionBlocked as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr, flush=True)
        return 2
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"mode": "scripted_cpu" if args.scripted else "live_checkpoint",
              "codex_version": version, "passed": False, "cases": [],
              "requested_sandbox": "danger-full-access" if args.full_access else "workspace-write"}
    try:
        if args.scripted:
            evidence = {}
            with scripted_server(native_patch=args.native_patch, evidence=evidence) as base:
                execute(args, base, codex, report, evidence)
        else:
            execute(args, args.base, codex, report)
        report["passed"] = bool(report["cases"]) and all(row["passed"] for row in report["cases"])
    except (RuntimeError, OSError, ValueError, KeyError) as ex:
        report["error"] = str(ex) if isinstance(ex, RuntimeError) else type(ex).__name__
        report["harness_error"] = error_record(ex, "runner")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Phase 1 file-edit acceptance passed:", report["passed"], flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
