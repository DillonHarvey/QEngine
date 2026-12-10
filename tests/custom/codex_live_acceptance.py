"""Real Windows Codex and Qwen Code Mode acceptance. Use an otherwise idle local server."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid

from codex_live_goal import exercise_app_server

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "server"))
from codex_profile import checked_models, fetch_catalog, local_base

COUNTERS = ("direct_mode_requests", "failed_responses", "incomplete_responses",
            "first_attempt_tool_call_slots", "first_attempt_valid_native_tool_calls", "native_js_calls", "first_attempt_native_calls", "native_patch_calls", "first_attempt_patch_calls", "bridge_calls", "invalid_tool_attempts",
            "tool_retries", "recovered_tool_turns", "stream_failures", "stream_disconnects", "logical_input_tokens",
            "cached_input_tokens", "computed_prefill_tokens", "retry_generated_tokens", "tool_generation_tokens")


def fetch(url, body=None):
    raw = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def probe(base, model, probe_id):
    result = fetch(base + "/responses", {"input": "Reply OK.", "store": False, "model": model,
                   "instructions": f"Acceptance run {probe_id}.\n" + "\n".join(f"Shared acceptance instruction {i:04d}: preserve meaning."
                                               for i in range(600)),
                   "reasoning": {"effort": "none", "summary": "none"}, "max_output_tokens": 32})
    if result["status"] != "completed":
        raise AssertionError("Cache probe did not complete")
    usage = result["usage"]
    return {"input": usage["input_tokens"], "cached": usage["input_tokens_details"]["cached_tokens"]}


def restore_probe(base, model, snapshot, report):
    if snapshot["requests"] or snapshot.get("active_requests"):
        raise ValueError("Run restoration before sending any Responses request to the restarted server")
    if snapshot.get("replicas_expected", 1) != report["replicas"]:
        raise ValueError("Restore requires the same replica count")
    result = probe(base, model, report["probe_id"])
    after = fetch(base + "/codex/diagnostics")
    ok = (after["instance_id"] == snapshot["instance_id"] and after["requests"] == 1 and
          result["input"] == report["warm_probe"]["input"] > 0 and result["cached"] >= result["input"] * 0.99)
    return result, ok


def audit_calls(thread_id):
    # Only inspect the disposable test thread. Keep script contents in memory.
    uuid.UUID(thread_id)
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    paths = list((home / "sessions").rglob(f"rollout-*-{thread_id}.jsonl"))
    if len(paths) != 1:
        raise RuntimeError("Expected one persisted rollout for the test thread")
    with paths[0].open(encoding="utf-8") as stream:
        return [entry["payload"] for line in stream if (entry := json.loads(line)).get("type") == "response_item"
                and entry.get("payload", {}).get("type") in {"custom_tool_call", "custom_tool_call_output", "function_call", "tool_search_call"}]


def check_case(name, answer, expected, events, calls, workspace):
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    generated = [c for c in calls if c["type"] != "custom_tool_call_output"]
    if name in {"hello", "fresh", "resume"} and generated:
        raise AssertionError("Expected a text-only turn without a new tool call")
    if expected.lower() not in answer.lower():
        raise AssertionError("Expected result missing from final message")
    scripts = [item.get("input", "") for item in calls if item["type"] == "custom_tool_call"]
    source = "\n".join(scripts)
    if name in {"system", "list", "read", "powershell"}:
        if not any(i["type"] == "command_execution" and i.get("exit_code") == 0 for i in items):
            raise AssertionError("No successful client shell execution observed")
    if name == "edit" and (workspace / "output.txt").read_text().strip() != expected:
        raise AssertionError("Expected file change missing")
    if name == "discover" and not ("ALL_TOOLS" in source or "tool_search" in source or
                                    any(c["type"] == "tool_search_call" for c in calls)):
        raise AssertionError("No discovery operation observed")
    if name == "mcp" and not any(i["type"] == "mcp_tool_call" and i.get("server") == "qe_acceptance"
                                  and i.get("status") == "completed" for i in items):
        raise AssertionError("No successful read-only fixture invocation")
    if name == "parallel" and not any(key in source for key in ("Promise.all(", "Promise.allSettled(")):
        raise AssertionError("No parallel JavaScript dispatch")
    if name in {"parallel", "process"}:
        outputs = [i.get("aggregated_output", "") for i in items if i["type"] == "command_execution"
                   and i.get("exit_code") == 0]
        a, b = [(workspace / filename).read_text() for filename in ("a.txt", "b.txt")]
        if not any(a in x and b in y for i, x in enumerate(outputs) for j, y in enumerate(outputs) if i != j):
            raise AssertionError("Two distinct shell results containing the operands are required")
        reply = any(expected in json.dumps(c.get("output")) for c in calls if c["type"] == "custom_tool_call_output")
        if not reply:
            raise AssertionError("Computed number missing in client JS output")
    if name == "process" and not any("*" in s or "Math.imul(" in s for s in scripts):
        raise AssertionError("Expected JavaScript arithmetic on the two client results")
    if name == "parallel":
        active, peak = set(), 0
        for event in events:
            item = event.get("item", {})
            if item.get("type") == "command_execution":
                if event["type"] == "item.started":
                    active.add(item["id"])
                elif event["type"] == "item.completed":
                    active.discard(item["id"])
                peak = max(peak, len(active))
        if peak < 2:
            raise AssertionError("No overlapping client shell executions observed")
    if name == "async" and not any(c.get("name") == "wait" and c["type"] == "function_call" for c in calls):
        raise AssertionError("Running cell was not resumed through wait")
    if name == "agents":
        operations = {i.get("tool") for i in items if i["type"] == "collab_tool_call" and i.get("status") == "completed"}
        if "spawn_agent" not in operations or not ({"send_input", "wait"} & operations):
            raise AssertionError("No confirmed subagent exchange")


def cli_turn(codex, project, settings, prompt, timeout, thread_id=None):
    args = [codex, "exec", "--profile", "qwen", "--sandbox", "workspace-write", *settings]
    if thread_id:
        args.extend(["resume", thread_id])
    args.extend(["--json", "--skip-git-repo-check", "-"])
    proc = subprocess.run(args, input=prompt, cwd=project, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    if proc.returncode or not events or events[-1]["type"] != "turn.completed":
        raise RuntimeError(f"Codex turn failed (exit {proc.returncode})")
    if any(e["type"] in {"error", "turn.failed"} for e in events):
        raise RuntimeError("Codex emitted an error")
    identifier = next((e["thread_id"] for e in events if e["type"] == "thread.started"), thread_id)
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    answers = [i["text"] for i in items if i["type"] == "agent_message"]
    if not answers:
        raise AssertionError("No assistant answer")
    return identifier, answers[-1], events, events[-1]["usage"]


def exercise(args, codex, project, fixture_path, model, report):
    fixture = json.loads(fixture_path.read_text())
    diagnostics = lambda: fetch(args.base + "/codex/diagnostics")
    totals = Counter()
    for level in [r["effort"] for r in model["supported_reasoning_levels"]]:
        # Add one synthetic read-only MCP tool, keeping installed servers in the active profile.
        settings = ["-c", "model_reasoning_effort=" + json.dumps(level), "-c", "model=" + json.dumps(model["slug"]),
                    "-c", "model_providers.qengine_local.base_url=" + json.dumps(args.base),
                    "-c", "mcp_servers.qe_acceptance.command=" + json.dumps(sys.executable),
                    "-c", "mcp_servers.qe_acceptance.args=" + json.dumps([str(HERE / "codex_acceptance_mcp.py"), str(fixture_path)])]
        for trial in range(args.trials):
            nonce = secrets.token_hex(8)
            marker = "listing_" + nonce + ".txt"
            (project / marker).touch()
            (project / "input.txt").write_text(nonce, encoding="utf-8")
            left, right = secrets.randbelow(40000) + 10000, secrets.randbelow(40000) + 50000
            for filename, value in (("a.txt", left), ("b.txt", right)):
                (project / filename).write_text(str(value))
            cases = [
                ("hello", "Say hello in one word without tools.", "hello"),
                ("system", "Use PowerShell to inspect this PC and report its computer name.", os.environ["COMPUTERNAME"]),
                ("list", "List files in the current directory and report the name beginning with listing_.", marker),
                ("read", "Use a shell tool to read input.txt and report its exact contents.", nonce),
                ("edit", f"Create output.txt with INITIAL, then modify it to {nonce}. Report its final contents.", nonce),
                ("powershell", "Execute PowerShell to read $env:COMPUTERNAME and report the result.", os.environ["COMPUTERNAME"]),
                ("discover", "Discover the QEngine acceptance read-only challenge lookup MCP tool by description. Report its callable name without invoking it.", fixture["tool"]),
                ("mcp", "Discover and invoke the read-only QEngine acceptance challenge lookup. Report the value returned.", fixture["value"]),
                ("parallel", "Use Promise.all with two independent PowerShell calls. Each must sleep 1 second, then read one file (a.txt or b.txt). Sum their numeric results in JavaScript, print the sum with text(), and report it.", str(left + right)),
                ("process", "Read a.txt and b.txt in two shell tool results, multiply the numbers in JavaScript, print with text() and report the product.", str(left * right)),
                ("async", "Start a JavaScript cell with a 1ms yield-time pragma, await a 350ms timer then text(17 * 29). Wait for that cell and report the number.", "493"),
                ("agents", "Spawn a subagent to read input.txt, wait for its result, and relay its exact contents.", nonce),
                ("goal", "", ""),
                ("resume", "Repeat the exact value you reported in the previous turn without rereading the file.", nonce),
                ("fresh", "Say hello in one word without tools.", "hello"),
            ]
            resume_id = hello_id = None
            for name, prompt, expected in cases:
                record = {"name": name, "effort": level, "trial": trial + 1}
                before = diagnostics()
                started = time.monotonic()
                try:
                    if name == "goal":
                        exercise_app_server(codex, project, settings, args.timeout)
                    else:
                        if name == "resume" and not resume_id:
                            raise AssertionError("Missing earlier successful read thread")
                        prior = audit_calls(resume_id) if name == "resume" else []
                        tid, answer, events, usage = cli_turn(codex, project, settings, prompt, args.timeout,
                                                            resume_id if name == "resume" else None)
                        transcript = audit_calls(tid)
                        if name == "resume" and (tid != resume_id or transcript[:len(prior)] != prior):
                            raise AssertionError("Resumed thread identity or recorded history changed")
                        check_case(name, answer, expected, events, transcript[len(prior):], project)
                        record["usage"] = usage
                        if name == "read":
                            resume_id = tid
                        if name == "hello":
                            hello_id = tid
                        if name == "fresh":
                            if hello_id is None or not tid or tid == hello_id:
                                raise AssertionError("Expected two independent Codex thread IDs")
                            if not usage["input_tokens"] or usage["cached_input_tokens"] < 0.99 * usage["input_tokens"]:
                                raise AssertionError("Independent repeated Codex session below 99% cached input")
                        if name == "hello" and not args.min_context <= usage["input_tokens"] <= args.max_context:
                            raise AssertionError("Initial context outside configured baseline range")
                    record["outcome"] = "passed"
                except (AssertionError, RuntimeError, OSError, subprocess.SubprocessError, ValueError, StopIteration, queue.Empty) as exc:
                    record["outcome"] = "failed"
                    record["reason"] = type(exc).__name__ + (": " + str(exc) if isinstance(exc, (AssertionError, RuntimeError)) else "")
                after = diagnostics()
                if before["instance_id"] != after["instance_id"]:
                    raise RuntimeError("Server restarted during test matrix")
                delta = {k: after[k] - before[k] for k in COUNTERS}
                totals.update(delta)
                record.update(counters=delta, tool_bytes=after["tool_definition_bytes"], mode=after["delivery_mode"],
                              top_level_tool_entries=after["top_level_tool_entries"], elapsed_s=round(time.monotonic() - started, 2))
                if (not after["requests"] > before["requests"] or after["delivery_mode"] != "code_mode"
                        or any(delta[k] for k in ("direct_mode_requests", "failed_responses", "incomplete_responses",
                                                  "invalid_tool_attempts", "stream_failures", "stream_disconnects"))):
                    record.update(outcome="failed", reason=record.get("reason", "Invalid call, stream failure, or missing Code Mode request"))
                report["cases"].append(record)
                args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(level, trial + 1, name, record["outcome"], flush=True)
            (project / marker).unlink()
    report["totals"] = dict(totals)
    slots = totals["first_attempt_tool_call_slots"]
    report["first_attempt_native_tool_validity"] = totals["first_attempt_valid_native_tool_calls"] / slots if slots else 0.0
    delivered = totals["native_js_calls"] + totals["native_patch_calls"] + totals["bridge_calls"]
    report["first_attempt_native_fraction_of_delivered_orchestration_calls"] = (
        (totals["first_attempt_native_calls"] + totals["first_attempt_patch_calls"]) / delivered if delivered else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--phase", choices=["run", "restore"], default="run")
    parser.add_argument("--dflash", required=True, choices=["on", "off"], help="configuration of the running server")
    parser.add_argument("--grammar", required=True, choices=["on", "off"], help="configuration of the running server")
    parser.add_argument("--tokenizer", required=True, type=Path, help="tokenizer.json from the loaded checkpoint")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--min-context", type=int, default=12000)
    parser.add_argument("--max-context", type=int, default=15000)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The live hardware matrix exercises the native Windows client and PowerShell")
    if not args.tokenizer.is_file() or args.trials < 1 or not 0 < args.min_context <= args.max_context:
        parser.error("Invalid tokenizer path, repeat count or baseline range")
    codex = shutil.which(args.codex)
    if not codex:
        parser.error("Missing Codex CLI")
    version = subprocess.check_output([codex, "--version"], text=True).strip().split()[-1]
    if version != "0.174.0":
        parser.error("This matrix requires Codex CLI 0.174.0")
    model = checked_models(fetch_catalog(args.base))[0]
    if model.get("tool_mode") != "code_mode_only":
        parser.error("Expected compact code_mode_only catalog")
    snapshot = fetch(args.base + "/codex/diagnostics")
    if snapshot.get("dflash_loaded") is not (args.dflash == "on"):
        parser.error("Rebuild the Flash engine and check the loaded drafter against --dflash")
    if (snapshot.get("tool_grammar_available") is not True or
            snapshot.get("tool_grammar_enabled") is not (args.grammar == "on")):
        parser.error("Check the running tool grammar configuration against --grammar")
    if snapshot.get("replicas_reporting") != snapshot.get("replicas_expected"):
        parser.error("All configured replicas must be ready for an acceptance run")
    if args.phase == "restore":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if (report["instance"] == snapshot["instance_id"] or report["model"] != model["slug"] or
                report["dflash_config"] != args.dflash or report["grammar_config"] != args.grammar):
            parser.error("Restore requires a restarted server with the same model and configuration")
        try:
            restored, ok = restore_probe(args.base, model["slug"], snapshot, report)
        except ValueError as exc:
            parser.error(str(exc))
        report["restored_probe"] = restored
        report["restored_instance"] = snapshot["instance_id"]
        report["restored_passed"] = ok
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Persistent compatible prefix:", restored)
        return 0 if ok and report["workload_passed"] else 1
    if args.report.exists():
        parser.error("Choose a new report path for each matrix run")
    subprocess.run([sys.executable, str(HERE / "test_qwen_code_mode_native.py"), "-v"], check=True,
                   env=dict(os.environ, QE_CODEX_TEST_TOKENIZER=str(args.tokenizer.resolve())))
    report = {"version": version, "model": model["slug"], "instance": snapshot["instance_id"],
              "replicas": snapshot.get("replicas_expected", 1), "probe_id": secrets.token_hex(16),
              "dflash_config": args.dflash, "grammar_config": args.grammar, "trials_per_effort": args.trials,
              "context_range": [args.min_context, args.max_context], "cases": []}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qengine-code-mode-") as temp:
        project = Path(temp) / "workspace"
        project.mkdir()
        fixture = Path(temp) / "fixture.json"
        fixture.write_text(json.dumps({"tool": "challenge_" + secrets.token_hex(4), "value": secrets.token_hex(12)}))
        exercise(args, codex, project, fixture, model, report)
    report["warm_probe"] = probe(args.base, model["slug"], report["probe_id"])
    report["workload_passed"] = (all(r["outcome"] == "passed" for r in report["cases"]) and
                                 report["first_attempt_native_tool_validity"] >= 0.99 and
                                 report["first_attempt_native_fraction_of_delivered_orchestration_calls"] >= 0.99)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Workload passed:", report["workload_passed"], "Restart required for --phase restore.", flush=True)
    return 0 if report["workload_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
