"""Run QEngine fork tests independently; upstream tests are not selected here."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@dataclass(frozen=True)
class Case:
    name: str
    suite: str
    script: str
    args: tuple = ()
    note: str = ""
    timeout: int = 180
    kind: str = "python"


CASES = (
    Case("runner", "cpu", "test_runner.py", ("-v",)),
    Case("adapter", "cpu", "test_codex_adapter.py", ("-v",), "Responses, history, content refs and streaming"),
    Case("content-store", "cpu", "test_persistent_cache.py", ("-v", "ContentTests"), "Content addressing, eviction and corruption"),
    Case("response-store", "cpu", "test_persistent_cache.py", ("-v", "ResponseTests"), "Durable replay and model isolation"),
    Case("token-cache", "cpu", "test_persistent_cache.py", ("-v", "TokenTests"), "Persistent exact token IDs and namespace isolation"),
    Case("cache-identity", "cpu", "test_persistent_cache.py", ("-v", "IdentityTests"), "Model, template, tokenizer and shard identity"),
    Case("completion", "cpu", "test_codex_completion.py", ("-v",), "Atomic tool dispatch, response lifecycle and recovery"),
    Case("commentary", "cpu", "test_codex_commentary.py", ("-v",), "Generic progress suppression, phase recovery, replay, summaries and transports"),
    Case("diagnostics", "cpu", "test_codex_diagnostics.py", ("-v",), "Telemetry, budgets, disconnect and retries"),
    Case("p0-evidence", "cpu", "test_codex_p0_evidence.py", ("-v",), "Turn usage aggregation and receipt-free benchmark evidence"),
    Case("error-recovery", "cpu", "test_codex_error_recovery.py", ("-v",)),
    Case("summaries", "cpu", "test_codex_fast_summary.py", ("-v",)),
    Case("guard", "cpu", "test_codex_guard.py", ("-v",)),
    Case("repetition", "cpu", "test_codex_repetition.py", ("-v",)),
    Case("reasoning", "cpu", "test_codex_reasoning.py", ("-v",)),
    Case("task-reasoning", "cpu", "test_codex_task_reasoning.py", ("-v",)),
    Case("searxng", "cpu", "test_codex_searxng.py", ("-v",), "Local JSON search and MCP profile/stdio"),
    Case("models-profile", "cpu", "test_codex_models.py", ("-v",), "Catalog, routing, profiles and effort"),
    Case("native-tool-protocol", "cpu", "test_codex_native_protocol.py", ("-v",), "Code Mode, patches, discovery and wait"),
    Case("tool-protocol", "cpu", "test_codex_tool_protocol.py", ("-v",)),
    Case("warmup", "cpu", "test_codex_native_warmup.py", ("-v",)),
    Case("prompt-prefix", "cpu", "test_codex_prompt_prefix.py", ("-v",)),
    Case("real-cli-fixture", "cpu", "test_codex_release_fixture.py", ("-v",)),
    Case("http-websocket", "cpu", "test_codex_websocket.py", ("-v",)),
    Case("replica-protocol", "cpu", "test_codex_replica_protocol.py", ("-v",)),
    Case("replica-websocket", "cpu", "test_codex_replica_websocket.py", ("-v",)),
    Case("cache-routing", "cpu", "test_cache_routing.py", ("-v",)),
    Case("benchmark-fixture", "cpu", "test_codex_benchmark_workload.py", ("-v",)),
    Case("patch-acceptance-fixture", "cpu", "test_codex_phase1_acceptance.py", ("-v",), timeout=300),
    Case("model-probe-fixture", "cpu", "test_codex_p0_model_probe.py", ("-v",)),
    Case("qwen-envelope", "cpu", "test_qwen_code_mode_native.py", ("-v", "NativeEnvelopes")),
    Case("qwen-mask", "cpu", "test_qwen_code_mode_native.py", (
        "-v", "NativeMasks.test_auto_text_and_required_with_thinking",
        "NativeMasks.test_script_and_multi_call_gating",
        "NativeMasks.test_speculative_boundaries_and_rollback",
        "NativeMasks.test_dflash_block_can_exceed_mtp_depth",
        "NativeMasks.test_two_agent_masks_and_thinking_budget")),
    Case("gpu-identity", "cpu", "test_gpu_identity.py", ("-v",), "Mocked board identity, not physical hardware"),
    Case("gpu-telemetry", "cpu", "test_gpu_telemetry.py", ("-v",), "Mocked PCIe and memory temperature"),
    Case("gpu-comparison-fixture", "cpu", "test_live_gpu_telemetry.py", ("-v",), "Independent physical telemetry comparator fixtures"),
    Case("dashboard", "cpu", "test_dashboard.js", kind="node"),
    Case("request-kv-placement", "cpu", "test_request_kv_placement.py", ("-v",), "Live request ownership and KV tiers"),
    Case("parser", "cpu", "test_integration_parser_chunks.py"),
    Case("turn-key", "cpu", "test_integration_turn_key.py"),
    Case("scheduler", "cpu", "test_integration_sched.py"),
    Case("adaptive-scheduler", "cpu", "test_adaptive_scheduler.py", ("-v",), "Bounded policy, fairness, telemetry and fallback"),
    Case("inkling-settings", "cpu", "test_integration_inkling_ctx.py", ("--cpu-only",)),
    Case("inkling-native-slots", "explicit", "test_integration_inkling_ctx.py", ("--native-only",), "Requires native libqinkling.so"),
    Case("native-cache-identity", "cpu", "native_cache_identity_test.cmake", kind="cmake"),
    Case("constrained-step", "native", "constrained_step_unit", kind="ctest"),
    Case("hybrid-kv", "native", "kv_hybrid_unit", kind="ctest"),
    Case("rejected-prompt-kv", "native", "rejected_prompt_unit", kind="ctest"),
    Case("repeat-prefix", "native", "repeat_prefix_unit", kind="ctest"),
    Case("disk-kv", "native", "kv_disk_unit", kind="ctest"),
    Case("slot-policy", "native", "slot_policy_unit", kind="ctest"),
    Case("qwen-checkpoint", "tokenizer", "test_qwen_code_mode_native.py",
         ("-v", "NativeMasks.test_real_checkpoint_tokenizer_when_available"), "Set QE_CODEX_TEST_TOKENIZER"),
    Case("json-unicode", "tokenizer", "test_integration_json_utf8.py", note="See tokenizer workflow; needs QE_MODEL"),
    Case("prompt-token-audit", "tokenizer", "codex_prompt_tokens.py", note="Supply compare baseline model requests", timeout=300),
    Case("host-cli", "host", "codex_cli_smoke.py", timeout=300),
    Case("host-no-environment", "host", "codex_cli_smoke.py", ("--no-environment",), timeout=300),
    Case("host-goal", "host", "codex_cli_smoke.py", ("--goal",), timeout=300),
    Case("host-subagents-mcp", "host", "codex_cli_smoke.py", ("--nested",), timeout=300),
    Case("host-websocket", "host", "codex_cli_smoke.py", ("--websocket",), timeout=300),
    Case("host-benchmark", "host", "test_codex_benchmark_cli.py", timeout=300),
    Case("host-native-patch", "host", "codex_phase1_acceptance.py",
         ("--scripted", "--native-patch", "--effort", "none"), timeout=300),
    Case("host-full-access-patch", "explicit", "codex_phase1_acceptance.py",
         ("--scripted", "--native-patch", "--full-access", "--transport", "http", "--effort", "none"),
         "Explicit disposable full-access diagnostic; never part of automatic suites", 300),
    Case("live-regression", "live", "codex_live_regression.py", note="Supply --dflash, --grammar, --report", timeout=1800),
    Case("live-commentary", "live", "codex_live_commentary.py", note="Synthetic read-only live model continuation and old-caption replay", timeout=900),
    Case("live-code-mode", "live", "codex_live_acceptance.py", note="Supply --dflash, --grammar, --tokenizer, --report", timeout=3600),
    Case("live-model-probe", "live", "codex_p0_model_probe.py", note="Generation only; no tool execution", timeout=300),
    Case("live-native-patch", "live", "codex_phase1_acceptance.py",
         ("--native-patch", "--transport", "http", "--trials", "1", "--effort", "xhigh"), timeout=600),
    Case("live-cross-session", "live", "test_codex_cross_session_http.py", ("--phase", "live"), timeout=1800),
    Case("live-cache-warm", "live", "test_codex_cross_session_http.py", ("--phase", "warm"), timeout=1800),
    Case("live-cache-restore", "live", "test_codex_cross_session_http.py", ("--phase", "restore"),
         "Gracefully restart the same server after warm; use isolated cache", 1800),
    Case("live-gpu-telemetry", "live", "live_gpu_telemetry.py", note="Physical GPU telemetry vs nvidia-smi", timeout=90),
    Case("live-websocket", "live", "codex_live_websocket.py", ("--rounds", "3"), timeout=1800),
    Case("live-workload", "live", "codex_benchmark_workload.py",
         ("--mode", "matrix", "--agents", "1", "--turns", "2"), timeout=3600),
    Case("live-cli-workload", "live", "codex_benchmark_cli.py",
         ("--mode", "matrix", "--agents", "1", "--turns", "2"), timeout=3600),
)
INDEX = {case.name: case for case in CASES}
REPORT_SCRIPTS = {"codex_phase1_acceptance.py", "codex_p0_model_probe.py", "codex_live_regression.py",
                  "codex_live_acceptance.py", "codex_live_commentary.py", "codex_live_websocket.py", "codex_benchmark_workload.py",
                  "codex_benchmark_cli.py", "live_gpu_telemetry.py"}
VERSIONED_HOST_SCRIPTS = {"codex_cli_smoke.py", "codex_phase1_acceptance.py", "test_codex_benchmark_cli.py"}
SKIPPED = re.compile(
    r"(?im)(?:^\s*SKIP(?:PED)?\b|^\s*OK\s*\([^)]*skipped=[1-9]\d*"
    r"|^\s*\d+% tests passed.*\b[1-9]\d* tests? skipped|\*\*\*Skipped"
    r"|^\s*part\s+\d+\s+skipped\b|^\s*ok,\s*parts?\s+[^\r\n]*\bskipped\b)"
)


def commands(case, build_dir, config, extra=()):
    script = str(HERE / case.script)
    if case.kind == "ctest":
        target = "custom_" + case.script
        if extra:
            raise ValueError("Native targets do not accept extra script arguments")
        return [
            ["cmake", "-S", str(HERE), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=" + config],
            ["cmake", "--build", str(build_dir), "--config", config, "--target", target],
            ["ctest", "--test-dir", str(build_dir), "-C", config, "-R", "^" + target + "$",
             "--no-tests=error", "--output-on-failure"],
        ]
    if case.kind == "node":
        return [["node", script, *case.args, *extra]]
    if case.kind == "cmake":
        return [["cmake", "-P", script, *case.args, *extra]]
    return [[sys.executable, script, *case.args, *extra]]


def classify(code, output):
    if code != 0:
        if code == 77:
            return "SKIP"
        return "BLOCKED" if re.search(r"(?m)^BLOCKED:", output) else "FAIL"
    return "PARTIAL" if SKIPPED.search(output) else "PASS"


def execute(command, cwd, timeout):
    if not shutil.which(command[0]):
        return {"status": "BLOCKED", "returncode": None, "output": "Missing executable: " + command[0]}
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONOPTIMIZE="0")
    # A file, rather than pipes, avoids hanging on inherited stdout from child processes.
    with tempfile.TemporaryFile(mode="w+b") as log:
        try:
            options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                       else {"start_new_session": True})
            process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, **options)
        except OSError as e:
            return {"status": "BLOCKED", "returncode": None, "output": str(e)}
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except (OSError, subprocess.TimeoutExpired):
                pass
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        log.seek(0)
        output = log.read().decode("utf-8", "replace")
        if timed_out:
            return {"status": "TIMEOUT", "returncode": process.returncode, "output": output + "\nTimed out."}
        return {"status": classify(process.returncode, output), "returncode": process.returncode, "output": output}


def run_case(case, build_dir, config, timeout=None, extra=()):
    start = time.monotonic()
    result = {"name": case.name, "suite": case.suite, "status": "BLOCKED", "steps": []}
    if case.kind != "ctest" and not (HERE / case.script).is_file():
        result["detail"] = "Missing test file: " + case.script
    else:
        extra = list(extra)
        report_path = None
        if case.script in REPORT_SCRIPTS and not any(a == "--report" or a.startswith("--report=") for a in extra):
            report_dir = HERE / "reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path = report_dir / f"{case.name}-{time.time_ns()}.json"
            extra += ["--report", str(report_path)]
        with tempfile.TemporaryDirectory(prefix="qe-custom-test-") as temp:
            cwd = Path(temp) if case.kind == "cmake" else ROOT
            for command in commands(case, build_dir, config, extra):
                print("  > " + subprocess.list2cmdline(command), flush=True)
                step = execute(command, cwd, timeout or case.timeout)
                output = step.pop("output")
                if output:
                    print(output.rstrip(), flush=True)
                if case.script in VERSIONED_HOST_SCRIPTS:
                    observed = re.search(r"(?m)^Codex client version: ([^\r\n]+)", output)
                    if observed:
                        result["codex_version"] = observed.group(1)
                result["steps"].append({"command": command, **step, "output_tail": output[-4000:]})
                result["status"] = step["status"]
                if step["status"] != "PASS":
                    break
        if report_path is not None and report_path.is_file():
            result["child_report"] = str(report_path)
    result["seconds"] = round(time.monotonic() - start, 3)
    return result


def select(names, suite):
    if names and suite:
        raise ValueError("Choose test names or --suite, not both")
    if names:
        missing = [name for name in names if name not in INDEX]
        if missing:
            raise ValueError("Unknown tests: " + ", ".join(missing))
        if len(names) != len(set(names)):
            raise ValueError("Duplicate test names")
        return [INDEX[name] for name in names]
    return [case for case in CASES if case.suite == (suite or "cpu")]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tests", nargs="*", help="Names from --list; default: CPU suite")
    p.add_argument("--list", action="store_true")
    p.add_argument("--suite", choices=("cpu", "native", "host"))
    p.add_argument("--build-dir", type=Path, default=HERE / "build")
    p.add_argument("--config", default="Release")
    p.add_argument("--timeout", type=int, help="Override per-process timeout (seconds)")
    p.add_argument("--report", type=Path, help="Write runner JSON summary")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--codex-version", help="Exact real-client version; default auto selects known smoke-tested releases")
    p.add_argument("--allow-live", action="store_true", help="Explicitly permit live-model tests")
    p.add_argument("--allow-full-access", action="store_true", help="Permit only the explicit scripted full-access fixture")
    args = p.parse_args(argv)
    if args.list:
        for case in CASES:
            print(f"{case.name:27} {case.suite:10} {case.note or case.script}")
        return 0
    if args.timeout is not None and args.timeout < 1:
        p.error("--timeout must be positive")
    try:
        chosen = select(args.tests, args.suite)
    except ValueError as e:
        p.error(str(e))
    if any(case.name == "prompt-token-audit" for case in chosen) and (len(chosen) != 1 or not extra or extra[0] != "compare"):
        p.error("The prompt-token-audit case requires -- compare BASELINE MODEL REQUESTS")
    if extra and (len(chosen) != 1 or chosen[0].kind == "ctest"):
        p.error("Extra script arguments require exactly one non-CTest test")
    if any(case.suite == "live" for case in chosen) and not args.allow_live:
        p.error("Live tests require --allow-live and an isolated, idle local server")
    if any(case.name == "host-full-access-patch" for case in chosen) and not args.allow_full_access:
        p.error("The scripted full-access diagnostic requires --allow-full-access")
    if any(a in ("--help", "-h", "--version") for a in extra):
        p.error("Run the script directly for help; help output is not a test result")
    if "--full-access" in extra and chosen[0].suite != "explicit":
        p.error("Use the explicit scripted full-access case")
    if "--scripted" in extra and chosen[0].suite == "live":
        p.error("Scripted fixtures are not live model acceptance")
    # Extra arguments cannot turn a safe runner entry into an unsandboxed or live case.
    if extra and chosen[0].suite not in ("live", "explicit") and chosen[0].script == "codex_phase1_acceptance.py":
        p.error("Use the named patch fixture or explicit live case; no extra arguments for scripted patches")
    child_version = any(a == "--expect-version" or a.startswith("--expect-version=") for a in extra)
    if args.codex_version is not None:
        if child_version:
            p.error("Choose --codex-version or child --expect-version, not both")
        if not any(case.script in VERSIONED_HOST_SCRIPTS for case in chosen):
            p.error("--codex-version applies to host and native-patch acceptance cases")
    results = []
    for case in chosen:
        print(f"\n=== {case.name} [{case.suite}] ===", flush=True)
        case_extra = list(extra)
        if case.script in VERSIONED_HOST_SCRIPTS and not child_version:
            case_extra += ["--expect-version", args.codex_version or "auto"]
        result = run_case(case, args.build_dir.resolve(), args.config, args.timeout, case_extra)
        results.append(result)
        print(f"{result['status']}: {case.name} ({result['seconds']:.2f}s)", flush=True)
        if args.fail_fast and result["status"] != "PASS":
            break
    counts = {status: sum(r["status"] == status for r in results)
              for status in ("PASS", "FAIL", "PARTIAL", "SKIP", "BLOCKED", "TIMEOUT")}
    pending = [case.name for case in chosen[len(results):]]
    print("\n" + " | ".join(f"{k}: {v}" for k, v in counts.items()) + f" | NOT RUN: {len(pending)}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"results": results, "counts": counts, "not_run": pending}, indent=2) + "\n",
                               encoding="utf-8")
    return 0 if not pending and all(r["status"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
