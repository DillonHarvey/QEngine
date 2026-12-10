"""Live Qwen patch generation only. Never execute a returned tool call."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import time

from codex_live_regression import fetch
from codex_profile import checked_models, fetch_catalog, local_base
from codex_phase1_acceptance import fixture, stress_payload, stress_patch, OLD, NEW

TOOLS = [{"type": "namespace", "name": "functions", "tools": [
    {"type": "custom", "name": "exec", "description": (
        "Run JavaScript. Use ALL_TOOLS to discover enabled tools.\n\n"
        "### `exec_command`\nExecute a shell command.\n\nexec tool declaration:\n```ts\n"
        "declare const tools: { exec_command(args: { cmd: string; workdir?: string; }): Promise<unknown>; };\n```\n\n"
        "### `apply_patch`\nEdit files with a freeform patch.\n\nexec tool declaration:\n```ts\n"
        "declare const tools: { apply_patch(input: string): Promise<unknown>; };\n```")},
]}]
COUNTERS = ("requests", "native_patch_available_requests", "native_patch_alias_requests",
            "native_patch_calls", "first_attempt_patch_calls", "native_js_calls", "bridge_calls",
            "invalid_tool_attempts", "tool_retries", "failed_responses", "incomplete_responses",
            "stream_failures", "stream_disconnects", "generated_tokens")


def challenge(case):
    original = fixture(secrets.token_hex(8)).decode("utf-8")
    expected = "\n".join(["*** Begin Patch", "*** Update File: qwen.config.toml", "@@",
                          "-" + OLD.decode(), "+" + NEW.decode(), "*** End Patch"]) + "\n"
    prompt = ("Synthetic patch-generation test. The complete contents of qwen.config.toml are supplied below. "
              "Update the exact relative path qwen.config.toml. "
              "Change only max_concurrent_threads_per_session from 5 to 15. "
              "Use the dedicated apply_patch tool exactly once. No shell, JavaScript or file inspection. "
              "Use a minimal @@ hunk with only the removed and added lines, no context lines.\n"
              "FILE_START\n" + original + "FILE_END\n")
    if case == "stress":
        expected = stress_patch()
        prompt += ("In the same patch, after updating the file, add payload.txt with exactly the "
                   "following contents, preserving spaces and LF newlines. Prefix every added "
                   "line including empty lines with +. The markers are not file contents.\n"
                   "PAYLOAD_START\n" + stress_payload().decode("utf-8") + "PAYLOAD_END\n")
    return prompt, expected


def assess(result, expected, details=None, *, show_patch=False):
    # A report can distinguish a correct native envelope from the exact
    # patch-content gate without executing model-generated code.
    if details is not None:
        details["canonical_patch"] = patch_description(expected, show_patch)
    if result.get("status") != "completed":
        return False, "response_not_completed"
    calls = [i for i in result.get("output", []) if i.get("type") in
             ("custom_tool_call", "function_call", "tool_search_call", "local_shell_call")]
    if len(calls) != 1:
        return False, "expected_one_tool_call"
    item = calls[0]
    if item.get("type") != "custom_tool_call" or item.get("name") != "exec" or item.get("namespace") != "functions":
        return False, "unexpected_wire_tool"
    prefix = "text(await tools.apply_patch("
    source = item.get("input", "")
    if not isinstance(source, str) or not source.startswith(prefix) or not source.endswith("));"):
        return False, "native_patch_not_selected"
    try:
        raw = json.loads(source[len(prefix):-3])
    except ValueError:
        return False, "patch_wrapper_invalid"
    if not isinstance(raw, str):
        if details is not None:
            details["actual_patch_type"] = type(raw).__name__
        return False, "patch_differs_from_canonical_fixture"
    actual = raw.removesuffix("\n")
    canonical = expected.removesuffix("\n")
    if details is not None:
        details["actual_patch"] = patch_description(raw, show_patch)
        details["canonical_match"] = actual == canonical
        if actual != canonical:
            # Character index is stable for Unicode, independent of byte encoding.
            at = next((i for i, (a, b) in enumerate(zip(actual, canonical)) if a != b),
                      min(len(actual), len(canonical)))
            details["first_difference"] = {
                "character_index": at,
                "expected_line": canonical.count("\n", 0, at) + 1,
                "actual_line": actual.count("\n", 0, at) + 1,
                "expected_ends_here": at == len(canonical),
                "actual_ends_here": at == len(actual),
            }
    if actual != canonical:
        return False, "patch_differs_from_canonical_fixture"
    return True, None


def patch_description(patch, show_patch=False):
    encoded = patch.encode("utf-8", errors="surrogatepass")
    record = {"utf8_bytes": len(encoded), "characters": len(patch),
              "sha256": hashlib.sha256(encoded).hexdigest(),
              "lines": len(patch.splitlines())}
    if show_patch:
        # Bound report size; this is a synthetic, generation-only fixture.
        # No model-generated file paths, source or patch commands are executed.
        record["text"] = patch[:65536]
        record["truncated"] = len(patch) > 65536
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    p.add_argument("--case", choices=("simple", "stress"), default="simple")
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh"), default="none")
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--show-patch", action="store_true",
                   help="Include bounded expected and generated patch text in the synthetic report; never execute it")
    args = p.parse_args()
    if args.report.exists() or not 10 <= args.timeout <= 120:
        p.error("choose a fresh report and a timeout of 10–120 seconds")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    record = {"mode": "live_generation_only", "case": args.case, "effort": args.effort,
              "max_output_tokens": 4096, "host_execution": False, "passed": False}
    started = time.monotonic()
    try:
        model = checked_models(fetch_catalog(args.base))[0]["slug"]
        record["model"] = model
        before = fetch(args.base, "/codex/diagnostics", timeout=5)
        record["server_instance"] = before.get("instance_id")
        record["preflight"] = {key: before.get(key) for key in (
            "active_requests", "active_compactions", "replicas_reporting", "replicas_expected",
            "dflash_loaded", "tool_grammar_enabled")}
        if (before.get("active_requests") or before.get("active_compactions")
                or before.get("replicas_reporting") != before.get("replicas_expected")):
            record["blocked"] = True
            raise RuntimeError("Run on an idle, fully ready server")
        if not all(k in before for k in COUNTERS):
            record["blocked"] = True
            raise RuntimeError("Update and restart QEngine before testing")
        prompt, expected = challenge(args.case)
        result = fetch(args.base, "/responses", {
            "model": model, "input": prompt, "tools": TOOLS, "tool_choice": "auto",
            "parallel_tool_calls": False, "store": False, "temperature": 0,
            "reasoning": {"effort": args.effort, "summary": "none"},
            "max_output_tokens": record["max_output_tokens"]}, timeout=args.timeout)
        record["patch_comparison"] = {}
        record["passed"], record["failure_stage"] = assess(
            result, expected, record["patch_comparison"], show_patch=args.show_patch)
        record["usage"] = result.get("usage", {})
        after = fetch(args.base, "/codex/diagnostics", timeout=5)
        delta = {k: after[k] - before[k] for k in COUNTERS}
        record["diagnostics_delta"] = delta
        if (before["instance_id"] != after["instance_id"] or delta["requests"] != 1
                or delta["native_patch_alias_requests"] != 1
                or delta["native_patch_calls"] != 1 or delta["first_attempt_patch_calls"] != 1
                or any(delta[k] for k in ("bridge_calls", "invalid_tool_attempts", "tool_retries",
                                          "failed_responses", "incomplete_responses",
                                          "stream_failures", "stream_disconnects"))):
            record["passed"] = False
            record["failure_stage"] = record.get("failure_stage") or "diagnostics_gate_failed"
        if record["usage"].get("output_tokens", 4097) > record["max_output_tokens"]:
            record.update(passed=False, failure_stage="output_budget_exceeded")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as ex:
        record.update(passed=False, error=str(ex) if isinstance(ex, RuntimeError) else type(ex).__name__)
    record["elapsed_s"] = round(time.monotonic() - started, 3)
    args.report.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    # Preserve the opt-in patch report in the child JSON. Print a compact
    # copy without raw text so runner output tails remain useful.
    if record.get("blocked"):
        print("BLOCKED: " + record["error"], flush=True)
    console = dict(record)
    if "patch_comparison" in console:
        console["patch_comparison"] = {
            key: {k: v for k, v in value.items() if k != "text"} if isinstance(value, dict) else value
            for key, value in record["patch_comparison"].items()
        }
    print(json.dumps(console, indent=2), flush=True)
    return 0 if record["passed"] else 2 if record.get("blocked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
