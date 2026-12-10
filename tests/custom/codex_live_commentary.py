"""Live commentary acceptance using only a synthetic read-only fixture.

No shell or MCP execution, workspace changes or hidden model fixtures.
The actual model must request the declared tool and consume its result.
"""
import argparse
import json
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_commentary import is_generic
from codex_live_regression import fetch
from codex_profile import checked_models, fetch_catalog, local_base

PHRASE = "I need to investigate this further."
TOOL = {"type": "function", "name": "read_fixture", "description": "Read the fixture value.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
COUNTERS = ("generic_terminal_rejected", "generic_commentary_suppressed",
            "generic_replay_omitted", "generic_summary_suppressed")


def messages(response):
    return [p.get("text", "") for item in response.get("output", [])
            if item.get("type") == "message" for p in item.get("content", [])
            if p.get("type") == "output_text"]


def valid(response):
    return response.get("status") == "completed" and not any(is_generic(t) for t in messages(response))


def probe(base, model, effort, timeout):
    value = "QE_FIXTURE_" + secrets.token_hex(8)
    user = {"role": "user", "content": "Use read_fixture once to obtain the fixture value. Report the returned value after reading it."}
    body = {"model": model, "store": False, "tools": [TOOL],
            "reasoning": {"effort": effort, "summary": "none"},
            "max_output_tokens": 8192, "temperature": 0, "input": [user]}
    out = {"tool_continuation": False, "final_answer": False, "legacy_replay": False}
    try:
        first = fetch(base, "/responses", body, timeout)
        calls = [i for i in first.get("output", []) if i.get("type") == "function_call"]
        if not valid(first) or len(calls) != 1 or calls[0].get("name") != "read_fixture":
            out["stage"] = "first_call"
            return out
        call = calls[0]
        if not isinstance(call.get("call_id"), str) or json.loads(call["arguments"]) != {}:
            out["stage"] = "call_contract"
            return out
        out["tool_continuation"] = True
        tool_result = {"type": "function_call_output", "call_id": call["call_id"], "output": value}
        final = fetch(base, "/responses", dict(body, input=[user, *first["output"], tool_result]), timeout)
        out["final_answer"] = (valid(final) and value in "\n".join(messages(final))
                               and not any(i.get("call_id") for i in final.get("output", [])))
        # Independently seed the exact old generic caption to verify the real
        # prompt replay path, not just the scripted transport fixture.
        seed_call = {"type": "function_call", "name": "read_fixture", "call_id": "call_seed_" + secrets.token_hex(8),
                     "arguments": "{}"}
        seed_result = {"type": "function_call_output", "call_id": seed_call["call_id"], "output": value}
        replay = fetch(base, "/responses", dict(body, input=[
            user, {"role": "assistant", "phase": "commentary", "content": PHRASE},
            seed_call, seed_result]), timeout)
        out["legacy_replay"] = (valid(replay) and value in "\n".join(messages(replay))
                                and not any(i.get("call_id") for i in replay.get("output", [])))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        out["error"] = type(exc).__name__
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="xhigh")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.trials <= 10 or not 10 <= args.timeout <= 600 or args.report.exists():
        p.error("Use 1-10 trials, timeout 10-600 and a fresh report")
    model = checked_models(fetch_catalog(args.base))[0]["slug"]
    before = fetch(args.base, "/codex/diagnostics")
    if before.get("active_requests") or before.get("replicas_reporting") != before.get("replicas_expected"):
        p.error("Use an idle, fully ready local server")
    if any(key not in before for key in COUNTERS):
        p.error("Server does not expose the commentary guard diagnostics; update and restart it")
    report = {"model": model, "instance": before["instance_id"], "effort": args.effort, "cases": []}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(args.trials):
        case = probe(args.base, model, args.effort, args.timeout)
        report["cases"].append(case)
        case["passed"] = all(case[k] for k in ("tool_continuation", "final_answer", "legacy_replay"))
        print(json.dumps(case), flush=True)
        if not case["passed"]:
            break
    after = fetch(args.base, "/codex/diagnostics")
    report["diagnostic_delta"] = {k: after[k] - before[k] for k in COUNTERS}
    report["passed"] = (after["instance_id"] == before["instance_id"]
                        and len(report["cases"]) == args.trials
                        and all(c["passed"] for c in report["cases"])
                        and report["diagnostic_delta"]["generic_replay_omitted"] >= args.trials)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Live commentary passed:", report["passed"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
