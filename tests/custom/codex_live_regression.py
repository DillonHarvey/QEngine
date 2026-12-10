"""Small bounded live inference gate: no shell, MCP, or workspace edits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_profile import NoRedirect, checked_models, fetch_catalog, local_base


def fetch(base, path, body=None, timeout=120):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def probe(base, model, kind, nonce, size, timeout):
    started = time.monotonic()
    record = dict(kind=kind, prompt_padding_lines=size)
    try:
        sentinel = "QE_" + nonce
        padding = "\n".join(f"Reference line {i:05d}: unrelated example data." for i in range(size))
        prompt = padding + "\nReturn exactly " + sentinel + " and nothing else. No tools."
        if kind == "chat":
            result = fetch(base, "/chat/completions", {"model": model,
                           "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "enable_thinking": False, "max_tokens": 64}, timeout)
            choice = result["choices"][0]
            usage = result["usage"]
            answer = choice["message"].get("content") or ""
            record.update(generated=usage["completion_tokens"], prompt_tokens=usage["prompt_tokens"])
            record["passed"] = (choice["finish_reason"] == "stop" and answer.strip() == sentinel
                                and not choice["message"].get("tool_calls") and record["generated"] <= 64)
        else:
            body = {"model": model, "input": prompt, "store": False,
                    "reasoning": {"effort": "none", "summary": "none"},
                    "max_output_tokens": 64, "temperature": 0,
                    # Advertise a harmless synthetic host declaration to exercise
                    # Code Mode's optional-tool grammar when enabled. No tools
                    # are ever executed; any generated call fails this gate.
                    "tools": [{"type": "custom", "name": "exec",
                               "description": "Run JavaScript. ALL_TOOLS. Use only when needed."}],
                    "tool_choice": "auto"}
            if kind == "greeting":
                body.update(input="hey", reasoning={"effort": "xhigh", "summary": "none"})
                body.pop("max_output_tokens")  # check the actual default
                body.pop("temperature")
            result = fetch(base, "/responses", body, timeout)
            answer = "".join(p.get("text", "") for item in result.get("output", [])
                             if item.get("type") == "message" for p in item.get("content", [])
                             if p.get("type") == "output_text")
            usage = result["usage"]
            record.update(generated=usage["output_tokens"], prompt_tokens=usage["input_tokens"])
            good = (0 < len(answer.strip()) <= 240 and "up we go" not in answer.lower()
                    and record["generated"] <= 1024) if kind == "greeting" else (
                        answer.strip() == sentinel and record["generated"] <= 64)
            record["passed"] = (result["status"] == "completed" and good
                                and all(i["type"] in {"message", "reasoning"} for i in result["output"]))
        record["answer_length"] = len(answer)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        record.update(passed=False, error=type(exc).__name__)
    record["seconds"] = round(time.monotonic() - started, 2)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=local_base, default="http://127.0.0.1:8080/v1")
    p.add_argument("--dflash", choices=["on", "off"], required=True)
    p.add_argument("--grammar", choices=["on", "off"], required=True)
    p.add_argument("--concurrency", type=int, choices=[1, 2, 4, 8], default=2)
    p.add_argument("--trials", type=int, default=2)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.trials <= 20 or not 10 <= args.timeout <= 600:
        p.error("trials must be 1–20 and timeout 10–600 seconds")
    if args.report.exists():
        p.error("choose a fresh report path")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    model = checked_models(fetch_catalog(args.base))[0]["slug"]
    before = fetch(args.base, "/codex/diagnostics")
    if before.get("active_requests") or before.get("replicas_reporting") != before.get("replicas_expected"):
        p.error("use an idle, fully ready server")
    if before.get("dflash_loaded") is not (args.dflash == "on") or before.get("tool_grammar_enabled") is not (args.grammar == "on"):
        p.error("running engine configuration does not match requested flags")
    report = {"model": model, "instance": before["instance_id"], "dflash": args.dflash, "grammar": args.grammar,
              "concurrency": args.concurrency, "cases": []}

    def save():
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    sizes = (0, 48, 400, 1200, 24, 600, 80, 900)
    for trial in range(args.trials):
        report["cases"].append(probe(args.base, model, "greeting", "", 0, args.timeout))
        # Alternate endpoints while sharing the scheduler; measure actual lengths
        # instead of assuming that a particular string encodes to 494 tokens.
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            jobs = [pool.submit(probe, args.base, model, ("chat", "responses")[i % 2],
                                secrets.token_hex(4), size, args.timeout)
                    for i, size in enumerate(sizes)]
            report["cases"].extend(job.result() for job in jobs)
        save()
        print("trial", trial + 1, "passed", sum(c["passed"] for c in report["cases"]),
              "/", len(report["cases"]), flush=True)
        if not all(c["passed"] for c in report["cases"]):
            break
    after = fetch(args.base, "/codex/diagnostics")
    keys = ("failed_responses", "incomplete_responses", "stream_failures", "stream_disconnects",
            "invalid_tool_attempts", "generation_guard_stops")
    report["diagnostic_delta"] = {k: after[k] - before[k] for k in keys}
    report["passed"] = (after["instance_id"] == before["instance_id"] and
                        all(c["passed"] for c in report["cases"]) and not any(report["diagnostic_delta"].values()))
    save()
    print("Live regression passed:", report["passed"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
