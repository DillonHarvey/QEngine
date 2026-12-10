"""Live GPU regression: independent Responses API sessions (no previous_response_id).

Usage: python tests/custom/test_codex_cross_session_http.py [url] [model] [--phase live|warm|restore]
Run warm, gracefully restart QEngine (same build/model/cache directory), then restore
to check disk persistence. No GPU is needed to run the CPU policy/routing tests.
"""
import argparse
import json
import urllib.request
import uuid

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("url", nargs="?", default="http://127.0.0.1:8080")
p.add_argument("model", nargs="?", default="qwen4-35b-a3b-qengine")
p.add_argument("--phase", choices=["live", "warm", "restore"], default="live")
args = p.parse_args()

HEADER = "\n".join("Cache regression instruction %04d: answer concisely and preserve meaning." % i for i in range(300))


AGENTS = "\n".join("AGENTS.md shared project instruction %04d: preserve behavior, check tests, and answer concisely." % i
                   for i in range(650))


def ask(text, instructions="", stream=False, setup=None, store=False, require_incomplete=False):
    session = str(uuid.uuid4())
    items = list(setup or []) + [{"role": "user", "content": text}]
    body = {"model": args.model, "input": items,
            "instructions": instructions, "store": store, "stream": stream,
            "metadata": {"session_id": session}, "reasoning": {"effort": "low", "summary": "none"},
            "temperature": 0, "max_output_tokens": 16}
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/responses",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                 "session_id": session})
    with urllib.request.urlopen(req, timeout=1800) as response:
        if stream:
            terminal = None
            for line in response:
                if line.startswith(b"data: "):
                    event = json.loads(line[6:])
                    if event["type"] in ("response.completed", "response.incomplete"):
                        terminal = event["response"]
                    elif event["type"] == "response.failed":
                        raise RuntimeError(event)
            if terminal is None:
                raise RuntimeError("No terminal Responses event")
            result = terminal
        else:
            result = json.load(response)
    if require_incomplete:
        assert result.get("status") == "incomplete", result.get("status")
        assert (result.get("incomplete_details") or {}).get("reason") == "max_output_tokens", result.get("incomplete_details")
    usage = result["usage"]
    cached = usage["input_tokens_details"]["cached_tokens"]
    total = usage["input_tokens"]
    print(f"session={session[:8]} prompt={total} cached={cached} new={total-cached}", flush=True)
    return total, cached


setup = [{"role": "user", "content": AGENTS}]
# Deliberately exceed the 16-token output cap: do not let a natural stop hide the regression.
REJECTED = "QEngine rejected-branch regression: write the numbers 1 through 200 in order, separated by commas."

if args.phase == "warm":
    ask(REJECTED, require_incomplete=True)
    ask("QEngine AGENTS regression: task A", HEADER, setup=setup)
    ask("QEngine cross-session regression: hey")
    ask("QEngine cross-session regression: task A", HEADER)
elif args.phase == "restore":
    n, c = ask(REJECTED, stream=True, require_incomplete=True)
    assert c >= n - 1, (n, c, "rejected reply's input did not restore from disk")
    n, c = ask("QEngine AGENTS regression: task B", HEADER, setup=setup, stream=True)
    assert c >= n * 0.8, (n, c, "shared leading user setup did not restore")
    n, c = ask("QEngine cross-session regression: hey")
    assert c >= n - 1, (n, c, "short exact prompt did not restore")
    n, c = ask("QEngine cross-session regression: task A", HEADER, stream=True)
    assert c >= n - 1, (n, c, "long exact prompt did not restore")
else:
    ask(REJECTED, require_incomplete=True)
    n, c = ask(REJECTED, stream=True, require_incomplete=True)
    assert c >= n - 1, (n, c, "length-limited response discarded its valid input KV")
    ask("QEngine cross-session regression: hey")
    n, c = ask("QEngine cross-session regression: hey", stream=True)
    assert c >= n - 1, (n, c, "short independent session missed KV")
    ask("QEngine cross-session regression: task A", HEADER)
    n, c = ask("QEngine cross-session regression: task A", HEADER, stream=True)
    assert c >= n - 1, (n, c, "long independent session missed KV")
    n, c = ask("QEngine cross-session regression: task B", HEADER, stream=True)
    assert c >= n * 0.8, (n, c, "shared instructions missed KV")
    baseline, _ = ask("QEngine AGENTS regression: task A", HEADER, setup=setup)
    old, _ = ask("Old conversation: " + " unrelated historical data" * 12000, HEADER,
                 setup=setup, store=True)
    assert old > baseline * 2, (old, baseline, "test history is not sufficiently large")
    fresh, cached = ask("QEngine AGENTS regression: task B", HEADER, setup=setup, stream=True)
    assert abs(fresh - baseline) < 32, (fresh, baseline, "old conversation inflated fresh context")
    assert cached >= fresh * 0.8, (fresh, cached, "AGENTS.md prefix was recomputed")
print("PASS", flush=True)
