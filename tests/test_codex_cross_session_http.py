"""Live GPU regression: independent Responses API sessions (no previous_response_id).

Usage: python tests/test_codex_cross_session_http.py [url] [model] [--phase live|warm|restore]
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


def ask(text, instructions="", stream=False):
    session = str(uuid.uuid4())
    body = {"model": args.model, "input": [{"role": "user", "content": text}],
            "instructions": instructions, "store": False, "stream": stream,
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
    usage = result["usage"]
    cached = usage["input_tokens_details"]["cached_tokens"]
    total = usage["input_tokens"]
    print(f"session={session[:8]} prompt={total} cached={cached} new={total-cached}", flush=True)
    return total, cached


if args.phase == "warm":
    ask("QEngine cross-session regression: hey")
    ask("QEngine cross-session regression: task A", HEADER)
elif args.phase == "restore":
    n, c = ask("QEngine cross-session regression: hey")
    assert c >= n - 1, (n, c, "short exact prompt did not restore")
    n, c = ask("QEngine cross-session regression: task A", HEADER, stream=True)
    assert c >= n - 1, (n, c, "long exact prompt did not restore")
else:
    ask("QEngine cross-session regression: hey")
    n, c = ask("QEngine cross-session regression: hey", stream=True)
    assert c >= n - 1, (n, c, "short independent session missed KV")
    ask("QEngine cross-session regression: task A", HEADER)
    n, c = ask("QEngine cross-session regression: task A", HEADER, stream=True)
    assert c >= n - 1, (n, c, "long independent session missed KV")
    n, c = ask("QEngine cross-session regression: task B", HEADER, stream=True)
    assert c >= n * 0.8, (n, c, "shared instructions missed KV")
print("PASS", flush=True)
