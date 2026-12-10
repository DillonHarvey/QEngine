"""Measure native warmup/cache reuse and real HTTP vs WS latency on a running GPU server.

No model downloads or server changes. This deliberately creates distinct cold prompts
and measures the warmup cost separately. Run on an otherwise idle local server.
"""
import argparse
import json
import statistics
import time
import uuid
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urlunsplit

from websockets.sync.client import connect


def read_json(url):
    with urlopen(url, timeout=30) as reply:
        return json.load(reply)


def request_body(model, prompt):
    return {"model": model, "input": prompt, "stream": True, "store": False,
            "reasoning": {"effort": "none", "summary": "none"},
            "temperature": 0, "max_output_tokens": 64}


def consume(events, start):
    first = None
    chunks = []
    for event in events:
        kind = event.get("type")
        if kind == "response.output_text.delta":
            if first is None:
                first = time.perf_counter()
            chunks.append(event.get("delta", ""))
        if kind in ("error", "response.failed", "response.incomplete"):
            raise RuntimeError("Request failed: " + json.dumps(event))
        if kind == "response.completed":
            response = event["response"]
            usage = response.get("usage") or {}
            return {
                "id": response["id"],
                "seconds": round(time.perf_counter() - start, 6),
                "ttft_seconds": round(first - start, 6) if first is not None else None,
                "input_tokens": usage.get("input_tokens", 0),
                "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "text": "".join(chunks),
            }
    raise RuntimeError("Stream ended without response.completed")


def websocket_request(ws, body, timeout):
    start = time.perf_counter()
    ws.send(json.dumps(dict(body, type="response.create")))
    def events():
        while True:
            yield json.loads(ws.recv(timeout=timeout))
    return consume(events(), start)


def http_request(url, body, timeout):
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json",
                      "Accept": "text/event-stream"}, method="POST")
    start = time.perf_counter()
    with urlopen(request, timeout=timeout) as reply:
        def events():
            for line in reply:
                if line.startswith(b"data:"):
                    data = line[5:].strip()
                    if data and data != b"[DONE]":
                        yield json.loads(data)
        return consume(events(), start)


def prompt(tag, words):
    return (tag + "\n" + ("Cache verification context. " * words) +
            "\nReply with exactly QENGINE_OK. Do not explain.")


def public(row):
    return {k: v for k, v in row.items() if k not in ("id", "text")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--words", type=int, default=1024,
                   help="repetitions of a four-word synthetic phrase")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--report", default="codex-live-websocket.json")
    args = p.parse_args()
    if args.rounds < 1 or args.words < 1:
        p.error("rounds and words must be positive")
    base = args.base.rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme not in ("http", "https"):
        p.error("base must be HTTP(S)")
    ws_url = urlunsplit(("wss" if parsed.scheme == "https" else "ws", parsed.netloc,
                         parsed.path + "/responses", "", ""))
    catalog = read_json(base + "/codex/models")
    if not catalog.get("supports_websockets") or not catalog.get("supports_prefill_only"):
        raise RuntimeError("Server lacks native prefill-only WebSocket support; rebuild/restart the engine")
    model = args.model or next(m["slug"] for m in catalog["models"] if m["visibility"] == "list")
    before = read_json(base + "/codex/diagnostics")
    rows = []
    for i in range(args.rounds):
        tag = uuid.uuid4().hex
        cold = http_request(base + "/responses", request_body(model, prompt("HTTP_" + tag, args.words)),
                            args.timeout)
        body = request_body(model, prompt("WS_" + tag, args.words))
        with connect(ws_url, proxy=None, open_timeout=30, close_timeout=2, max_size=16 * 1024 * 1024) as ws:
            warm = websocket_request(ws, dict(body, generate=False), args.timeout)
            delta = dict(body, input=[], previous_response_id=warm["id"])
            generated = websocket_request(ws, delta, args.timeout)
            # An independent full replay must render the same prompt, without
            # accidentally inheriting the preceding assistant turn.
            replay = websocket_request(ws, body, args.timeout)
        exact = warm["input_tokens"] > 0 and generated["cached_tokens"] >= warm["input_tokens"]
        row = {"round": i+1, "http": public(cold), "warmup": public(warm),
               "ws_continuation": public(generated), "ws_full_replay": public(replay),
               "warmup_emitted_zero_tokens": warm["output_tokens"] == 0,
               "warm_prefix_reused": exact,
               "greedy_replay_matches": bool(generated["text"]) and generated["text"] == replay["text"],
               "ws_total_seconds": round(warm["seconds"] + generated["seconds"], 6)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    after = read_json(base + "/codex/diagnostics")
    fields = ("websocket_gpu_warmups", "websocket_warmup_computed", "websocket_warmup_cached",
              "websocket_gpu_warmup_errors", "kv_retention_grants", "kv_retention_refused",
              "summary_tool_fast_path")
    counters = {k: after.get(k, 0)-before.get(k, 0) for k in fields}
    passed = (all(r["warmup_emitted_zero_tokens"] and r["warm_prefix_reused"] and
                  r["greedy_replay_matches"] for r in rows) and
              counters["websocket_gpu_warmups"] >= args.rounds and
              counters["websocket_warmup_computed"] > 0 and not counters["websocket_gpu_warmup_errors"])
    def median(key):
        vals = [r[key]["ttft_seconds"] for r in rows if r[key]["ttft_seconds"] is not None]
        return statistics.median(vals) if vals else None
    report = {"model": model, "passed": passed, "rows": rows, "counter_deltas": counters,
              "median_http_ttft_seconds": median("http"),
              "median_ws_after_warmup_ttft_seconds": median("ws_continuation"),
              "median_http_total_seconds": statistics.median(r["http"]["seconds"] for r in rows),
              "median_ws_including_warmup_seconds": statistics.median(r["ws_total_seconds"] for r in rows),
              "note": "Different cold prefixes and warm replay. Includes warmup cost; not a throughput benchmark."}
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
