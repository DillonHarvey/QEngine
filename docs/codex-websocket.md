# Codex Responses WebSocket transport

The single-server QEngine API exposes native WebSocket upgrades on the same
/v1/responses path as HTTP POST. The live Codex model catalog advertises this
capability when the websockets dependency is installed. The qwen profile
refresh sets supports_websockets accordingly; the API base URL remains HTTP.
Codex 0.174.0 negotiates the upgrade and retains its own HTTP fallback.

The transport accepts flat response.create frames, sends Responses events as
JSON without wrapping them in SSE, and invokes the existing tool validation,
history isolation, retries, response completion and inference scheduler.
The same socket can submit incremental input with previous_response_id.
Even store=false responses can continue using the latest response retained
in connection-local RAM. They are not placed in the shared durable response
store. On disconnect that state disappears; an uncached previous ID returns
previous_response_not_found, allowing the client to replay input. Stored
responses keep the existing HTTP history behavior. A new create without
previous_response_id is independent of earlier requests. Named stream_id
lanes are FIFO, and distinct lanes may run concurrently (16 active and
32 named lanes, bounded queued frames and response history).
Browser Origin headers are rejected; the native CLI does not send them.

generate:false invokes GPU prefill-only on supported Flash/Qwen text engines.
The same native chunked scheduler computes the prompt through its penultimate
row, preserving the actual next input token for MTP KV fill. No speculative
initialisation or decode occurs, no output token is accepted, and no fake
assistant turn is added. Existing intermediate prefill kernels can compute
unused greedy candidates; the warmup does not use them. The next request
must still pass exact token and steering-key validation. Unsupported native
libraries, mode-B pipeline, non-batched prefill, multimodal requests or
cache_prompt=false use protocol-only warmup. Set QE_CODEX_GPU_WARMUP=0 to
disable native warmup.

Completed WebSocket requests receive a best-effort idle slot lease
(QE_CODEX_SLOT_TTL_MS=10000, 0 disables, maximum 60000). A lease does not
make a cache entry exclusive or reserve an active decode seat. Unleased idle
slots are preferred for eviction; memory pressure and actual admission
can revoke any lease. Native retention is bounded to half the slots and
half the current pool periods. Hybrid pools can include host-resident rows;
no extra GPU memory is allocated. Normal cache identity and persistence
rules apply; rebuilding an incompatible native fingerprint may require a
cold prefill. Tool validation and persistent cache configuration are unchanged.
Automatic tool-turn summaries report the validated actions immediately,
without a blocking auxiliary inference. Stored turns may receive a separate
bounded idle-time model-generated summary at /v1/codex/summaries/{response_id},
scoped to their original session. Ephemeral turns do not retain a background
summary. Final answers and explicit concise/detailed requests keep the
standard in-stream model-generated summary. Set QE_CODEX_ASYNC_SUMMARIES=0
for the original blocking behavior. No unsolicited post-terminal events
are sent to Codex.

Independent replicas relay native WebSockets over Windows loopback TCP or
Linux Unix-domain sockets. The first request selects a ready worker using
the existing exact-prefix routing hints or the owner of a stored reference.
Each socket stays attached to that worker, including its named lanes.
Independent agent sockets can use different workers; a failed upstream
requires reconnect/full replay. Memory-only continuations are never moved
to a different worker. Single-process multi-GPU TP uses the native endpoint
without the relay.

## Verify

Install the current requirements, restart the server and open a fresh
codex --profile qwen session. Check the profile and the live catalog's
supports_websockets field. GET /v1/codex/diagnostics reports:

- websocket_connections and websocket_active_connections
- websocket_requests, websocket_continuations and websocket_warmups
- websocket_wire_bytes and websocket_errors
- the existing computed-prefill, cached-token and completion counters

CPU: python tests/custom/test_codex_websocket.py -v
Pinned real CLI: python tests/custom/codex_cli_smoke.py --websocket

The CLI smoke uses real tool execution and scripted inference; run a separate
live GPU workload for timing and cache correctness. Compare identical tasks,
reasoning effort and summary settings across HTTP and WS (set
QE_CODEX_WEBSOCKETS=0 and restart to force HTTP). Do not infer a GPU speedup
from transport counters alone.

### Live native acceptance (local GPU)

Run `python tests/custom/codex_live_websocket.py --rounds 3` against an idle local
QEngine. It checks actual native warmup counters, zero generated tokens during
warmup, same-prefix KV reuse, greedy replay parity and retention counters. It
reports HTTP and WS time to first text separately from combined warmup and
continuation duration in `codex-live-websocket.json`. A cold warmup does not
eliminate prefill work; it moves it ahead of generation. The benchmark does not
assert a speedup, and it exits nonzero if its native acceptance checks fail.
