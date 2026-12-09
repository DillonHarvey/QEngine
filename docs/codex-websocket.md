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

generate:false is a non-generating protocol warmup: validate and retain the
input for continuation, return an empty completed response with zero sampled
tokens. It is not yet GPU prefill-only warmup. Normal inference reuses the
existing exact-token KV cache; the transport does not pin GPU slots or change
native cache identity. Tool validation and persistent cache configuration are unchanged.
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

CPU: python tests/test_codex_websocket.py -v
Pinned real CLI: python tests/codex_cli_smoke.py --websocket

The CLI smoke uses real tool execution and scripted inference; run a separate
live GPU workload for timing and cache correctness. Compare identical tasks,
reasoning effort and summary settings across HTTP and WS (set
QE_CODEX_WEBSOCKETS=0 and restart to force HTTP). Do not infer a GPU speedup
from transport counters alone.
