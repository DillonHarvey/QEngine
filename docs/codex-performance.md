# Sustained Codex performance

The 4K, 32K and 128K live prewarm probes passed on the dual RTX 3090 server
before this update. They demonstrate native cache reuse, not agent throughput.
The new suite separates transport/CPU savings, physical GPU work and model
tool correctness. Run on an otherwise idle server with the same model, power
limits, DFlash settings, reasoning budget and RAM/VRAM pool configuration
for each comparison.

## Controlled real-inference workload

Install the pinned requirements and restart the updated server. The test
uses Python's persistent HTTP connection and a native WebSocket client. No
extra package besides the server's websockets dependency is required.

    python tests/custom/codex_benchmark_workload.py --mode sustained --single-turns 50

Runs 50 sequential model-generated fixture calls in one session plus a final
answer for each of HTTP full replay, WebSocket full replay and WebSocket
delta continuation. The fixture returns a new random receipt and numbered
read result. Incorrect step/receipt, duplicate calls, unexpected tools,
failure/incomplete responses or final receipt mismatch fail that agent.
The first turn primes each session and is separately reported; subsequent
turns are not artificially warmed. The fixture never runs a model-generated
command.

    python tests/custom/codex_benchmark_workload.py --mode matrix --agents 1,4,8,16 --turns 10 --report codex-concurrency.json

Compares the same workload at each concurrency. Independent sessions share
only the identical initial prefix within a phase; unrelated histories never
merge. These are independent API agents, not actual CLI-spawned subagents.
For real Codex host execution, MCP, JS, and child-agent compatibility use
the separate codex_live_acceptance.py suite described in
codex-code-mode-acceptance.md.

Use --transports ws-delta for a quicker baseline. --mode all (default) runs
both workloads. Each mode includes the final answer. --tool-choice auto
tests unconstrained model behavior; the default forced tool selection is
for a repeatable transport/scheduler workload, not a model intelligence
benchmark. --context-words controls the initial context (3072 repetitions
of four words by default); actual token counts are reported. --result-bytes
controls tool-output payload size. --tool-delay-ms simulates a client tool
waiting before the result is returned.

## Summary overhead

    python tests/custom/codex_benchmark_workload.py --mode sustained --single-turns 50 --transports ws-delta --effort low --summary auto --max-output-tokens 4096 --report codex-summary-auto.json

Repeat with --summary none for the no-summary reference. For an exact
automatic-summary scheduling A/B, restart the same server with
QE_CODEX_ASYNC_SUMMARIES=0, retain identical settings and run the same auto
command with a different report path. Restore the default afterward.
Check summary_tool_fast_path and summary_items; if no reasoning is
generated, the summary fast path was not exercised. Automatic ephemeral
tool-turn summaries are immediate validated action summaries; detailed
final summaries still use model inference. Stored background enrichment
waits for a quiet 750 ms foreground interval and cancels on new Responses
work. The test uses store=false; it intentionally does not create durable
history or exercise stored enrichment. CPU regression tests cover
enrichment, cancellation, session ownership and foreground priority.

## Cache pressure and throughput

    python tests/custom/codex_benchmark_workload.py --mode matrix --agents 1,4,8,16 --turns 10 --transports ws-delta --context-words 8192 --result-bytes 8192 --report codex-cache-pressure.json

Increase the context gradually according to the actual fitted pool and
per-sequence context limit. Do not assume RAM archive capacity equals
simultaneously resident KV capacity. --require-evictions is an optional
gate: it fails if no native eviction was observed. The default reports
actual events without claiming eviction was exercised when it wasn't.

Per-phase reports contain p50/p95 tool-ready and terminal latency,
initial-turn latency, validated tool calls per wall second, client output
tokens per wall second, physical main generation (including retries),
scheduler step tokens per wall second, wire JSON bytes, logical/cached
input, computed prefill, CPU prompt construction/encoding, prefix reuse,
summary inference, and native pool grow/move/evict/pause/resume deltas.
The lightweight /v1/codex/performance endpoint samples aggregate slot
occupancy, retained slots, KV tiers and per-worker scheduler/GPU metrics.
Peak samples are sampled lower bounds, not exact event maxima. HTTP is
persistent rather than a new TCP connection per turn.

The first turn includes cold-prefix work; transport phase tags intentionally
differ. To compare warm HTTP vs WebSocket use the continuation-only fields
and check the actual cached-token counts. With reasoning enabled, full
wire replay may omit raw hidden reasoning that delta history retains;
do not assume identical logical prompts in that configuration. JSON byte
counts exclude network framing/TLS. CPU timings aggregate work across
requests rather than wall time.

## CPU hot path switches

- QE_CODEX_RENDERED_PREFIX=1 (default): bounded exact connection-local
  rendered token prefix reuse. Set to 0 for the ordinary segmented tokenizer.
- QE_MARKER_MEMO=1 (default): memoize exact long strings in marker protection.
  Set to 0 for the original marker scan.
- QE_CODEX_ASYNC_SUMMARIES=1 (default): immediate automatic tool summaries and
  optional bounded, foreground-preemptible stored enrichment.
- Existing QE_CODEX_SLOT_TTL_MS and native pressure/reuse policy are unchanged.

All paths still render the authoritative checkpoint template; no speculative
message-level concatenation bypasses template semantics. The prefix memo
requires exact text and tokenizer identity and invalidates after eviction of
a token segment. Its hit counters are CPU token reuse, not GPU KV reuse.
Switches require a server restart for a controlled A/B. Old native cache
archives are not deleted.

## Actual Codex CLI workload

    python tests/custom/codex_benchmark_cli.py --mode sustained --single-turns 50

    python tests/custom/codex_benchmark_cli.py --mode matrix --agents 1,4,8,16 --turns 10

This separate workload launches the installed real Codex CLI, with its native JavaScript host and a private read-only MCP fixture. Every session uses a disposable CODEX_HOME and synthetic workspace (no user profile or configured MCP servers are copied). The fixture's audit verifies all 50 calls in order with valid receipts. The runner also inspects its own disposable rollout to verify each step's result was replayed to the model through a separate call identity, rejecting a script that batches or loops all steps in one cell. Run it only on the idle local server; model-generated code still runs under Codex's read-only sandbox and approval policy. HTTP and WebSocket phases use the same real CLI, and inter-tool latency includes client host and model overhead. These are concurrent independent CLI sessions, not parent/child subagent spawning. The real child-agent smoke test remains separate. The installed client must support named profiles and the Code Mode host; CI targets 0.174.0. Use --effort low --summary auto to include reasoning summary overhead. Any unexpected model behavior is reported as a failed session rather than silently counted as a successful tool call.
