# Codex P0: budget and subagent reliability

Codex CLI is the only owner of agent lifecycle and tools. QEngine supplies one
Responses turn at a time. A completed tool call means a validated call in the
response, **not** that the host executed it. The next host tool result is the
authority on whether a write succeeded.

## Inspect budgets

GET /v1/codex/diagnostics now contains active_budget_requests and the most
recent 128 recent_budget_requests (bounded across ready replicas).
Each record contains the response ID, hashed client thread/parent/turn IDs
where available, explicit client output limit, resolved preset limit, and
per-attempt native context room, effective output limit, actual thinking cap
and source, generated/remaining tokens, forced thinking close reason, stop
reason, parsed/validated calls, final status and local transport delivery.
Active native progress is sampled every 256 accepted tokens (and on finish),
with remaining_generation_capacity distinct from the request output budget.
The ordinary dashboard statistics omit detailed request records to avoid
shipping the entire ledger on every poll.
The [codex-budget] begin/end JSON log lines are enabled by default; set
QE_CODEX_BUDGET_TRACE=0 to silence them, not to disable in-memory measurement.
No prompt, file contents, tool arguments or raw client identities are logged.
Unknown final usage after a disconnect is null, not zero; the last sampled
native_generated_so_far remains available as a lower-bound observation. Replica delivery
means delivery to the router, not proof the end client received the frame.
A legacy backend without native stop metadata reports unclassified_length.

Presets and explicit client limits remain unchanged. The native job reserves
its answer tail against actual slot context room, not merely requested tokens.
Internal retries share the initial output cap and, when native thinking
accounting is available, the measured thinking budget. Guard interruptions
may be retried only within remaining capacity and only before visible output
or tool dispatch. True output exhaustion remains response.incomplete with
max_output_tokens. Context exhaustion is context_length_exceeded; guard or
other non-cap interruption is generation_interrupted, a retryable failure
under the tagged Codex 0.174.0 response parser. Partial batches never dispatch.
Existing host results remain authoritative; retry does not replay a write.

## Acceptance on the actual local model

Refresh the Qwen profile/catalog, restart QEngine and start a new Codex turn.
Run a representative project with several independently assigned workers and
capture the server log and diagnostics immediately afterward:

    curl.exe -s http://localhost:8080/v1/codex/diagnostics -o codex-budget.json

Compare each hashed worker thread's explicit and resolved caps, native stop
reason and total generated tokens; distinguish a client cap, context limit,
guard stop and invalid/empty tool batch. Check that the worker actually writes
and validates at least one section before its handover. Interrupt a worker
between acknowledged writes, resume it through Codex and verify completed
writes are not repeated. Check concurrent worker isolation, HTTP/SSE and
WebSocket behavior, and deliberately small explicit output budgets.
Historical failing worker limits cannot be reconstructed without the original
request bodies/usage or server logs; do not infer them from preset defaults.
CPU fixtures are not proof of live Qwen/DFlash2 reliability.
