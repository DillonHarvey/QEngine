# Codex tool transport

QEngine translates the client’s Responses declarations into Qwen’s existing function envelope. The client owns JavaScript evaluation, permissions, MCP servers, discovery, filesystem operations, cells and subagents.

## Native generation

The advertised custom exec receives one raw string named `input`. A request-local alias preserves namespaces when Qwen can only generate a flat function name. On the wire the original namespace, name, call ID and exact input are restored. The same response item ID identifies every SSE delta and the completed item. Wait is a separate client-declared function.

Framing adds one newline on either side of the value. Whitespace within the script survives. Use JavaScript escaping for lines that would be indistinguishable from envelope delimiters. The parser rejects ambiguous, duplicate and unfinished fields before exposing the batch. Ordinary text remains available with optional tool choice. A request with parallel calls disabled rejects the entire multi-call batch.

The template describes only tools available in the current request. The model can execute discovery JavaScript against the client catalog. On direct client tool-search replay, QEngine makes discovered schemas available to the model once and represents the result by identity. Compaction retains incremental schemas and scoped content needed to continue the same session.

## Recovery

QEngine can translate an old shell call only when the client declares the nested shell method with a recognized TypeScript signature. The fallback validates every supplied argument, JSON-escapes the operation as data and applies the current tool choice to the resulting call. It never adds a shell tool to the model’s advertised catalog. An explicitly declared direct shell keeps its own identity.

An invalid call can receive a short correction and up to two Code Mode retries by default. A short preamble is buffered so an invalid batch can be retried without repeating visible text. Once text is visible, failure produces a terminal event. Set `QE_CODEX_EMPTY_RETRIES` to a value from 0 through 3 to select the retry budget. A length or content-filter stop produces an incomplete response and discards partial tools.

## Observability

Open `/v1/codex/diagnostics` on the inference endpoint or the Codex tool transport panel on the dashboard. Counts start at server startup.

| Measurement | Meaning |
| --- | --- |
| Native JavaScript / bridge calls | Validated orchestration calls by generation path. Client execution outcomes belong to Codex. |
| Invalid / unknown / retries | Rejected generation attempts, unavailable top-level tools, and extra generations started for invalid tools. |
| First-attempt validity | Valid unbridged calls on the first attempt divided by first-attempt tool slots. Rejected batches contribute their attempted slots, including at least one for an unreadable envelope. The live runner also reports first-attempt native JavaScript calls divided by all delivered JavaScript/bridge calls. |
| Recovery rate | Retried invalid-tool turns that end with a validated tool, divided by distinct invalid-tool turns retried. |
| Logical / cached input tokens | First generation attempt for each original request. The cache count comes from native prefix reuse. |
| Computed prefill / retry prefill | Actual prompt tokens less cache reuse across all reported attempts, with the retry subset available separately. |
| Generated / retry / tool tokens | Verified generated output, the subset on subsequent attempts, and native Qwen token IDs within tool-call delimiters. Tool counts include incomplete envelopes. |
| Tool bytes / wire bytes | Compact UTF-8 JSON bytes for tool declarations on the latest request and cumulative HTTP request body bytes. The model declaration byte count uses the translated schemas before template-specific guidance. The rendered-token benchmark includes that guidance. |
| Discovery calls / returned declarations | Top-level search calls and declarations received over the wire, including replay. Discovery inside the client’s V8 cell is opaque. |
| Active requests / sessions | Concurrent accepted Responses requests and distinct identified threads among those requests. |
| Failed / disconnected streams | Failed terminal responses and streams that ended before their terminal frame was delivered. |

The Flash KV archive checks its native build, model, layout and exact token prefix. Qwen4 adds a signature of the effective tokenizer, chat template, parser layout version, checkpoint configuration and shard metadata. Changing tools changes the rendered token sequence at the point of divergence. A new signature leaves existing archives in place under ordinary eviction policy. The first request with a new signature may need a cold prefill.

## Replay and replica behavior

Codex 0.174 sends `thread-id` and `session-id`. The adapter scopes stored responses to the thread when both are present. Responses continuations and compaction requests carrying `previous_response_id` use the owning worker. Parallel call results identify their originating call position in the Qwen prompt even when the client returns them out of order. Multiple notifications from a running JavaScript cell retain the same call ID.

Durable replicas share scoped compaction snapshots in `codex-compaction/` under the configured disk cache. The opaque snapshot includes the live incremental catalog. Replay checks the owning scope before rendering the summary. Generic content references use a separate store. With no disk cache, a compaction reference names its originating worker and expires when that worker restarts. Requests combining memory-only references from different workers receive a replay-required error. Earlier unscoped `qe_compact_v1` references remain readable where their original content store is available.

Default Codex incremental notices withdraw or replace client tool declarations. The adapter understands the release's bundled notice wording. Arbitrary catalog wording overrides can require client redeclaration to convey an equivalent change. Host-owned discovery, asynchronous cell execution, tool permissions, and JavaScript syntax/runtime errors remain client responsibilities. QEngine checks the exec pragma, freeform envelope and function arguments. It does not evaluate JavaScript or independently validate arbitrary client freeform grammars.
