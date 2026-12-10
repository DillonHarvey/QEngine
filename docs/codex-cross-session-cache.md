# Cross-session prefix reuse

The engine does not use a Codex session ID or response ID to authorize a KV hit. The Flash/Qwen4 path compares actual prompt tokens and the steering key across its resident slots, archived sequences, pinned prefixes and compatible disk manifests. Model/layout fingerprints protect the disk archive. `store:false` controls Responses history, not live prefix lookup.

## Fixes

- A repeat of an exact prompt needs a restorable state at or before its penultimate token, since generation still processes the last input token. Previously the Flash scheduler omitted that checkpoint for short prefills (default cutoff 4096); a checkpoint at the prompt end cannot serve the exact retry. `FLASH_REPEAT_PREFIX=1` (default) requests the penultimate checkpoint, including pipeline batches that would otherwise round it backward. Set `FLASH_REPEAT_PREFIX=0` to restore the former policy. Extra checkpoints cost host memory and can add one short prefill pass; normal archive limits remain in force.
- Disk lookup accepts a compatible penultimate checkpoint even when the gain is smaller than the ordinary minimum; it still checks exact token identity, KV coverage and fingerprint.
- Independent replica workers have separate pools. The router now remembers the common instructions/tools head and keeps identical short prefixes on warm workers, even below the usual sticky threshold. This is only a routing hint; a worker validates cache identity.
- Set `FLASH_CACHE_TRACE=1` before launching to log prompt length, longest matching token prefix in memory, restored tokens, system-end hint and source without logging private prompt text.

Tokenization cache hits are not GPU prefill/KV hits. The definitive client metric is `usage.input_tokens_details.cached_tokens` from Responses API. Different tokens before a later matching block prevent exact KV reuse of that block: KV depends on preceding context. Cache capacity, recurrent-state checkpoint availability, model/build changes, or disk write/read delays can still cause misses. A rebuild can invalidate older native cache manifests.

## Verify against the real server

```powershell
python tests/custom/test_codex_cross_session_http.py http://127.0.0.1:8080 qwen4-35b-a3b-qengine
```

The script sends short and long identical prompts, and a different task with the same long header, from independent session identities with no previous response ID. It verifies actual reported KV reuse in both streaming and non-streaming requests. To test persistence, run with `--phase warm`, gracefully restart the same build/model/cache directory, then run with `--phase restore`. This requires the real GPU server; CPU CI only verifies policy and routing, not CUDA execution.


## Conversation isolation and AGENTS.md

A fresh Responses request (no `previous_response_id`) is built solely from its own
instructions, tools and input. Neither the token store nor the KV archive may add
historical messages. A continuation may explicitly reference a stored response;
a session mismatch is rejected, and a verified full replay or exact output-only
replay is recognized instead of prepending a duplicate transcript. Ambiguous
overlaps with a known output item ID fail with an actionable error. Legacy stored
responses without session/fingerprint metadata still require an explicit ID.

Qwen4 initial Codex prompts can contain AGENTS.md/setup as leading user messages.
If the rendered template has multiple leading user turns and the shared portion
is substantial, the native checkpoint hint is placed at the actual boundary before
the final initial user turn. This does not change the input or claim a cache hit:
the engine still validates exact prefix and recurrent/KV state. If the template
combines setup and task into one message, normal exact-prefix and divergence
checkpoints apply. If an environment or tool change precedes the instructions,
exact KV reuse can stop earlier.

The token store now persists marker-protected segments under a separate namespace
that fingerprints the marker mapping and tokenizer, and refreshes frequently read
disk entries. Generated assistant IDs are matched by exact text rather than
whitespace-stripped text; protected content always uses its proper encoder.

By default the Responses adapter emits content-free diagnostics:

```
[codex] context mode=fresh wire_bytes=... input_items=... inherited_messages=0 replayed_items_removed=0 prompt_messages=...
[codex] tokens mode=fresh context=12000 kv_cached=11800 prefill_computed=200
```

Set `QE_CODEX_CONTEXT_TRACE=0` to disable. `context` is logical input size,
including cached tokens; `prefill_computed` is new prefill work. The cache pool
can hold many conversations without increasing an individual request's logical
context. An unmodified Codex CLI still reads and sends its AGENTS.md instructions:
server-side token/KV reuse avoids re-tokenizing/re-prefilling identical segments,
not the client's local file read or network transfer. Custom clients may use the
existing explicit content-reference endpoint instead.

The live regression also warms a substantially larger stored conversation and
then verifies that a new independent session retains the small original context
and reuses its leading AGENTS.md prefix.

## Rejected replies and prompt-only retention

An incomplete Responses reply (including `max_output_tokens`, cancellation, shutdown,
generation guard or empty output) must not publish its generated branch. The Flash
native API now accepts the original request's input length separately from hard
discard. It drains the slot, retains only committed recurrent checkpoints within
the verified input boundary and copies only the covered input KV rows to the
bounded host archive. It then releases the GPU slot rather than exposing a
truncated history with the wrong live recurrent state. No rejected generated
tokens are added to the response token/corpus cache. Shared backing segments can
straddle the logical boundary; their out-of-range rows are not restorable.
If memory is insufficient, an earlier committed covered checkpoint may survive;
without a valid checkpoint, the request is discarded. GPU faults, inconsistent
pipeline state and unexpected exceptions still use hard invalidation. Parked
Codex requests cancelled or stopped by shutdown use the same input-only policy,
without modifying a conversation now owned by a later request. Older native
libraries keep the previous conservative discard behavior until rebuilt.

Qwen4 now defaults to `FLASH_DISK_MIN_TOKENS=1` so even short valid input
checkpoints are eligible for persistence. The disk budget, LRU, write throttling
and the environment override remain active; use 2048 to restore the former
short-prompt disk policy if needed. Rebuild once, then run the warm and restore
phases on the **same** native build, model, layout and cache directory.
The regression explicitly checks a response that exhausts its output limit, both
non-streaming and streaming, rather than increasing the output cap.

The CPU archive-policy unit runs on Windows and Ubuntu. CUDA compilation and
live deterministic GPU reuse (including cancellation, parked replies, restart
and concurrent agents) are separate verification gates.

## Active-first hybrid KV and SSD cold storage

With `FLASH_KV=hybrid`, the default `FLASH_KV_ACTIVE_FIRST=1` gives current
requests first claim on the VRAM prefix rather than retaining idle histories
until the entire combined pool fills. Idle conversations are incrementally
archived and their regions released even when the expert cache is not under
pressure. Ready/small idle copies can be reclaimed at admission; active slots
are promoted into lower free VRAM gaps at scheduler maintenance points.
Active prefill, paused/parked requests and a protected restore source are not
cold victims. If a large idle region cannot be archived promptly, it can move
temporarily to available RAM to make room for active requests. The live RAM
tier remains available for active overflow.

The native disk writer continues asynchronously. Only a successful commit of
the matching snapshot, with its manifest still indexed and not being replaced
or read, allows a cold RAM conversation owner to be removed. Shared live
references and the separate pinned system-prefix cache remain valid. Disk
restores are protected from immediate re-demotion by a short grace period.
Completed request dashboard labels remain historical snapshots, not claims of
current residency.

Defaults and optional overrides:

- `FLASH_KV_ACTIVE_FIRST=0`: restore the former hybrid reclaim behavior.
- `FLASH_KV_IDLE_S=2`: short idle grace; active VRAM pressure bypasses it.
- `FLASH_KV_COLD_COPY_MB=128`: optional archive chunk target in MiB per card
  (at least one KV period; a final recurrent-state copy may be additional).
- `FLASH_KV_DISK_RESTORE_GRACE_S=10`: allow a queued restore to be consumed.
- The server's existing `--disk-cache` / `--disk-cache-gb` (default 64 GiB)
  select the persistent directory and budget. Active-first queues cold writes
  without the ordinary per-conversation minimum write interval; the existing
  disk queue, checksum, deduplication, LRU and failure backoff still apply.

Without a usable disk cache, VRAM reclaim can stage a bounded RAM archive
under active contention but cannot promise persistence. A context larger than
the host archive staging budget cannot be guaranteed a complete SSD snapshot
by the current writer; temporary RAM relocation or ordinary pressure-driven
cache misses/re-prefill are possible. Pinned allocator capacity, model weights,
indexer keys and the VRAM block cache remain reserved independently of occupied
KV tokens. Monitor actual live tier usage and archive bytes, not just process
memory. Rebuilding native code may select a new compatible cache namespace;
older files are not deleted by that change. Verify with the existing native
`hybrid-kv` / `disk-kv` tests and concurrent GPU requests spanning the tier
boundary, including an idle-to-SSD-to-active restore.
