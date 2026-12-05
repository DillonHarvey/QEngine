# Experimental Qwen4 DFlash2 shared persistent cache

Status: implementation branch, NOT production validated. Requires a rebuilt native engine from this branch. Do not enable by default or merge before GPU parity passes. The original DFlash2 branch remains independent.

## Design

All clients of one QEngine API process share the existing native conversation archive and prefix checkpoints. The experimental DFlash2 mode restores only target checkpoints at or before prompt length minus the 2,048-token draft window. It recomputes the remaining target rows and reconstructs the draft state, never loading stale draft taps. A second checkpoint near the stable system/tool prefix improves sharing between different user messages. Full native reuse requires exact token-prefix, model, layout and steering compatibility. A tokenized tool schema is reusable as text tokens in arbitrary rendered positions, but its contextual KV cannot be transplanted to an unrelated prefix.

The host planner is requested to allow 56 decimal GB of archive and 8 decimal GB of pinned prefixes; it can reduce the actual allocation. Headroom starts at 1 GB, not an eager 64 GB allocation. This is separate from the disk budget. Default disk budget is 64 GiB: 63.5 GiB for managed native KV files, 0.5 GiB reserved for the token database and journal/overhead. The SQLite file is limited to 128 MiB, with a 96 MiB logical entry budget and LRU-style eviction. These are managed cache budgets, not a hard filesystem quota or a cap on unrelated logs and startup artifacts. Disk persistence reuses the native checksummed archive and restores through host RAM, not a zero-copy disk-to-GPU mechanism.

One TP engine supports many requesting clients, but DFlash2 remains single-slot. Separate native processes must not write the same archive; the existing exclusive lock prevents that. The token store handles multiple SQLite connections, not cross-process GPU state sharing.

## Enable only for validation

Build QEngine as usual from the feature branch, then in the supported Linux environment:

```bash
QE_DRAFTER=dflash2 QE_DF_CACHE=1 QE_DFLASH=/path/to/drafter QE_DEVICES=0,1 server/run.sh 8080 --model /path/to/target --disk-cache /path/to/cache --disk-cache-gb 64 --persist-idle 15
```

Replace paths with the local checkpoint and dedicated cache folder. Without --disk-cache, the cache root is ~/.cache/qengine/q35-dflash2-shared; use the same path and compatible build after restart. Prefer a local SSD and a filesystem supporting locking and atomic rename. Docker can set QE_DF_CACHE=1 and existing QE_EXTRA_ARGS; the existing named cache volume persists across container recreation. Inspect startup messages for actual budget, lock acquisition and native disk availability. Use --disk-eager for more frequent native persistence, with potential extra I/O; only successfully committed files survive a crash. Without QE_DF_CACHE=1 the previous fresh-prompt DFlash2 envelope remains in force. MTP and other model families are unchanged.

## Reusable toolsets (OpenAI-compatible chat endpoint)

Register once:

```bash
curl -s http://127.0.0.1:8080/v1/qengine/toolsets -H 'Content-Type: application/json' -d '{"tools":[{"type":"function","function":{"name":"read_file","description":"Read a project file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]}'
```

Use the returned toolset_id (qetool_ followed by a SHA-256 digest) instead of tools in later chat requests:

```json
{"model":"qengine","messages":[{"role":"user","content":"Read README.md"}],"qengine_toolset":"REPLACE_WITH_RETURNED_ID","temperature":0}
```

The server resolves the ID into ordinary tool definitions before normal rendering, validation and tool parsing. Clients may use OpenAI SDK extra_body={"qengine_toolset": toolset_id}. Sending both tools and a reference is rejected. Missing/evicted IDs return 400; re-register and retry. Registration alone does not prefill the model. Normal clients that continue sending tools also benefit from canonical rendering and segment/prefix reuse. No arbitrary token IDs or model states are accepted from clients. Only the OpenAI chat endpoint supports this extension.

GET /v1/qengine/cache reports token-index availability, native cache configuration request and index counters. A configured native cache does not prove a successful restore. Chat response usage.prompt_tokens_details.cached_tokens reports actual native prefix reuse; the index segment_tokens_loaded counter measures tokenization reuse separately. Inspect native logs for disk restoration and actual bytes. A short prompt or mismatched prefix may have zero KV hits even when tool IDs are cached.

## Persistent generated assistant tokens

The experimental cache now records completed assistant turns (including original reasoning, ordinary text and tool-call token IDs) in the existing SQLite token index. The exact generated IDs are saved with the actual assistant header and template turn terminator; they are not a fresh tokenization of the reply text. Successful SQLite commits survive restart. The same shared 96 MiB logical index budget and 128 MiB database cap apply; no additional disk allocation is requested.

Replay is automatic for a compatible text-only conversation that resends its complete history. The key includes the exact preceding token IDs, full rendered assistant text, and actual template control-token boundaries. If the client removes reasoning, edits whitespace, reorders tool arguments, changes the prompt prefix, or sends markers as literal text rather than protocol tokens, a mismatch falls back to ordinary tokenization. Identical text with different generated IDs for the same context is marked ambiguous until eviction. On a replay miss, ordinary tokenization of a complete assistant history segment can also be persisted under its separate text-only key; this can speed up repeated externally generated or edited history without mistaking it for sampled IDs. The cache never injects omitted reasoning or reconstructs missing conversation messages. The existing Anthropic ReasoningMemory for omitted thinking is still RAM-only. Images, cancelled requests, promoted tool calls with synthetic formatting, and untrimmed stops are excluded.

The generated replay RAM LRU is bounded by QE_GEN_TURNS_TOKENS (default 8 million IDs) and 8192 entries. GET /v1/qengine/cache distinguishes generated RAM hits, disk hits and loaded tokens, saved turns, conflicts, invalid records and write skips; successful disk counts are recorded only after contextual payload validation. These are token replay counts, not measured GPU KV reuse. Native KV cache restoration and output parity still require GPU validation. This does not add simultaneous DFlash2 generation or full draft-ring persistence.

## Global content-addressed registry

With QE_DF_CACHE=1 and the persistent token store available, register any UTF-8 text once: skills, agent instructions, AGENTS.md, source files, project documentation, system prompts, or tool results. The immutable qec_ ID is SHA-256 of the exact UTF-8 bytes. Identical bytes share one source entry even across different tokenizer namespaces using the same cache directory. Changing content (including whitespace and line endings) changes its ID. Old IDs still mean the old snapshots until eviction; a filename is never a mutable cache alias.

Register and check existence:

```bash
curl -s http://127.0.0.1:8080/v1/qengine/content -H 'Content-Type: application/json' -d '{"text":"Follow the project instructions."}'
curl -s http://127.0.0.1:8080/v1/qengine/content/RETURNED_ID
python tools/qengine_content.py --base-url http://127.0.0.1:8080 --block AGENTS.md
```

The standard-library client helper can register multiple files and print their IDs or ordered JSON reference blocks. It reads current file bytes on each invocation (preserving CRLF/BOM), computes the ID, probes metadata, and uploads the text only on a miss. It accepts QE_BASE_URL and optional QE_API_KEY for an authenticated reverse proxy. POST accepts text and optional expected_id; GET returns metadata, not the raw text. The server never opens client-specified paths or fetches URLs. If a file changes after registration, re-run the helper to get a new immutable snapshot.

Use the returned ID instead of repeatedly transmitting the same text:

```json
{"model":"qengine","messages":[{"role":"system","content":{"type":"qengine_content","id":"RETURNED_ID"}},{"role":"user","content":"Implement the next task."}]}
```

A reference can replace a whole message's content or be a part in a mixed content array (ordinary text and reference parts, in the exact client-selected order). It also works for OpenAI tool-message content and Anthropic system/messages/tool_result content, including /v1/messages/count_tokens. A reference cannot choose the role, execute a skill/tool, replace arbitrary tool argument fields or expand references contained in stored strings. No implicit whitespace is added; normal protocol-specific join/template behavior still applies. The existing OpenAI qengine_toolset extension can be used alongside content references.

References expand to ordinary text before request validation, chat rendering, marker protection and tokenization. Identical rendered segments can then hit the existing persistent token cache. A source-text reference alone does not make its tokens context-independent, eliminate template rendering, prewarm the model, or guarantee native KV hits. Normal inline clients continue to get existing segment caching without changing their request format; they do not automatically get registered content IDs. Client harness integration is needed to replace file/skill uploads with references.

All registered content shares the existing 96 MiB logical SQLite entry budget, 128 MiB database cap and 64 GiB managed disk allocation, alongside toolsets, generated turns and tokenized segments. Per-object maximum: 4 MiB UTF-8. Per request: up to 256 references and 16 MiB expanded reference bytes, counting repeated references too. Repeated references in a request share one lookup. The same global LRU-style eviction policy applies; an evicted or damaged ID returns qengine_content_missing, 404 on probe or 400 on chat. Re-register the original content and retry, never silently omit it. Oversize references return 413; disabled/unavailable registration returns 503. The current registry is text only, not binary/image or arbitrary remote file caching.

GET /v1/qengine/cache reports registry entry count and bytes, registration/deduplication, probes, reference expansions, unique loads and request-local memo hits. These counters measure content transfer/reuse, not native cached_tokens or GPU throughput. Content IDs are not authorization; use only within one trusted local server or an authenticated boundary. References can reveal stored content via inference, just as inline text can. No multi-tenant isolation is implemented.

## Cache-aware prompt construction (opt-in)

The Qwen4 experimental server now accepts a qengine_prompt object. Explicitly place common global instructions, project rules, and shared skills in shared, and agent-specific instructions in agent. Each list is ordered by the client and accepts inline strings or qengine_content reference objects. Blocks are joined by two newlines into one ordinary system message. Existing conversation messages remain in their exact order. Put changing task information, timestamps, file results, and turn-specific context in the normal messages (not in a changing shared prefix). Do not resend a second leading system/developer message or an Anthropic system field with the layout.

```json
{"model":"qengine","qengine_prompt":{"shared":[{"type":"qengine_content","id":"REPLACE_WITH_GLOBAL_RULES_ID"},{"type":"qengine_content","id":"REPLACE_WITH_SHARED_SKILL_ID"}],"agent":["Specialize in reviewing code."]},"messages":[{"role":"user","content":"Review the latest changes."}],"temperature":0}
```

Optional shared_tool_names explicitly partitions the supplied tools into common tools first, then agent-specific tools. It does not install, enable, remove, or fabricate any tool. Names must be unique and present in the request's available tools. The usual canonical sort is retained within both groups (with --sort-tools 0, the input order within each group is retained). With the field omitted, the whole toolset is treated as common. The OpenAI qengine_toolset reference is resolved before layout preparation. The actual model template still controls whether tools or instructions render first; shared tools cannot make a later system block reusable across a preceding changed tool schema.

Build a reusable layout from files (order is intentional, not alphabetically resorted):

```bash
python tools/qengine_prompt.py --shared AGENTS.md --shared skills/shared/SKILL.md --agent agents/reviewer.md --shared-tool read_file
```

The helper uses qengine_content.register_file, rehashes the current bytes, probes the registry, uploads missing content, and prints a JSON qengine_prompt field to merge into the request. The client still supplies its real tools and history. Existing immutable snapshots can be evicted; re-register on a missing reference. Both OpenAI chat and Anthropic messages/count_tokens support the structured layout; normal requests and other model modes are unchanged. Layout requests are rejected if the experimental persistent cache/planner is unavailable.

### Verified checkpoint placement

When the shared and private portions differ, the server renders and encodes a shared-only probe using the actual template, reasoning options, protected markers and shared tool definitions. Its leading system tokens are cached in a bounded in-process LRU (64 entries, at most 2 million uint32 IDs / approximately 8 MB, in addition to metadata). It computes the exact token longest common prefix against the full real prompt and uses that position as the native checkpoint hint only if at least 512 tokens match. A missing boundary, failed probe or shorter common prefix retains the ordinary first-user hint. The probe's tokens are never inserted into the request or submitted for inference. No arbitrary token slicing or template rewrite is required. Multimodal generation retains the ordinary hint; token-count requests assemble the same layout without the checkpoint probe.

The hint is advisory; it does not mean tokens have been cached, pinned, or restored. Native memory budgets, checkpoint selection, compatible build/model/steering, exact contextual prefix match and the DFlash2 2,048-token draft-window replay bound still apply. The source registry and persistent rendered-segment cache remain within their prior disk budget. GET /v1/qengine/cache reports prompt_layout counters (probe hits/misses, failures, adjusted hints, shared/system prefix token totals and RAM probe size). OpenAI prompt_tokens_details.qengine_layout includes system_prefix_tokens, shared_prefix_tokens, checkpoint_hint_tokens and status; cached_tokens remains the actual native reuse count. Changing early shared content, a preceding tool schema, tokenizer/template or reasoning options can still invalidate the native prefix. No automatic semantic reordering of existing history or automatic client profile migration is performed.

## KV prefix deduplication (experimental, native disk tier)

Enable on a rebuilt Flash/Qwen4 library using `FLASH_DISK_DEDUP=1` in addition to the persistent disk cache. For DFlash2:

```bash
FLASH_DISK_DEDUP=1 QE_DRAFTER=dflash2 QE_DF_CACHE=1 QE_DFLASH=/path/to/drafter QE_DEVICES=0,1 server/run.sh 8080 --model /path/to/target --disk-cache /path/to/cache --disk-cache-gb 64
```

The v3 `.qfk` manifest preserves v2 token IDs, fingerprint, steering key, per-rank segment/state positions, layout sizes and checksums, but contains no inline KV payload. Immutable `.qkb` objects in `kv/.qfk-blobs-v1` hold complete rank-local archive blobs. The native background writer identifies each object by the existing 64-bit KV checksum and byte length, then compares every byte before sharing an existing object. A collision or damaged object refuses the write. Each manifest maintains separate contextual metadata; storage sharing does not imply contextual model-state interchangeability. Newly captured pinned prefixes are attached to their own source conversation when no archive rows exist yet, preserving the same immutable segment shape for forks. Existing native prefix/steering/model checks and draft-window replay restriction remain unchanged.

The single writer reserves only missing objects plus the manifest. The LRU catalog counts unique file lengths, old v2 files and in-progress reservations under the existing disk budget. Shared objects stay alive until the last manifest and pending writer reference releases them; reader leases prevent eviction or replacement during an active restore. Earlier CAS snapshots are retained until catalog LRU eviction rather than being unlinked merely because a conversation advances. Objects are synced before manifest publication. Restart recovery rebuilds reference counts and removes abandoned partials/orphan objects. Missing or corrupt data is refused and the prompt prefills normally. Compatible v2 files remain readable and count in the budget; they are not rewritten automatically. Model/build/layout invalidation still applies.

Opt-in for a fresh directory. Once a dedup object directory exists the new binary continues using the CAS catalog, even if the flag is omitted. To revert use a fresh dedicated cache directory (stop the server first); do not downgrade an older binary into the same directory. Keep the cache private. Directory flock allows one native writer process. Use a local Linux filesystem with atomic rename, directory fsync and reliable locking. The 63.5 GiB native allocation remains inside the default 64 GiB managed disk limit; filesystem metadata/block rounding, unknown files and unrelated logs are not a filesystem quota.

`/api/stats` archive info includes `disk_dedup.managed_bytes`, `reserved_bytes`, `logical_bytes`, `unique_objects`, `manifests`, `saved_bytes` where the optional native ABI is present. In CAS mode `disk_bytes` reports committed managed file lengths across all fingerprints. Check logs for active mode. Deduplication is exact whole-blob equality, not arbitrary sub-blob or cross-segmentation deduplication; it does not reduce active VRAM usage or guarantee latency improvements. Hashing and byte comparison (which reads existing large objects from disk) run on the background writer.

CPU test (no CUDA required):

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -pthread -I src tests/kv_dedup_unit.cpp -o /tmp/kv_dedup_unit && /tmp/kv_dedup_unit
```

Before production, rebuild native library and compare v2/v3 cold/warm/restart restores on TP1 and TP2, exact greedy outputs, real common-prefix disk savings, cancellation/eviction, model/steering changes and full-disk behavior. Confirm unchanged behavior with dedup off. CUDA integration has not been validated on the workstation.

## Intelligent cache management (experimental)

Set `QE_SMART_CACHE=1` alongside the existing persistent-cache configuration. The Python token/content store uses it when active; the native policy requires the deduplicated disk CAS (`FLASH_DISK_DEDUP=1`, or an existing CAS directory). The default remains LRU. No DFlash2 draft-ring or generation changes are part of this milestone. The existing 64 GiB managed disk split and RAM/VRAM limits are unchanged.

**Persistent token index.** Retention considers successful reuse frequency, age, entry cost and type. Base weights are toolsets 6, registered text content 4, generated turns 2 and normal rendered segments 1. The frequency score (heat) is capped at 32 and halves each hour. Lower scores are evicted first, with deterministic LRU tie-breaking. Successful validated lookups and eligible RAM token hits feed a bounded 256-key batch; registration duplicates, metadata probes and synthetic prefix-layout probes do not inflate heat. Access metadata lives in a separate SQLite table, with deletion cleanup and the existing SQLite physical page cap. Batches flush on subsequent use after five seconds, at the bounded batch threshold, before writes, or during graceful shutdown. A crash can lose unflushed metadata but cannot corrupt committed content.

A speculative first-use rendered segment can be rejected instead of displacing more valuable entries; a bounded probation index retries admission as real RAM use accumulates (4, 8, 16, 32 hits, then rate-limited). This affects only optional disk tokenization entries, not the actual prompt. Explicit content/tool registration and generated-turn writes still use ranked eviction rather than the speculative admission ceiling. They can fail if capacity/I/O prevents a commit. Eviction and admission are transactional, and a rejected write leaves previously committed entries unchanged. No object is permanently pinned.

**Native KV disk store.** Smart CAS eviction ranks active-fingerprint compatibility, last use, decaying observed reuse, estimated reusable checkpoint length and marginal unique bytes actually freed. Incompatible build/model/layout fingerprints are reclaimed first under pressure; exact compatibility checks for restoring state remain unchanged. Shared objects do not count as reclaimable until the last reference goes away. The score is recomputed after each deletion. Active read leases and in-flight references override ranking. Restores and matching live/archive reuse linked to a saved manifest feed the retention signal; not every RAM-only or pinned-prefix hit has a disk-manifest association. Native hit frequency is run-local; recency persists through throttled manifest timestamps, and sharing is rebuilt on restart. Native admission still uses the existing unique-byte budget/no-room checks; it is not the Python speculative admission gate. Existing native RAM eviction and request scheduling rules are unchanged.

**Observability.** `GET /v1/qengine/cache` token_index includes policy, per-class entry/byte totals, evictions, evicted bytes, admission skips, promotions, pending heat and probation counts. `/api/stats` archives.disk_dedup.policy includes policy name, evictions, reclaimed bytes, admission refusals, reuse touches and hot manifests (decayed heat >=3). These are runtime counters, not measured inference speedups. Ranking is a heuristic, not a calibrated latency/cost model; adaptive tier selection is a separate future stage. The 96 MiB logical SQLite budget and 128 MiB physical database cap still apply, including the new metadata under the physical cap. The Python and native policies are separately bounded, not one dynamically reallocating pool.

CPU tests:

```bash
python -m unittest discover -s tests -p test_cache_policy.py -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -pthread -I src tests/kv_policy_unit.cpp -o /tmp/kv_policy_unit && /tmp/kv_policy_unit
```

Workstation gate: rebuild and run equivalent fixed-budget traces with smart on/off, across repeated tools/skills, mixed agents, one-off long documents, cold/warm/restart cache, old model files, and read/write pressure. Compare native actual cached tokens, time to first token, disk I/O, unique bytes, eviction/refusal rates, GPU output parity and CPU overhead. Do not infer a GPU speedup from synthetic CPU tests. Keep persistent DFlash2 state work deferred until the independent DFlash2 implementation is correct and validated.

## Automatic cache prewarming (experimental)

Set `QE_CACHE_PREWARM=1` with the existing persistent-cache configuration. It is separate from `QE_WARMUP` (CUDA graph warm-up), and never submits synthetic inference, manufactures KV states, or warms DFlash2 draft rings. On a new empty cache there is nothing to restore.

| Setting | Default | Scope |
| --- | --- | --- |
| `QE_CACHE_PREWARM` | 0 | Opt-in startup token + idle native KV prewarming |
| `QE_PREWARM_TOKEN_MIB` | 16 | Bounded in-process payload index, capped at 64 MiB |
| `QE_PREWARM_TOKEN_MS` | 250 | Soft startup time allowance, capped at 1000 ms |
| `QE_PREWARM_KV_MIB` | 2048 | Cumulative speculative native read allowance, capped at 8192 MiB and one eighth of the archive RAM budget |

Zero for either size disables that tier. Python prewarming runs before the server starts accepting requests: rank up to 2048 recent compatible token-index metadata rows with the existing retention heuristic (persisted heat if smart mode is on), and load at most 256 records within the configured byte limit. Raw content/toolsets are model-independent; tokenized segments and generated records must use the current namespace. Warm payloads are checked for integrity and normal lookup still performs content/token/context validation. Same-connection eviction, replacement and tombstones invalidate individual warmed records; SQLite data-version changes from another connection conservatively invalidate the warm index. No persistent usage heat is recorded by loading. Startup time is a soft inter-row limit, not an I/O timeout. The bounded payload index is additional CPU RAM, not extra disk storage; Python object overhead and existing RAM token caches are separate.

Native prewarming runs on idle scheduler ticks, after existing archive/persistence work, using the normal verified disk restore reader with optional non-evicting allocation. It considers recent compatible unsteered text-prefix archives with complete committed system/shared checkpoints (kinds 1/10), verifies KV row coverage, and skips a prefix already ready in memory. At most eight attempted loads, four completed loads, one in flight, and the cumulative byte allowance per process; no reread loop. Host pressure, busy slots, queued disk writes and insufficient free archive room prevent speculative allocation. Reads are cancellable between 8 MiB chunks; a valid real request signals cancellation and never waits for an unfinished speculative read. Already-completed reads can enter the normal host archive and are available to the normal exact prefix matcher. They have lowest recency until actual use, and a prewarm failure does not remove the file or change demand failure backoff. No speculative disk writes, GPU allocations or inference occur. Actual request restoration, compatibility checks and the DFlash2 2048-token replay bound are unchanged. OS I/O calls, hashing and allocation are not hard-realtime; cancellation does not promise zero resource contention.

`GET /v1/qengine/cache` -> token_index.prewarm reports loaded entries/bytes, warm payload lookups, invalidations and rejected records. `/api/stats` -> archives.prewarm reports native cumulative scheduled bytes, attempts, completed restores, loaded bytes, cancellations/failures, actual direct warmed-source reuse events and reused tokens. These counters distinguish startup warming from real usage; a warm lookup is not a measured GPU cache hit. Preserve the existing 64 GiB disk budget.

CPU tests:

```bash
python -m unittest discover -s tests -p test_cache_prewarm.py -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -pthread -I src tests/kv_prewarm_unit.cpp -o /tmp/kv_prewarm_unit && /tmp/kv_prewarm_unit
```

Workstation gate: seed the cache with real shared instructions/tools, persist and restart an unchanged build/model. Compare prewarm on/off with identical requests after idle startup and immediately during an in-flight warm read. Verify native cached token counts, cancellation, no pressure-induced speculative eviction, exact target output parity, real TTFT, disk I/O and RAM. Repeat with changed model/tokenizer/template, short prompts, steering and images. Native scheduler integration requires a CUDA build and has not been validated on GPU. Defer DFlash2 state persistence until the independent implementation is correct.

## Adaptive cache loading (experimental)

Enable `QE_ADAPTIVE_CACHE=1` on a rebuilt Qwen4 native library. The default is off. Scope is intentionally limited to single-slot TP with GPU-resident KV and a host archive; DFlash2 requires its existing experimental target-cache enablement. It applies only to unsteered text requests with no active, parked or prefilling sequence. Other models, multi-slot/pipeline serving, RAM-streamed KV, images, steering and parked-reply recovery keep the existing longest-prefix selection. No draft-state persistence or inference-kernel changes.

The engine observes successful real prefill work (elapsed time inside prefill calls, not queue or disk wait), complete RAM-to-device archive restores, and successful checksummed disk reads (including completed prewarming). Samples are engine-local, not persisted or assumed portable across model/hardware restarts. Rates are clipped to limit single-sample outliers and exponentially smoothed. Two usable samples per rate are required: until prefill and host-copy rates are ready, memory selection is unchanged; disk selection additionally needs disk-read samples. No synthetic inference is used to obtain timings. The existing longest-prefix policy provides initial real measurements.

Candidates must already pass existing contextual token, checkpoint, model/layout and steering checks. For memory, score fresh computation, live/device checkpoints, pinned prefixes and archived prefixes by discounted saved prefill time minus estimated copy overhead. A resident checkpoint needing an unmeasured archive sync is not a cost-ranked candidate; if it is the legacy winner, retain legacy selection. Full overlapping blob lengths conservatively estimate transfer cost; only complete copies train host bandwidth. For disk, evaluate up to four longest matching positions per compatible manifest, distinguish partial and whole archive reads, and charge the actual selected rank-local payload sizes plus host-copy estimates. Existing minimum additional checkpoint rows and native host budget remain gates. A disk read must beat the best estimated memory choice by a safety margin (at least 25 ms plus relative transfer uncertainty as implemented by the maximum of those thresholds). Host pressure skips optional disk consideration. A calibrated disk wait is limited to the smaller of the existing timeout and estimated incremental recomputation savings; an unfinished demand read may still finish asynchronously. These are estimates, not latency guarantees. Model math, actual restore verification, DFlash2's 2048-token tail replay bound, disk format and cache budgets are unchanged.

Metrics at `/api/stats` -> `archives.adaptive`: measured/smoothed prefill tokens/s, aggregate host-copy MiB/s and disk-read MiB/s, sample counts/calibration state, starts and memory-source changes, actual selected memory tier (fresh/live/device checkpoint/host), disk reads admitted, eligible disk candidates skipped, pressure bypasses, adaptive wait expirations and bootstrap starts. Disk restores enter host archive before use, so disk admission does not itself count as a successful cache hit; actual response `cached_tokens` remains authoritative. Counters are run-local, not a promise of savings.

CPU test:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -pthread -I src tests/kv_adaptive_unit.cpp -o /tmp/kv_adaptive_unit && /tmp/kv_adaptive_unit
```

Workstation gate: rebuild the native library; compare flag off/on on the same model, tokenizer, exact prompts, seed, context, TP settings, cache files and temperature. First establish deterministic target outputs; exercise live, RAM, disk and fresh cases, delayed SSD I/O, insufficient memory, prewarming and restart calibration. Capture estimated rates and actual TTFT, reused tokens and disk reads, p50/p95/p99 latency, and output parity. The one-rate-per-tier heuristic does not explicitly model all context-length/batch-size effects or GPU pool movement; tune only after real measurements. Keep off by default until verified. Persistent DFlash2 state work remains deferred.

## Validation gates

```bash
python -m unittest discover -s tests -p test_shared_token_cache.py -v
python -m unittest discover -s tests -p test_generated_turn_cache.py -v
python -m unittest discover -s tests -p test_content_cache.py -v
python -m unittest discover -s tests -p test_prompt_layout.py -v
python -m unittest discover -s tests -p test_cache_policy.py -v
python -m unittest discover -s tests -p test_q35_dflash_serving.py -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -I src tests/q35_dflash_window_unit.cpp -o /tmp/q35-window && /tmp/q35-window
```

On the dual RTX 3090 workstation, first verify deterministic cache-OFF behavior on the current DFlash2 base, then rebuild this branch. Compare cold/warm cache-ON vs cache-OFF greedy token sequences (first token and full continuation) with 3K, 8K, 32K and longer prompts, including multiple agents sharing a long system/tool prefix and differing user suffixes. Use a real model tokenizer and the same model, template, context, seed, temperature and runtime flags. Include tool calls and results, short prompts, divergence at early/late tokens, sequential cancellation, pressure/eviction, changed tool schema, changed build and changed model. Verify that all cached_tokens counts are <= prompt length minus 2048 (or zero for shorter prompts). Test real disk persistence after idle flush, graceful restart with unchanged model/build, and forced restart after a completed write. Verify a successful native disk restore in logs and a nonzero native reused prefix with RAM empty after restart; separately verify persistent toolset lookup and segment hits. Validate both TP1 and TP2, greedy and target-only fallback, and measure latency, RAM, disk writes and tokens/s. A token-index test alone cannot pass the native gate. Do not claim speed or correctness before these checks pass.

## Privacy and operation

Use a trusted local API bound to loopback or an authenticated network boundary. Toolset IDs are not authorization. Prompt token IDs can reconstruct private text; native cache files and tool definitions are sensitive too. The cache is shared across clients, not tenant-isolated. Do not put the directory in Git or public storage. Restrict directory permissions. Existing Qwen cache_prompt:false is not a privacy guarantee. Stop the server before deleting the dedicated cache root. No cache/model artifacts are committed here.
