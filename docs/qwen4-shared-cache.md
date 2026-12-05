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

## Validation gates

```bash
python -m unittest discover -s tests -p test_shared_token_cache.py -v
python -m unittest discover -s tests -p test_generated_turn_cache.py -v
python -m unittest discover -s tests -p test_q35_dflash_serving.py -v
g++ -std=c++20 -O2 -Wall -Wextra -Werror -pedantic -I src tests/q35_dflash_window_unit.cpp -o /tmp/q35-window && /tmp/q35-window
```

On the dual RTX 3090 workstation, first verify deterministic cache-OFF behavior on the current DFlash2 base, then rebuild this branch. Compare cold/warm cache-ON vs cache-OFF greedy token sequences (first token and full continuation) with 3K, 8K, 32K and longer prompts, including multiple agents sharing a long system/tool prefix and differing user suffixes. Use a real model tokenizer and the same model, template, context, seed, temperature and runtime flags. Include tool calls and results, short prompts, divergence at early/late tokens, sequential cancellation, pressure/eviction, changed tool schema, changed build and changed model. Verify that all cached_tokens counts are <= prompt length minus 2048 (or zero for shorter prompts). Test real disk persistence after idle flush, graceful restart with unchanged model/build, and forced restart after a completed write. Verify a successful native disk restore in logs and a nonzero native reused prefix with RAM empty after restart; separately verify persistent toolset lookup and segment hits. Validate both TP1 and TP2, greedy and target-only fallback, and measure latency, RAM, disk writes and tokens/s. A token-index test alone cannot pass the native gate. Do not claim speed or correctness before these checks pass.

## Privacy and operation

Use a trusted local API bound to loopback or an authenticated network boundary. Toolset IDs are not authorization. Prompt token IDs can reconstruct private text; native cache files and tool definitions are sensitive too. The cache is shared across clients, not tenant-isolated. Do not put the directory in Git or public storage. Restrict directory permissions. Existing Qwen cache_prompt:false is not a privacy guarantee. Stop the server before deleting the dedicated cache root. No cache/model artifacts are committed here.
