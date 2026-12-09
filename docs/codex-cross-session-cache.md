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
python tests/test_codex_cross_session_http.py http://127.0.0.1:8080 qwen4-35b-a3b-qengine
```

The script sends short and long identical prompts, and a different task with the same long header, from independent session identities with no previous response ID. It verifies actual reported KV reuse in both streaming and non-streaming requests. To test persistence, run with `--phase warm`, gracefully restart the same build/model/cache directory, then run with `--phase restore`. This requires the real GPU server; CPU CI only verifies policy and routing, not CUDA execution.
