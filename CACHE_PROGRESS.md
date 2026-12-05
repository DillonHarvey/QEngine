# Persistent shared cache — independent workstream

Base: d6c768bbfdfbac60468273592a6fbd8951c9ea67 (feature/qwen4-dflash2). Branch: feature/persistent-shared-cache. Leave the other workstream and its PROGRESS.md unchanged. Resume from this file plus git log. Never force-push or overwrite the DFlash2 branch.

## Completed implementation

- 3cc74f7: opt-in bounded target checkpoint restore, DFlash2 window replay, host and disk limits, serving selection and CPU boundary tests.
- a351aa2: persistent exact rendered token index, content-addressed toolset registration and request expansion, shared-prefix checkpoint.
- Follow-up: focused eviction, unambiguous stats, preserve ordinary prefix pin behavior, CPU regression tests and usage documentation.

## Verified in this environment

- Python unittest test_shared_token_cache.py: 6 passed, including restart, invalidation, corrupt record, bounded eviction, concurrent SQLite connections and toolset expansion. Tested exact module blob 70d25cba6187a8cd79a7da63e3e8e3cf8ea65bf3 and test blob 744215c31ec25bde2f6beb0b150f5cb80c36133f.
- g++ C++20 -O2 -Wall -Wextra -Werror -pedantic prompt-window test: 124 cases passed. Exact source blobs f8e0e286f6217866b0189e671633e5d2d6d0d299 and 7892033fdb4f32a454b43a0fb4560c07902f2262.
- No CUDA compiler or model checkpoint in this environment; no native CUDA compilation, end-to-end server execution or GPU parity claim. Existing serving-config tests added but not run here. The original DFlash2 base has ongoing target-prefill parity work.

## Resume / next gate

Read docs/qwen4-shared-cache.md. Review integration with latest DFlash2 base without overwriting it, rebuild, execute the CPU configuration suite and GPU validation gates. Record exact commands and results, including cached-token counts, actual disk file bytes, cold/warm/restart TTFT and parity, before enabling cache by default. In particular validate recurrent state after a checkpoint, checkpoint chunk-boundary math, fresh tail taps, DFlash2 target-only fallback, and disk restore after process restart. Do not merge until validation is complete. Full draft-window persistence and multiple concurrent DFlash slots are deliberately not implemented.

## Generated-turn persistence milestone

Implemented context-bound, control-marker-aware generated-turn storage and replay in the same bounded SQLite database, with a token/entry-bounded RAM LRU, disk conflict tombstones, and replay counters. Exact unchanged assistant history includes emitted reasoning and tool-call tokens; edited or omitted history falls back rather than being reconstructed. The generated replay path is enabled with the existing experimental QE_DF_CACHE=1. Legacy cache-off behavior is unchanged. No GPU or end-to-end HTTP result claimed. Run the new CPU suite and existing regressions, then validate actual Qwen4 tokenizer/template history with cold/warm/restarted native inference. See docs/qwen4-shared-cache.md.

Follow-up: cache normal tokenization of complete assistant segments in a separate text namespace on strict generated replay misses, reject invalid decoded payloads, distinguish validated disk hits from corrupt records, and add abrupt-process-exit, chained tool-call and shared-budget tests. CPU and hardware status are recorded below after actual validation.

### Generated-turn milestone: verified CPU results

- Commits: e413440 (context-bound generated replay), 54dadc6 (validation, ordinary assistant-history fallback cache and additional regression tests).
- Recreated the four exact committed Python files in the local CPU validation environment and confirmed their Git blob IDs against the branch: shared_token_cache.py a268f8e99f0152b9a0c0b45ccc34944d80690864; generated_turn_cache.py 8f3376f17d25407a0cd3ceff875de07208c30473; test_generated_turn_cache.py db2a67988373a0cb335c57536344607580088049; test_shared_token_cache.py 43fa78a5537de74ff9ef7faea044ef6800c94e0c.
- Ran `python -m unittest discover -s tests -p 'test_*cache.py' -v` in the isolated directory containing those four files: all 15 tests passed (9 generated-turn tests, 6 existing shared-cache regression tests; 0.782 seconds in the final run). Coverage includes exact token and reasoning replay, contextual and control-marker mismatch rejection, real subprocess abrupt exit after durable commit, multi-turn tool-call replay, shared storage budget and eviction, conflicting tokenizations, invalid/corrupt records and unavailable database fallback.
- Test fixtures use a synthetic tokenizer. The real Qwen4 tokenizer and application/HTTP integration were reviewed but were not executed here; the checkout and model are not available to this CPU runner. Next validation: on the workstation, exercise repeated text/tool/assistant turns with the actual tokenizer, compare exact prompt IDs and output parity against uncached serving, restart the engine and verify both generated_tokens_loaded and native prefix-reuse counters. Measure actual prefill and disk latency. Do not interpret the CPU test time as an inference benchmark.
- Known scope: exact unchanged rendered history is required for sampled-ID replay; no omitted reasoning is reconstructed. A completed assistant segment that misses generated replay can still use its independently cached ordinary tokenization. Anthropic omitted-thinking ReasoningMemory remains RAM-only; no autonomous full-conversation recovery endpoint, generated-response memoization, multimodal replay or persistent draft ring was added. Native KV persistence remains a separate validation gate. Existing cache-off mode is untouched.

## Global content-addressed registry milestone

Added immutable SHA-256 UTF-8 content IDs, shared SQLite storage/deduplication, request expansion for OpenAI chat and Anthropic messages/count_tokens, metadata probe and registration routes, counters, and a client-side file helper that hashes current bytes and uploads only on a miss. No new storage allocation, no native/GPU changes, no automatic scanning of client files or server-side path/URL reads. See docs/qwen4-shared-cache.md for usage and limits. Validation results and exact tested blob hashes will be recorded after the implementation commit is verified.

### Content registry: verified CPU results

- Implementation commit d00e5d7. Reconstructed the exact existing shared_token_cache.py locally and verified Git blob a268f8e99f0152b9a0c0b45ccc34944d80690864. Tested the new content_cache.py (ad12bbaa060abb2a32e5b53be66ea15605a0d80f), qengine_content.py (047d3e946862c19383da0fa8feaa0d143bdbeb95) and test_content_cache.py (2ab09cb92229b3e2cfdad66adac07850959bb12f); all four blob IDs match the committed files.
- Ran `python -m py_compile server/content_cache.py tools/qengine_content.py` successfully, then `python -m unittest discover -s tests -p 'test_content_cache.py' -v` in the isolated local directory containing those four exact files: 10/10 tests passed in 0.470 s. Local ASGI tests used FastAPI 0.128.2 and HTTPX 0.28.1. Coverage: duplicate registrations across connections/tokenizer namespaces; persistence on reopening the database; changed-file hashes (including same size/mtime); UTF-8/line-ending integrity; malformed and oversized inputs; corruption and repair; shared eviction budget; concurrent registration; OpenAI and Anthropic expansion; request-local deduplication; missing/disabled references; isolated registration/probe HTTP routes; client upload-on-miss logic.
- Reviewed the committed app.py wiring for registration/probe, OpenAI chat, Anthropic messages/count_tokens and cache statistics. The full QEngine application and native CUDA/model inference were not executed in this environment. The HTTP test uses an isolated ASGI app and resolver, not a running GPU server. Reopening SQLite was tested; this milestone does not independently simulate a server process crash. Existing prior milestone test results are historical, not rerun in this isolated test.
- Next validation: with the real tokenizer/template, compare inline and referenced prompts token-for-token for both protocols (including literal special markers, mixed content, tool results, and prior generated turns). Exercise the complete HTTP server, restart it with the same cache, verify content registry hits and native cached_tokens separately, and measure transfer size, tokenization time, and TTFT. Integrate the file helper/reference format into the user's client harness so it automatically registers changed skills/files and retries evicted IDs. No GPU prefill speedup is claimed. The next implementation stage is stable/cache-aware prompt construction.

## Cache-aware prompt construction milestone

Added opt-in qengine_prompt shared/agent instruction blocks and common-tool partitioning, unified content-reference resolution, exact rendered-token LCP checkpoint hints with bounded CPU probe reuse, layout counters and a file-based client builder. Preserved normal prompts and native cache code; moved im_end initialization before generated replay construction to fix a startup-order error found during integration. Tests and exact file verification will be recorded below. No native/GPU claim yet.
