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
