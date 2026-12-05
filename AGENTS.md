# Development instructions — Qwen4 DFlash2

Scope: feature/qwen4-dflash2 only. Keep main/upstream untouched and preserve the MIT licence and existing 27B/Flash-Next paths. The objective is correct single-stream Qwen4-35B-A3B DFlash2 inference on Ampere (dual RTX 3090), with MTP available unchanged.

Read PROGRESS.md before changing code. Inspect the actual branch HEAD and working tree. Work on one independently testable milestone at a time. Record exact commands, measured results, failed tests and unresolved questions in PROGRESS.md before ending a session; never mark an unrun test as passed. Commit reviewed changes without force-push. Do not publish weights or assume their redistribution licence.

Start with BF16 and reference parity. No automatic enablement of incomplete code, no model training, no lossy target-model changes. Keep CUDA graph, sampler, cache, rollback and TP rank agreement invariants. Benchmark accepted/committed tokens per second including draft and verify time, against the same checkpoint and prompt corpus with MTP. Hardware-specific optimisations follow correctness. On errors prefer a clearly reported safe fallback over a silent wrong result.

Development environment: Linux/CUDA 13.1, SM86; the user's Windows PowerShell clone may need to build inside Linux or a compatible container. Do not silently change the user's drivers, power or server settings. GPU validation requires access to the actual device.
