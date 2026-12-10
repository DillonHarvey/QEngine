# Live incident 3d656fc: Windows recovery and release gates

Observed: a 12,428-input-token greeting generated 70,579 tokens before cancellation; a separate fresh 494-token prefill reported non-finite LM-head input on both RTX 3090 ranks. Prior archives were rejected, and the cancelled conversation was saved. The exact numerical cause has not been established. CPU protocol tests and CUDA compilation do not reproduce this hardware fault.

## Safe restart

Stop the old server gracefully and close old Codex sessions. Preserve old cache files; do not delete or import them. The normal Windows launcher updates the checkout and rebuilds the native engine. Rebuild the DLL, do not run new Python code against an old DLL and expect discard support. Start fresh sessions after the rebuild.

The patched default keeps native JS parsing, validation, compact Code Mode and the full context window. Experimental always-on grammar defaults off (QE_CODEX_TOOL_GRAMMAR=0). Constrained speculative steps use MTP by default even if DFlash2 is loaded. FLASH_DFLASH_CONSTRAINED=1 and FLASH_CON_BATCH_K0=1 opt into experimental paths only. Normal unconstrained DFlash2 remains available.

Default main response budgets: 32,768 output tokens, 1,024 for bare fresh greetings; explicit positive client max_output_tokens values override. The default Qwen4 reasoning caps are low 2,048, high/medium 8,192, xhigh 16,384, bare greeting 512, when no other budget applies. Main retries share the remaining output budget; separate optional reasoning summaries have their own 128/384-token cap. The bounded repetition detector is heuristic and may stop repetitive legitimate prose. Such stops are incomplete, not successful.

Cache archives use a conservative native compatibility fingerprint, not the Git revision alone. Legacy files are not imported automatically. Each new compatible cache namespace has its own disk budget; total disk usage may exceed the configured per-namespace capacity. First-run cold prefill is expected. Reuse across unchanged compatible builds must be measured after a graceful restart.

## Small live gate

From the repository root in a second terminal, after startup reports ready:

    python tests/custom/codex_live_regression.py --dflash off --grammar off --concurrency 2 --report regression-mtp.json

For the baseline, set FLASH_DFLASH=0 and QE_CODEX_TOOL_GRAMMAR=0 in the server's launch environment. Restart with FLASH_DFLASH=1 and repeat, using --dflash on and a new report. The script verifies actual loaded drafter and grammar diagnostics rather than trusting the intended configuration. If a launcher overrides variables, check effective settings before running. Repeat at concurrency 1, 4 and 8 after smaller gates pass. The script is synthetic, read-only and does not execute tool calls. Responses probes advertise a synthetic optional JavaScript host to exercise Code Mode; an unexpected call fails the gate. It tests bare xhigh greetings, exact unique text responses and varying prompt lengths. It does not establish complete tool compatibility or prove the original fault is resolved. A failed test exits nonzero; check console output for native numerical guards and failed/cancelled generation.

Only after the basic gates pass, use the full codex_live_acceptance.py workload with the real CLI and checkpoint tokenizer, including native calls, replay, subagents, cache reuse, and restore after restart. Test experimental grammar separately using QE_CODEX_TOOL_GRAMMAR=1; for the original combined experimental path also set FLASH_DFLASH_CONSTRAINED=1. Do not switch production defaults merely because compilation succeeds. If non-finite values persist, capture the failing cold prompt and isolate DFlash2, MTP, constrained generation, and concurrent prefill with the same checkpoint/build; report actual token counts, flags and first divergent logits or recurrent state. See codex-code-mode-acceptance.md for the full workload.

The current patch is a containment and recovery fix. Live GPU acceptance remains mandatory.
