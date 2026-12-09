# QEngine 2.1.0 Codex integration — release gate

The draft integration PR #4 is deliberately not promoted until actual acceptance results are available. Do not squash the merge history.

## Hosted validation

Initial candidate 8c006ad: both CPU jobs, Ubuntu real-client interoperability, both tokenizer jobs, Windows CUDA compilation and both Docker image builds passed. Linux CUDA compilation passed; 20 of 21 registered CTests passed. The VMM executable could not start on the CPU-only runner because libcuda.so.1 was absent. The CUDA workflow now makes the toolkit stub available only to CTest when the real driver is missing, so the original test reports exit 77 (hardware unavailable), never a hardware pass. Run the original VMM test on a real Linux CUDA/VMM system without the stub.

Restricted Windows host execution failed before and after integration: exact 38,420-byte native patch delivery/replay, no invalid tool attempts, but the host returned WinError 5, could not see the workspace and failed patch/readback. The separate Windows full-access **scripted** fixture matches the user's ordinary configuration without changing production or weakening restricted checks. A pass is not proof that the restricted backend or live Qwen generation works.

The newer dashboard changes introduce CPU GPU-identity and telemetry tests. These now run in both CPU CI jobs; physical PCIe, board names and memory-temperature telemetry still need testing.

## Local acceptance (actual GPU)

Use a separate integration checkout and isolated cache paths; keep the original checkout, cache directories and current model checkpoints unchanged. Never use an auto-updating launcher that selects codex to test the candidate by mistake. Confirm the loaded DLL and diagnostics correspond to the candidate HEAD before testing. Use the same build settings, models, GPU power limits, context, RAM allocation and prompt workload for baseline and candidate.

1. Rebuild native engines from the candidate, use the existing startup procedure with the candidate checked out, and verify the actual drafter, grammar, device and context configuration. The native cache fingerprint changes after native source changes; old caches are not forcibly imported.
2. Run the bounded synthetic live regression with DFlash2 disabled and grammar off, then repeat with DFlash2 enabled, grammar off. Only proceed to larger concurrency after small runs pass. See [live regression](codex-live-regression.md) for flags and exact commands.
3. Run the scripted full-access native patch diagnostic and the live native generation probe as documented in [Code Mode acceptance](codex-code-mode-acceptance.md). Do not execute arbitrary model-generated code with full access; the scripted mode only executes deterministic fixture edits.
4. Run independent-session cache testing with the warm and restore phases and identical server/model/cache settings, gracefully restarting between phases. See [cross-session cache](codex-cross-session-cache.md).
5. Run the bounded real-client workload and restore probe; report failures and any numerical guard warnings. Exercise two, then four and eight concurrent agents if the smaller gates pass.
6. Compare identical baseline and candidate sustained and concurrency benchmarks, including TTFT, decode/prefill throughput, GPU and host memory and cache hits. See [performance](codex-performance.md). Record JSON reports with the actual build SHAs and settings.
7. Confirm real dashboard PCIe generation and width, GPU board identity and memory temperature against the available driver telemetry. Missing values must remain unknown, not guessed.

A hosted build, scripted acceptance or mocked telemetry pass must never be recorded as actual GPU acceptance. Preserve the draft PR until the required validation and restricted-host issue are resolved.
