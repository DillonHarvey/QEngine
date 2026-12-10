# Codex Code Mode implementation

Starting branch head was `8cfa757575e2bfc15e0539130675bd8ea0e0014e`. All 453 files matched the Git tree `07b0910790fc93c31a4498f2ad5ad96124eaa25d`. Protocol target is OpenAI Codex CLI 0.174.0, tag commit `2d42293d1d32079068f1e4ed8aa70fdbf146ec01`.

At the starting commit, the adapter preferred its model-only shell alias, validated generated names before normalization, and buffered short preambles during retries. The pinned client includes a shell example even in descriptions without an enabled shell declaration. That distinction determined how the new adapter gates compatibility translation and counts it separately.

## Recovery

Resume on the codex branch. Check the branch history and working tree before continuing. Keep the configured model, context size, client permissions, and cache directory when comparing warm requests. Measure identical cold/warm inputs separately from replay of a named response.

## Multi-agent scheduler — experimental policy and observability

Added bounded host-observed start/prefill/decode timing samples, engine-ready and
request yield-gap metrics, preserved completed-request timings, and an Activity
Scheduler card with the current policy, admission cap and measured call latencies.
The adaptive policy is opt-in with QE_SCHED_POLICY=adaptive; legacy is the
default and native fit/preemption/cut-in constraints remain authoritative.
It ranks using measured start-cost buckets and prefill row advances when
available, retains ageing and auxiliary ordering, limits admission after
observed native pauses and recovers capacity gradually. Automatic shared
TP prefill chunks and time split can adapt; explicitly set values, pass-bound
chunks, slice mode and the existing QA window are preserved. No second queue,
native cache modification, parent priority or protocol changes.

Bounded decaying service debt now applies to tracked conversations with
explicit client session identity; no guessed parent priority or cross-client
prefix-based identity. Native disk admission refusals and successful retry
waits are recorded as host observations; they are not SSD transfer times.
Automatic compute-bound chunk reductions have hysteresis. Mixed-context and
staggered-arrival benchmark flags, distinct context identities, required
scheduler-policy checks, and before/after worker observations were added.
Existing native cache and Codex lifecycle semantics remain unchanged.

Verification: eight standalone policy tests passed against exact committed
blobs b1d5814f and e694abae. All 101 dashboard smoke assertions passed using
the exact committed dashboard/test content at 5dc0ef5f. Added integration
admission and benchmark fixtures; full repository CPU/CI results, native
build and live dual-GPU measurements remain pending. Native per-tier restore
timing/bytes, physical PCIe scheduling, native restore deduplication and
cost-aware pause-victim changes remain unimplemented. Native source/header
edits were deferred to avoid invalidating the existing native cache identity.
See docs/multi-agent-scheduling.md for phase gates and rollback.

## Active-first hybrid KV and SSD cold storage

Hybrid Flash/Qwen4 serving now defaults to active-first allocation: bounded
admission-time reclaim of ready idle regions, periodic cold archiving independent
of expert-cache pressure, safe downward promotion of active regions into VRAM,
and temporary RAM relocation when an idle region blocks active VRAM and cannot
yet be archived. Successful asynchronous SSD commits release their matching
RAM conversation owners; queued, stale, failed or protected writes do not.
Restore grace prevents demotion while a queued request is acquiring its cache.
Idle scheduler snapshots now report reclaimed memory even without new requests.
Existing disk budgets, exact token matching, shared prefixes, active/parked
protection, and explicit persistence remain in force. See the cross-session
cache documentation for configuration and limitations.

Added CPU policy assertions and writer completion-signature regression to
the existing hybrid-kv and disk-kv cases. Verified the exact committed
kv_hybrid.h blob with a standalone C++20 compile: ten new policy assertions
and exhaustive small-domain promotion/demotion predicate checks passed.
Active promotion selects the greatest VRAM gain first; partial disk-restore
origin tracking is restricted to active-first mode. Full native build, disk
writer suite, and physical GPU/SSD soak measurements remain unverified.

## Per-request live KV placement

Requests & queue now shows green VRAM and orange RAM labels, both when occupied
rows straddle the tier boundary. Counts use the native slot offset and occupied
position from the same scheduler snapshot as request ownership, not total prompt
length, reserved space, or configured mode. Parked, paused, queued, ended and
unreported placements do not claim a live tier. The labels refresh with
telemetry and expose exact token counts on hover. Added CPU ownership and
dashboard regressions. Finished rows and Recently completed now freeze the last
observed placement rather than referencing a reused slot; a final scheduler
sample before release (or park) covers short requests between telemetry ticks.
Historical hover text distinguishes that snapshot from live occupancy.
Dashboard smoke: 83 assertions passed. Python fixture and live GPU/dashboard
verification remain pending.

## Task-aware adaptive reasoning guidance

Added 12 focused task profiles plus a stable next-action playbook for
adaptive Qwen Codex Responses. Clear latest-user intent selects a focused
render-only note after that user message; mixed tasks retain the playbook
and model-selected next-action guidance. Tool results cannot select a task.
The existing six effort profiles, native template default, adaptive budget
logic and tool/recovery controls are unchanged. Added bounded per-attempt
task_reasoning_profile diagnostics and independent QE_CODEX_TASK_PROFILES=0
rollback. Six standalone local CPU unit tests passed against the exact
new module and test blobs, including all 12 classifications, ambiguous
fallback, same-turn continuations and history isolation. The existing
Windows/Ubuntu CI suite now includes these tests, plus expanded HTTP retry,
WebSocket warmup and checkpoint template/tokenizer regression coverage.
Full CI and live inference remain unverified for this change.

## Adaptive behavioral reasoning profiles

Added distinct default-on none/low/medium/high/xhigh/max render-only guidance
to Qwen Codex Responses without restoring fixed thinking ceilings. The original
Codex effort is retained before native alias normalization; disabled thinking
selects none. The shared prompt and history remain unchanged; effort switches
invalidate the incompatible rendered suffix through the existing exact-prefix
checks. Catalog labels and documentation describe the actual behavior. Added
CPU regression cases for all profiles, aliases, off, rollback, retry and
warmup identity, plus pinned checkpoint template/tokenizer checks in the
existing CI suite. The independent QE_CODEX_EFFORT_PROFILES=0 switch enables
A/B comparison without changing adaptive budgets. See
[adaptive reasoning](docs/codex-adaptive-reasoning.md). CPU CI and live GPU
quality, throughput and prefix reuse measurements are separate verification
gates and remain to be measured for this change.

## Local SearXNG search

The standard Qwen profile now registers a local read-only MCP web-search tool at `http://127.0.0.1:8888`, with an operator-configurable loopback origin. Codex owns tool discovery, execution and permissions, and hosted Responses search remains disabled. The stdio adapter requests JSON, returns bounded ranked links and snippets, rejects redirects and invalid arguments, and reports service failures explicitly. Added offline HTTP/stdio/profile regression coverage and registered it in the custom runner and CPU workflow. Live SearXNG, installed Codex and Qwen inference have not been verified on the user's machine. See [profile instructions](docs/codex-profile.md#local-web-search-searxng).

## Delivered behavior

The Qwen4 checkpoint template receives Code Mode guidance in the declared execution tool description. The Qwen Responses path accepts the familiar function envelope and preserves raw freeform input. The request registry maps model aliases back to declared tools, namespaces and wire identities. The adapter validates the complete batch before exposing tool items. Invalid generation receives a bounded, request-local correction. A declared nested shell signature, valid arguments and an allowed destination are required for compatibility translation. Codex continues to run JavaScript, discover tools, schedule cells and agents, and enforce its own permissions.

Incremental declarations and partial tool results follow the owning conversation. Continuations and private compaction references are isolated across sessions and replicas. Writable streams receive a terminal event even when inference fails. The Qwen grammar masks tool boundaries and names while allowing ordinary text for optional calls. DFlash verification applies the mask to each accepted row. The Windows startup path refreshes the local catalog and named profile. The dashboard and `/v1/codex/diagnostics` expose transport, retry, wire size and KV accounting without recording private arguments.

[Protocol audit, compatibility matrix, test commands and limitations](docs/codex-code-mode-acceptance.md) · [Tool transport](docs/codex-tool-protocol.md) · [Model profile](docs/codex-profile.md)

## Model picker compatibility

The Codex catalog now exposes only the flexible loaded checkpoint in the model picker. Its existing fixed-effort aliases are marked `hide` (the upstream 0.174.0 protocol maps only `list` to `show_in_picker`), remain accepted by the API, and stay hidden when merging old and new replica catalogs. Profile refresh migrates old fixed selections to the main slug with the same reasoning effort. Regression coverage includes both Qwen families, all six alias migrations, profile idempotence, API routing and mixed-version replica visibility. The new regression cases require CI execution; the interactive Windows picker has not been tested in this environment.

## Verification and measurements

* [Windows and Ubuntu CPU and official Codex 0.174.0 interoperability](https://github.com/DillonHarvey/QEngine/actions/runs/48231231505) passed on both platforms. The client executed JavaScript in its own host, yielded and resumed a cell, replayed its result, and completed an app-server goal. Request captures agree on the declaration shapes, call identities and replay sequence. The controlled inference output makes this an interoperability measurement.
* [Windows and Ubuntu SM86 CUDA compilation](https://github.com/DillonHarvey/QEngine/actions/runs/48231231724) passed on both platforms. Both compiled the Qwen4 target translation units and ran the native constrained-step accounting unit. The local constrained-step check exercised 2,376 combinations at the context limit. GPU execution requires the actual runtime and weights.
* Local regression checks covered 192,334 parser fragment runs, 89 scheduler assertions and 48 Inkling context assertions. Twenty standalone C++ unit binaries passed, including persistent KV disk archival, hybrid KV planning, eager eviction, memory pressure, repeat prefixes and constrained steps. The generic tool parser, reasoning/tool order and CPU cache checks also passed. The Linux and Windows tokenizer regression jobs subsequently ran the previously skipped 27B/Flash-Next cases with published assets. All 198,141 parser chunkings and six ThinkControl replies passed. Both platforms passed the stock versus bundled Flash-Next template check, streamed Flash-Next tool parsing, structured-output grammar, UTF-8 and speculative mask checks. Linux also passed direct OpenAI and Anthropic tool choice through the compiled mock engine. Live model inference and CUDA slot checks still need their checkpoints and runtime. [Tokenizer and direct-tool regressions](https://github.com/DillonHarvey/QEngine/actions/runs/48232870810)
* On native Windows, MSVC passed prefix reuse, hybrid planning and disk archive round-trips, checksum and compatibility checks, cancellation, incremental writes and shared-block recovery against QEngine’s Windows compatibility layer. Linux also ran disk-full and file-size-limit fault injection. [MSVC job](https://github.com/DillonHarvey/QEngine/actions/runs/48233286627/job/148062146476)
* Local adapter, parser, registry, profile, diagnostics, replica, cache-routing and release-fixture tests ran 95 cases. The local tokenizer-dependent case skipped here and ran in both hosted CPU jobs with the pinned Qwen4 tokenizer. Python compilation, the dashboard JavaScript syntax check and `git diff --check` passed.
* In a deliberately mixed two-request CPU transport test, the adapter delivered one native JS call after one recovery, and one shell bridge. Counters recorded one unknown attempt, one retry, zero first-attempt native calls and zero stream failures. This fixture deliberately exercises each recovery counter.
* The supplied machine baseline was approximately 453,473 input tokens before compact Code Mode, then 12,334, of which an identical request reused 12,333 (99.992%). Those measurements predate this work. On a fresh, isolated, real 0.174.0 app-server request, the three top-level declarations occupied 17,790 UTF-8 JSON bytes on Windows and 17,628 on Ubuntu. Complete request bodies were 26,639 and 26,331 bytes. Raw HTTP size is distinct from rendered input tokens. The personal workspace, skills and live tool inventory were absent from the synthetic configuration.

### Qwen4 tokenizer comparison

Both operating systems used official Codex CLI 0.174.0, the Qwen4-35B-A3B tokenizer and the checkpoint's default chat template at revision `419177ea04cb65420652f61bbf7a37ae66b53a9b`. Each revision rendered the same requests through its own QEngine prompt path. The tokenizer SHA-256 was `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`.

| Controlled client input | Windows before | Windows after | Ubuntu before | Ubuntu after |
| --- | ---: | ---: | ---: | ---: |
| Initial request | 6,539 | 6,120 | 6,495 | 6,076 |
| Yielded-cell result | 6,645 | 6,226 | 6,601 | 6,182 |
| Resumed-cell result | 6,704 | 6,285 | 6,660 | 6,241 |

The initial request used 419 fewer tokens on both systems, a 6.41% reduction on Windows and 6.45% on Ubuntu. The entire preceding token sequence remained a matching prefix at both replay steps on each OS. The calculation measures prefix equality. A live KV read and a GPU timing measurement require the local server. Each OS also passed four scripted client scenarios. Each recorded six first-attempt native JavaScript calls, two ordinary waits and zero bridges, retries, invalid attempts, stream failures or disconnects. The fourth scenario exercised ranked discovery of a deferred MCP tool, read-only execution, child-thread isolation and return of the subagent’s result to its parent. [Official client interoperability run](https://github.com/DillonHarvey/QEngine/actions/runs/48232242106) · [Windows token counts](https://github.com/DillonHarvey/QEngine/actions/runs/48232120179/job/148058270610) · [Ubuntu job](https://github.com/DillonHarvey/QEngine/actions/runs/48232120179/job/148058270232)

## Windows restart and outstanding live checks

1. In the QEngine checkout on branch `codex`, run `git pull --ff-only origin codex`. Gracefully stop the existing QEngine server. For a source build with Visual Studio, Ninja and the configured CUDA toolkit, run the following in PowerShell from the checkout. `build` is the repository's engine output directory. If your launcher selects a different DLL directory, use its existing build output location.

   ```powershell
   pwsh packaging/windows/build_engines.ps1 -Cuda "$env:CUDA_PATH" -Out build -Archs 86
   python -m pip install jsonschema==4.26.0
   ```

2. Set `FLASH_DFLASH` and `QE_CODEX_TOOL_GRAMMAR` in the QEngine launcher environment as described in the [Windows acceptance matrix](docs/codex-code-mode-acceptance.md#windows-gpu-acceptance). Restart your existing dual-GPU launcher, preserving the model, one-million-token context, RAM/VRAM pool and disk-cache directory. Open a new `codex --profile qwen` session for interactive use. Use a quiet server for the automated measurements. Check the loaded drafter and grammar before each run.

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8080/v1/codex/diagnostics
   ```

3. For DFlash2 and grammar on, run the first command below after setting `$model` to the existing checkpoint directory. Gracefully stop and restart with identical settings. Run the second command before any other workload. Repeat the pair for `on/off`, `off/on` and `off/off` with separate report names.

   ```powershell
   $model = 'C:\Users\Dillon\Desktop\Qwen4\Models\Qwen4-35B-A3B-KF4-DenseINT8-QEngine'
   python tests/codex_live_acceptance.py --dflash on --grammar on --tokenizer "$model\tokenizer.json" --report acceptance-on-on.json --trials 3
   python tests/codex_live_acceptance.py --phase restore --dflash on --grammar on --tokenizer "$model\tokenizer.json" --report acceptance-on-on.json
   ```

The checkpoint, private client setup, dual RTX 3090s and existing persistent cache are unavailable to the implementation environment. First-attempt Qwen validity, client task completion, invalid calls, disconnections, prompt tokens under the original configuration, persistent cache hits after a real restart and GPU throughput remain unmeasured there. The four JSON reports record model generation, transport and client execution outcomes separately.

## Delivery index

### Modified and added files

| Directory | Files |
| --- | --- |
| .github/workflows | `codex-cpu.yml`, `codex-cuda-compile.yml`, `codex-tokenizer-regressions.yml` |
| Repository root | `AGENTS.md`, `CMakeLists.txt`, `PROGRESS.md`, `requirements-dev.txt`, `requirements.txt` |
| docs | `codex-code-mode-acceptance.md`, `codex-completion.md`, `codex-profile.md`, `codex-tool-protocol.md` |
| server | `app.py`, `codex_cache_identity.py`, `codex_code_mode.py`, `codex_completion.py`, `codex_diagnostics.py`, `codex_history.py`, `codex_profile.py`, `codex_responses.py`, `codex_tool_protocol.py`, `dashboard.html`, `engine.py`, `grammar.py`, `qe_capi.h`, `qwen_code_constraint.py`, `qwen_tool_envelope.py`, `replica.py`, `think_budget.py` |
| src/flash | `constrained_step.h`, `flash.cu`, `flash.h`, `flash_capi.cpp` |
| tests | `codex_acceptance_mcp.py`, `codex_cli_smoke.py`, `codex_live_acceptance.py`, `codex_live_goal.py`, `codex_nested_fixture.py`, `codex_prompt_tokens.py`, `constrained_step_unit.cpp`, `kv_disk_unit.cpp`, `test_codex_completion.py`, `test_codex_diagnostics.py`, `test_codex_models.py`, `test_codex_native_protocol.py`, `test_codex_release_fixture.py`, `test_codex_replica_protocol.py`, `test_codex_tool_protocol.py`, `test_inkling_ctx.py`, `test_json_utf8.py`, `test_parser_chunks.py`, `test_qwen_code_mode_native.py`, `test_sched.py` |
| tests/fixtures/codex | `real-cli-0.174.0.json` |

### Commits

The table lists the GitHub branch hashes in delivery order. The final report-only commit is available in the [history of this file](https://github.com/DillonHarvey/QEngine/commits/codex/PROGRESS.md). The [complete branch diff](https://github.com/DillonHarvey/QEngine/compare/8cfa757575e2bfc15e0539130675bd8ea0e0014e...codex) includes file-level changes.

| GitHub commit | Change |
| --- | --- |
| [`54dd9e75928bf3130157e8247e9c0dd18ef937a0`](https://github.com/DillonHarvey/QEngine/commit/54dd9e75928bf3130157e8247e9c0dd18ef937a0) | Record Code Mode protocol baseline and implementation handoff |
| [`fd6a93fd1471d34204776020efc64b55a05e0f45`](https://github.com/DillonHarvey/QEngine/commit/fd6a93fd1471d34204776020efc64b55a05e0f45) | Parse Qwen freeform calls losslessly and constrain native and speculative decoding |
| [`0d1487e544ea9edc8a9fea4ead6c1b30e0267df3`](https://github.com/DillonHarvey/QEngine/commit/0d1487e544ea9edc8a9fea4ead6c1b30e0267df3) | Validate native Codex tools against scoped declarations and strictly gate shell translation |
| [`014dbc32b82e577dfc7dd7c5df9ac020c5b4d225`](https://github.com/DillonHarvey/QEngine/commit/014dbc32b82e577dfc7dd7c5df9ac020c5b4d225) | Refresh the local Windows catalog without resetting valid Codex preferences |
| [`1710a0357fddea42c29b77510d2e2ea6e271bc3f`](https://github.com/DillonHarvey/QEngine/commit/1710a0357fddea42c29b77510d2e2ea6e271bc3f) | Route scoped Responses continuations and compaction across replicas and close torn SSE streams |
| [`d993ff54267cd1f6049e6e6e589947c049f85c3f`](https://github.com/DillonHarvey/QEngine/commit/d993ff54267cd1f6049e6e6e589947c049f85c3f) | Bound DFlash proposal depth at the context edge and compile SM86 paths in CI |
| [`473c38fd2426fbd987afef9943e2df437b4fe715`](https://github.com/DillonHarvey/QEngine/commit/473c38fd2426fbd987afef9943e2df437b4fe715) | Integrate Code Mode generation, stream recovery, cache compatibility and transport diagnostics |
| [`3be63f005bbcd233970fe934a68cf77ca7354acc`](https://github.com/DillonHarvey/QEngine/commit/3be63f005bbcd233970fe934a68cf77ca7354acc) | Expose aggregate Codex diagnostics and refresh the Windows replica profile |
| [`9ab2b42d3de87dad3de3197b748df99d4383b106`](https://github.com/DillonHarvey/QEngine/commit/9ab2b42d3de87dad3de3197b748df99d4383b106) | Exercise real Codex Code Mode hosts in CI and verify the live Windows workload |
| [`0589e5ae1e7a38825f741ad9fc76b75f27a933a6`](https://github.com/DillonHarvey/QEngine/commit/0589e5ae1e7a38825f741ad9fc76b75f27a933a6) | Document the pinned Codex compatibility matrix and Windows acceptance procedure |
| [`62b3e4387d7f5738853b1c0d756a5b6e24beaf14`](https://github.com/DillonHarvey/QEngine/commit/62b3e4387d7f5738853b1c0d756a5b6e24beaf14) | Isolate scoped compaction storage and correlate parallel result replay |
| [`a6abf789e3dc719fd4e00df4fbd96b4c6bc9b4e8`](https://github.com/DillonHarvey/QEngine/commit/a6abf789e3dc719fd4e00df4fbd96b4c6bc9b4e8) | Reject malformed and out-of-range native JSON arguments safely |
| [`5468eb19f152856e93fe82f233dd48e77b431e87`](https://github.com/DillonHarvey/QEngine/commit/5468eb19f152856e93fe82f233dd48e77b431e87) | Keep native cache defaults model-specific and run parser and scheduler regressions in CI |
| [`40914b04325cfd6a2942338678599217821962a0`](https://github.com/DillonHarvey/QEngine/commit/40914b04325cfd6a2942338678599217821962a0) | Replay verified Codex 0.174.0 fixtures and enforce observed workload outcomes |
| [`bb63eb3243c80a9bf977068661f055a1338be553`](https://github.com/DillonHarvey/QEngine/commit/bb63eb3243c80a9bf977068661f055a1338be553) | Report numeric transport limits without model argument contents |
| [`9d20b2364645273e71ef13ebc5964bc722c6daef`](https://github.com/DillonHarvey/QEngine/commit/9d20b2364645273e71ef13ebc5964bc722c6daef) | Render Code Mode guidance with checkpoint templates and measure pinned Qwen4 prompt tokens in CI |
| [`e9f7752eeaba1153b05e26f50f3b923a0c3b18f3`](https://github.com/DillonHarvey/QEngine/commit/e9f7752eeaba1153b05e26f50f3b923a0c3b18f3) | Verify ranked MCP discovery and actual isolated subagent execution with Codex |
| [`d7baa0e892c2b890543828a1cc0fde071f5e9e04`](https://github.com/DillonHarvey/QEngine/commit/d7baa0e892c2b890543828a1cc0fde071f5e9e04) | Render parallel result positions for checkpoint-owned Qwen templates |
| [`796c66c08ebbcfc72959d35bdde164112668482a`](https://github.com/DillonHarvey/QEngine/commit/796c66c08ebbcfc72959d35bdde164112668482a) | Verify captured Codex parent and child requests and incremental catalog equivalence |
| [`f54831b5f1ee14b0c4d7329b0d500e2c4ef4d144`](https://github.com/DillonHarvey/QEngine/commit/f54831b5f1ee14b0c4d7329b0d500e2c4ef4d144) | Measure rejected first attempts and require an untouched restart for cache acceptance |
| [`d7452afa245be16550fa9f2182f5b828d20b39e9`](https://github.com/DillonHarvey/QEngine/commit/d7452afa245be16550fa9f2182f5b828d20b39e9) | Run direct tool, native grammar and checkpoint template regressions with published tokenizer assets |
| [`7f0f4bfca3eef74a9064d6b1c476eaece32f44aa`](https://github.com/DillonHarvey/QEngine/commit/7f0f4bfca3eef74a9064d6b1c476eaece32f44aa) | Exercise native Windows prefix reuse, hybrid layout and disk archives through MSVC |
| [`2c946daf7c733da941e4c6cf8117eb8f8525f4c5`](https://github.com/DillonHarvey/QEngine/commit/2c946daf7c733da941e4c6cf8117eb8f8525f4c5) | Initialize the grammar regression through the normal scheduler job constructor |
| [`405ea67bad6d137ef9238471a5a437fe22d2b548`](https://github.com/DillonHarvey/QEngine/commit/405ea67bad6d137ef9238471a5a437fe22d2b548) | Resolve the forced Windows compatibility header on the MSVC include path |
| [`3f42c5d97db13bda24ce5e44d6d05c5c13068865`](https://github.com/DillonHarvey/QEngine/commit/3f42c5d97db13bda24ce5e44d6d05c5c13068865) | Keep the Windows POSIX rename macro outside the standard filesystem header |
| [`2831e3a6546dc194d3f1730c277468de6dc45a30`](https://github.com/DillonHarvey/QEngine/commit/2831e3a6546dc194d3f1730c277468de6dc45a30) | Measure advertised Code Mode independently of per-turn tool choice |

## Live incident 3d656fc — containment patch

70,579 generated tokens for a greeting, one cancelled stream, a separate cold prefill non-finite fault. Bound default output, Qwen thinking, and the total retry budget; detect repeated prose and reject incomplete calls. Experimental always-on Code Mode GPU grammar is opt-in; native freeform parsing, validation and client-owned execution stay enabled. This is containment, not proof of the CUDA root cause. Live RTX 3090 testing is required.

### Native containment and archive admission

Constrained steps default to MTP proposals, with DFlash2 still available for ordinary decoding. Experimental constrained DFlash and zero-draft constrained batching have explicit opt-ins. The verifier rejects non-finite or invalid acceptance before history publication; the optional discard API releases cancelled/incomplete branches without disk admission. Parked replies cannot be persisted as completed turns. Live numerical parity remains unverified.

### Native cache identity

Native archive compatibility is now keyed by source content and compiler/architecture configuration, plus existing model, layout and prompt signatures, not the repository commit. Incompatible generations live in separate fingerprinted subdirectories so the new cache cannot evict legacy archives. This deliberately does not import old unproven native states. The configured disk budget applies per compatibility namespace; retain or remove older directories only after review. Added a CPU CMake identity test.

### Live regression recovery gate

Added tests/codex_live_regression.py and docs/codex-live-regression.md. The synthetic gate checks bare xhigh greeting termination and distinct exact outputs under mixed-length concurrent requests; it verifies actual server flags and emits a content-free JSON report. Native numerical root cause remains open pending live GPU runs. Fixed two CI fixtures: provide realistic completion-token usage for the atomic retry test, and retry disposable-directory cleanup after real Codex app-server plugin subprocess shutdown. Codex loop-guard thinking must not expand the total client response budget. Record effective output limits and discard outcomes without prompt content.

## Native Codex WebSockets

Added a native single-server Responses WebSocket endpoint and default-on capability negotiation for the refreshed Qwen profile, connection-local continuation for store=false, bounded named lanes, protocol warmup, disconnect cleanup and transport diagnostics. HTTP/SSE remains supported, including independent replicas. The WebSocket path shares existing validation and inference scheduling. GPU prefill-only warmup, native slot pinning, summary scheduling and independent-replica WebSocket relay remain separate work. Added CPU and real Codex 0.174.0 smoke gates; no live GPU throughput claim until measured.

### WebSocket replicas and summary scheduling

Implemented native replica WebSocket relays, capability intersection, sticky socket ownership, in-flight load accounting, disconnect cleanup and replay errors. Automatic tool-turn summaries now take an immediate validated action-summary path; stored turns can receive bounded idle-time enrichment. Final and explicitly detailed summaries remain protocol-complete. Ephemeral turns are not retained for enrichment. Added CPU and real-socket tests; live GPU benchmarking remains required.

### Native warmup and short-lived idle slot retention

Added optional Flash/Qwen C API operations to prefill through the penultimate input row, preserve MTP KV and DFlash taps, run the normal prefill fault guard, and release without speculative initialisation or decode. Wired the operation through the ordinary scheduler and WebSocket warmup response, with honest native versus protocol-only counters. Added pressure-revocable 10-second idle leases with bounded capacity. Unsupported old libraries, mode-B pipeline and image prompts fall back to protocol-only warmup. No cache namespace or persisted schema is manually changed. Native SM86 compilation, real GPU parity, cache-reuse and timing validation remain outstanding until tested.

### WebSocket compatibility and live benchmark

Preserve legacy catalog shape when no replica advertises transport capabilities;
intersect optional flags during mixed-version deployment. Serialize concurrent
router sends, shield disconnect cleanup, disable proxy routing on local worker
sockets, and route stored summary retrieval to its owning replica. Real socket
regression uses an actual client/router/worker close handshake. Added the live
GPU warmup, replay parity and latency acceptance script. The earlier catalog
shape and TestClient cancellation regressions were identified from CI; the
corrected branch requires a fresh CI run and actual GPU acceptance.

### Sustained Codex performance — CPU hot path

Added a bounded connection-local rendered-prefix memo after authoritative template rendering. It validates exact text, atomic boundary, tokenizer/marker identity and segment-cache epoch before copying token IDs; changes or eviction use normal encoding. Marker protection now memoizes exact long strings. Native WebSocket requests use the already decoded frame directly instead of re-serializing it; ephemeral history accounting avoids encoding accumulated transcripts on every tool turn. Diagnostics measure CPU prompt construction/encoding, prefix-token reuse, segment sources, request preparation and history saves separately from actual GPU KV hits. Added CPU regression coverage. The supplied 4K, 32K and 128K live results passed 13/13 warmups (one remaining input row, matching greedy replay, 39 retention grants); these precede this change and do not establish a CPU optimization speedup.

### Summary scheduling and engine telemetry

Stored background enrichment waits for a quiet foreground interval and is cancelled when a new Responses request arrives. Automatic ephemeral tool turns keep the immediate validated action summary. Added independent timings and token counters for model-generated summaries and blocking summaries. Numeric-only /v1/codex/performance reports per-worker scheduler, KV, eviction and GPU counters; the router gathers ready worker snapshots. No model/slot policy is changed by sampling telemetry.

### Real-inference workload and concurrency benchmark

Added tests/codex_benchmark_workload.py and docs/codex-performance.md. Default suite runs 50 consecutive fixture calls per transport plus the 1/4/8/16-agent matrix. Uses persistent HTTP full replay, WebSocket full replay and WebSocket delta, validates exact step/receipt and call IDs, retains no real command execution, and reports warm continuation latency separately from initial priming. Reports include physical and logical token accounting, latency percentiles, wire bytes, summary costs, sampled peaks and native cache eviction deltas. CPU regression exercises the client over real network sockets with scripted inference. The live model workload, heavy-load eviction and actual CLI agent throughput still need measurement on the user's server.

### Real Codex sustained workload

Added a separate real-CLI benchmark with one isolated profile and private MCP challenge per agent. Each challenge step verifies the preceding receipt, and the disposable Codex rollout verifies distinct replay identities for every accepted result. This complements the deterministic direct Responses workload; it measures native host and client execution and is explicitly not a parent/child subagent benchmark. Added pinned CLI interoperability coverage on both OSs; full 50-step live-model and concurrent hardware runs are outstanding.

## Rejected Codex replies: input-only KV retention

The uploaded 9 December live diagnostic showed 29 input tokens, a 16-token
length-limited reply, then zero reuse on an exact independent session. The
old discard path forgot the entire native conversation. Implemented separate
optional Flash C API operations for preserving the original committed input
on rejection and parked cancellation. The hard fault path is unchanged; the
input archive is bounded by actual processed rows, a committed recurrent
checkpoint and actual host KV coverage. Qwen4 short prompt disk eligibility
defaults to one token (override remains available). Added a seven-case native
CPU policy unit to both OS CI paths and explicit length-exhaustion live and
restart checks. Isolated local C++ policy run: 7/7 cases passed. [Windows/Ubuntu CPU CI](https://github.com/DillonHarvey/QEngine/actions/runs/48271491577) and [tokenizer/direct-tool CI](https://github.com/DillonHarvey/QEngine/actions/runs/48271492604) passed for implementation commit `8dc7019`. [SM86 CUDA compile CI](https://github.com/DillonHarvey/QEngine/actions/runs/48271491906) was still in progress at this verification. Native DLL rebuild and real GPU validation remain outstanding; no live hardware pass is claimed.


## Phase 1 — Responses API lifecycle hardening (9 December 2026)

Baseline `707b1d9`: CPU/interoperability workflow [48274917574](https://github.com/DillonHarvey/QEngine/actions/runs/48274917574) and tokenizer/direct-tool workflow [48274917851](https://github.com/DillonHarvey/QEngine/actions/runs/48274917851) both succeeded. Audited against the pinned Codex 0.174.0 protocol. Added backend choice/usage validation, stream finish/terminal validation, incomplete-item closure on failure, and safer pending-call correlation and client-reported status/exit-code rendering. Added CPU regression cases; new commit CI pending. Resume by checking these jobs and then running live CLI acceptance. Outstanding: explicit phase-aware generation of partial answers, further host cancellation and multi-agent wait testing, and task-level completion (not equivalent to a protocol-completed response). No native engine, reasoning-budget, cache or permission changes in this increment.


### Phase 1 continuation: phases, replay identity and disconnects

`4ee601d` passed [CPU/interoperability CI](https://github.com/DillonHarvey/QEngine/actions/runs/48282439328) and [tokenizer/direct-tool CI](https://github.com/DillonHarvey/QEngine/actions/runs/48282439364). Next increment validates and retains optional explicit backend message phases, retries nonterminal-only generations before visible output, guards the exact recurring legacy narration in a tool continuation, preserves nonfinal tool status in replay fingerprints, normalizes terminal usage, aligns HTTP/WS missing-response recovery and shields WebSocket cancellation cleanup. Added CPU lifecycle/replay/disconnect regressions and extended ordinary real Codex 0.174.0 smoke fixtures to include commentary and partial answer around the existing yield/wait flow. New commit CI pending. The native Qwen checkpoint still supplies legacy unphased text and calls; no model-specific phase marker format or semantic task-completion guarantee is claimed. Live Windows GPU regression and real workload measurements remain outstanding. Continue from the current branch head and inspect CI before further changes.


### Phase 1: replica failure boundaries and compaction

`f0e63c3` passed all four CPU/interoperability jobs (Windows/Ubuntu) in [48288776966](https://github.com/DillonHarvey/QEngine/actions/runs/48288776966) and [tokenizer/direct-tool CI](https://github.com/DillonHarvey/QEngine/actions/runs/48288776969). Added bounded progress-prefix scanning, validated compaction failures and usage, stable replica missing-response error codes, and preservation of delivered text/completed items when an HTTP replica stream tears. Added CPU regressions for incomplete compaction and partial relay failure. New commit verification pending; continue from branch head. Live Qwen GPU generation and actual task-completion benchmarks are still outstanding. No launcher or native engine changes.

## P0 — Codex subagent budget reliability

Added bounded per-request/per-attempt budget observations, hashed client worker correlation, default-on budget log lines, native context-aware output limits, measured thinking-budget sharing across internal retries, and distinct handling of native context versus guard stops. Model catalog and AGENTS.md now specify incremental validated worker writes and Codex-owned resumption. See docs/codex-budget-reliability.md for the live acceptance gate. Historical failed worker limits require original traces; Initial commit 042334f2 passed the Linux CPU regression and both Windows/Linux real Codex 0.174.0 interoperability jobs; Windows Python completion and diagnostics gates passed. Follow-up adds sampled live capacity and keeps detailed ledgers off routine dashboard polling; its CI and concurrent live GPU/Codex acceptance must be verified separately.


### Phase 1 implementation closeout

`ae926de` passed [CPU/interoperability CI](https://github.com/DillonHarvey/QEngine/actions/runs/48289569338) and [tokenizer/direct-tool CI](https://github.com/DillonHarvey/QEngine/actions/runs/48289569377). Preserved the concurrent worker-budget and capacity-observability changes. `98c2df5` validates malformed call envelopes and request options, checks conflicting tool identities, and preserves media/status on historical results. This closeout adds the disposable file-edit acceptance gate with actual CLI execution and independent byte verification. CI includes scripted nonterminal-only generation recovery on HTTP and WebSocket. Live mode exercises the loaded checkpoint separately. Phase 1 implementation covers the supported protocol surface; final CI and local hardware acceptance must be recorded separately. No changes here to native engine, cache, reasoning ceilings, launcher or user permissions. Continue from branch head with Phase 2 after the final CI gate; see `docs/codex-completion.md` for the live test command.


## P0 — lossless native file-edit routing

The raw Begin Patch/End Patch input form is available only when the current Codex Code Mode declaration advertises the native freeform apply_patch signature. It is serialized as a JSON string literal in a deterministic native host call; QEngine never executes it or invokes a shell. Direct apply_patch and ordinary JavaScript remain unchanged. Separate native_patch_calls and first_attempt_patch_calls counters distinguish this route from generated JavaScript and shell bridges. Lone Unicode surrogates and incomplete patches fail before dispatch. CPU and real-client verification are pending; real checkpoint first-attempt success and Windows file-byte behavior remain separate acceptance gates.

## Metrics dashboard redesign (2026-12-09)

Replaced the single scrolling dashboard with six responsive views (Overview, Activity, Memory, Hardware, Statistics and Codex), retaining the existing SSE and reset endpoints and metric meanings. The self-contained dashboard uses persisted theme and view preferences, bounded request/GPU pages, search and state filtering, selectable chart windows and series, sparse-history gaps, status freshness, reduced-motion support, keyboard navigation and incremental visible-view rendering. No GPU or server-side dependency changes are required.

Verification: compiled the embedded JavaScript and ran 63 assertions from `tests/test_dashboard.js` against a synthetic DOM/canvas and telemetry fixtures, including missing data, escaping, live prefill, inactive-view rendering, pagination, cache tiers, GPU disappearance, Codex counters, stream staleness and confirmed reset handling. Run `node tests/test_dashboard.js` to repeat. A real-browser visual/accessibility/performance check and a live GPU telemetry session are still outstanding; no FPS or live inference claims are made.


P0 follow-up: extended the disposable real Codex acceptance runner with a native-only patch stress scenario, exact client replay checking and independent filesystem readback on HTTP and WebSocket. CI now includes the scripted Windows and Ubuntu case. Live mode uses the smaller payload and tests actual Qwen generation. Verification remains pending; inspect the new CPU/interoperability jobs and run the documented local command before claiming first-attempt reliability.


P0 verification: `be640dd` passed the Ubuntu and Windows CPU regression jobs and tokenizer/direct-tool workflow 48295151004. Ubuntu real-client workflow 48295151001 job 148272482722 passed both HTTP and WS native patch cases: 38,420 exact file bytes each, exact client replay, one first-attempt native patch each, zero legacy bridges, invalid calls, retries, or stream failures. The baseline `2d895e8` Windows interoperability job 148263628468 and `f3fc2f8` job 148269797984 both failed the older shell-based Phase 1 fixture with no successful shell command; that is not a native patch failure. The next acceptance revision explicitly selects the unelevated Windows sandbox in its disposable profile, makes the native patch CI step independent, and returns a clear host failure rather than causing repeated simulated model stream errors when the readback receipt is absent. Windows native-client and live checkpoint acceptance remain to be verified; installed user profile permissions are unchanged.

## Codex profile schema migration

The pinned upstream Codex 0.174.0 configuration schema omits `model_supports_reasoning_summaries` but retains `model_reasoning_summary` and `suppress_unstable_features_warning`. Profile refresh now removes the obsolete override after legacy migration, retains the catalog capability and explicit summary preferences, and uses the existing backup/atomic-write path. Code Mode and the global warning preference remain unchanged. Added named and legacy profile regression cases covering both stale boolean values, summary modes, user concurrency, unrelated config, backup creation and idempotence. Full CPU CI and local Windows CLI startup verification remain outstanding.


## P0 live failure follow-up (reported trial 1)

Live Windows xhigh HTTP case: 276 payload bytes, 29 requests, 25 accepted JS calls, zero native patches, one invalid attempt/retry, 151,149 generated tokens, 12 WebSocket requests, timeout, 620.266 seconds wall. Report proves no raw patch delivery, not the content of the model's JS calls or which requests advertised native patch. Added a dedicated model-visible apply_patch alias, gated on the canonical nested host signature, translated back to the existing exec wire item before validation/dispatch. Ordinary JS and direct declarations retain their original identities; forced named choices do not gain alternatives. Added availability/alias request counters and changed scripted real-client coverage to select the explicit alias. CI and live verification pending. Do not rerun the full six-case matrix until a short single case passes.


Live P0 harness hardening: explicit availability diagnostics preflight; fail-fast on the first failed live case; 12-request and 16,384 completed-generation-token sampled limits for live native patch; abort on unexpected WebSocket traffic during HTTP, invalid tool attempt, response failure or server restart; bounded subprocess-tree kill using regular files rather than inherited pipes, with partial JSONL events retained in memory for sanitized counts. Unit coverage added for stop classification and timeout. These are acceptance-only limits and do not modify user profiles or production reasoning budgets. The original 620-second timeout and mixed global counters do not prove a specific process leak or transport configuration bug. New CI and live hardware verification remain pending.

## P1 — Adaptive reasoning allocation

Default-on Qwen next-action guidance for eight ranges; conservative first-attempt native thresholds for standalone listing, known-file reading and process checks. Selected ceilings and output limits remain, with measured unused allowance available for eligible validation retries. Stable render-only policy, bounded diagnostics, opt-out QE_CODEX_ADAPTIVE_REASONING=0 and Windows/Ubuntu CPU regression tests. See docs/codex-adaptive-reasoning.md. Live GPU reasoning savings, quality and post-upgrade cache measurements are not yet verified.


Verification of e5822f5: tokenizer/direct-tool workflow 48299369554 and Ubuntu real-client job 148287244750 passed. Windows job 148287244674 delivered the exact native alias patch over HTTP and WS, with one first-attempt native patch each and zero invalid calls or retries, but failed exact file verification and the readback receipt; the legacy shell case also failed. This is a host execution/file verification failure, not demonstrated transport corruption. Exact root cause (sandbox, environment, line endings or another host issue) is not yet known. Added per-file state and allowlisted result keyword observations to the synthetic transcript report to distinguish those causes without retaining raw host results. 7a41906 also addresses the diagnostic mock failures seen on e5822f5; its CI is pending. Keep all Windows and live verification gates open.

## P1 follow-up — Adaptive-only reasoning

Default Qwen Codex adaptive mode no longer imposes 4K/8K/16K/32K/64K effort ceilings or launcher/server thinking budget maps. All non-off wire efforts use the same native template default and adaptive next-action guidance. Fast-path thresholds remain temporary; validated retries share remaining total output capacity without reintroducing a fixed thinking budget. None/off, explicitly supplied client reasoning caps, total output/context capacity, answer-tail and loop protections remain. Max retains 256K total output; other presets retain 128K. Legacy caps are available only on explicit adaptive opt-out. Updated diagnostics/catalog/docs and added CPU coverage including a scripted 80K reasoning retry. Live correctness/performance, especially reasoning beyond the old ceilings, remain unverified.


P0 Windows user report: scripted HTTP produced three completed adapter responses but p0-host.json had cases=[] and error=PermissionError. Windows CI job 148289874013 independently reported exact replay, unchanged target, missing payload and execution-error host signals. Added case-preserving OSError handling, stage/errno/winerror, permission-aware file states, server-side synthetic replay evidence, and explicit scripted-only --host-details / --keep-fixture. The disposable test can select a supported Windows sandbox backend without changing user config. Upstream Codex 0.174.0 filesystem tests explicitly recognize unsupported restricted-token hosts; exact user error remains unknown until host results are inspected. No production permission changes. CI and local retest pending.


P0 follow-up: 2660d39 passed both platform CPU jobs and Ubuntu interoperability; Windows job 148298210787 still failed the host gate and recorded cleanup sharing violations (winerror 32). User's retained local fixture gave a complete report: exact 38,420-byte replay, zero invalid calls, one first-attempt native patch; host failed to write absolute target and shell relative readback raised FileNotFoundError, target unchanged, payload missing. Root cause remains unproven. Acceptance now explicitly binds the same new workspace with --cd and --add-dir, passes declared shell workdir, and records a read-only relative/absolute visibility preflight before the native patch. Added optional --fixture-parent and an independent non-temp Windows CI case, without weakening sandbox settings or modifying production files/permissions. New CI and real Windows gate pending.


## P1 — Intelligent error recovery

Added request-local classification and actionable recovery guidance for matched Codex client outcomes. Uses the pinned CLI 0.174.0 Code Mode status header and unified-exec response formats; preserves raw results, permissions, current catalog, standard incomplete responses and existing bounded validation retries. Enabled by default (QE_CODEX_ERROR_RECOVERY=0 disables outcome guidance). Added CPU classification and streaming/nonstreaming integration fixtures to the Windows/Linux workflow. **Verification gate:** fixtures authored; hosted CI and real Windows/Qwen4/DFlash2 behavioral measurements pending. No live speedup or pass claimed.


P0: user's third non-temp scripted restricted report shows WinError 5 during absolute-path stat, mismatched cwd, missing relative target, exact patch transport and no file changes. User explicitly clarified ordinary Codex uses Code Mode Only with full access and no sandbox. Previous acceptance used workspace-write plus unelevated, a different configuration. Added opt-in scripted-native-only --full-access to request the official CLI mode and omit Windows backend overrides. Default restricted tests, CI permissions and production settings unchanged. No live inference is allowed in full-access diagnostic mode. Full-access host acceptance and exact restricted-mode cause remain unverified.

## P1 — intelligent repetition detection

Implemented bounded task-local evidence comparison for commands, unchanged reads, tests, failed edits and agents, completed-plan investigation, commentary and replayed reasoning. Polls and transient failures are exempt; possible mutations and changed evidence invalidate stale observations. Guidance is render-only, enabled by default, and exposes aggregate diagnostics. Existing native generation safety guards and independent error recovery remain intact. See [policy, controls and limitations](docs/codex-repetition.md). Added CPU regression coverage and a Windows/Ubuntu CI entry; CI and live model results have not yet been verified by this implementation.


## P0 verified Windows full-access host milestone

User-provided f585104 scripted HTTP report passed native Windows Codex 0.174.0, Code Mode Only, danger-full-access, no Windows sandbox override. Elapsed 1.46 s; 38,420 exact payload bytes; all three files exact; all four workspace preflight checks true; one first-attempt native patch, two successful read-only shell calls, four requests, zero invalid attempts, retries, bridges or stream errors. This verifies the ordinary host permission configuration with scripted inference, not live Qwen generation, and does not resolve the restricted-token backend. Added a generation-only probe with simplified synthetic host catalog, auto tool choice, one live Responses request, 4096 output token cap and no execution. Canonical patch comparison deliberately excludes equivalent contextual hunks. Start simple then stress; CI and GPU probe pending. No production permissions changed.

P1 verification: [implementation commit 92a167be](https://github.com/DillonHarvey/QEngine/commit/92a167be68a00653df01872d932346c4fe54cda4) passed the complete CPU test jobs on Ubuntu and Windows, including repetition, completion, guard and recovery regressions, and official client interoperability on Ubuntu ([CI run 48305297773](https://github.com/DillonHarvey/QEngine/actions/runs/48305297773)). The separate Windows host-edit acceptance failed even though the native patch wire payload and replay were exact: preflight could not access the fixture (WinError 5), patch write failed, and readback could not find the file. This is not a P1 test failure. The follow-up normalizes the blank separator observed in those real Code Mode envelopes, preserves accurate legacy match counts and backoff at the rolling-window limit, adds repeated file-write failure evidence and tests the actual shape. Follow-up CI and live Qwen4 benefit are pending.


## QEngine 2.1.0 upstream integration — audit checkpoint

- Upstream main: 7793da12c335501fa09e994e13cc9b9363d68810 (2.1.0); previous Codex: e316851cb56afe8409841b1045d8c7e8b2e4084d; merge base: fb7e324f81cf05516e7ebcd82aced3af8eb2c94b.
- Upstream-only commits: f76c5e58af3b342e3470117337f0f24fd994301d (2.1.0), 7793da12c335501fa09e994e13cc9b9363d68810 (tool argument coercion and turn-key ordering). Codex-only commits: 149. Full recursive Git trees: 51 upstream-changed paths, 117 custom-changed paths, 12 shared changed paths, no identical shared changes. No tree truncation.
- Backup: backup/codex-before-upstream-2.1.0-e316851; integration: integration/codex-upstream-2.1.0-e316851. Both created and verified at the previous Codex head; main and codex remain untouched.
- Baseline: Codex head CPU test jobs Ubuntu and Windows and Ubuntu interoperability passed; restricted Windows interoperability failed (host edits, workflow 48305909547); tokenizer/direct-tool workflow 48305909523 passed. Upstream docker-release workflow 48299893382 passed. Existing PROGRESS.md live GPU/Windows gates remain open. No new performance measurements or local compilation; current container cannot resolve github.com and has no nvcc.
- Three-way line audit: CMake test registry, server/app.py turn key, server/engine.py pool telemetry conflict; native source overlap requires semantic review of lazy slots, hybrid RAM/VRAM and retained-idle leases. Preserve exact Codex replay and namespace isolation; do not weaken existing tests. Remaining: resolve overlaps, preserve slot metrics, add tests, construct genuine two-parent merge, run CI and hardware verification before merging to codex. Do not merge an unverified candidate.


## 2026-12-10 — Upstream 2.1.0 integration candidate (validation gate OPEN)

- Original codex: e316851cb56afe8409841b1045d8c7e8b2e4084d; upstream main: 7793da12c335501fa09e994e13cc9b9363d68810; merge base: fb7e324f81cf05516e7ebcd82aced3af8eb2c94b; pre-merge checkpoint: 04197a2944cb286d391894777f089216de4cca63.
- Integrate both upstream commits using a genuine two-parent merge, retaining both histories. All 51 upstream paths accounted for; 12 overlapping files received three-way merge resolutions. The remaining upstream paths are taken unchanged except explicitly adapted Docker/cache inputs, slot-policy retention and turn-key tests.
- Native integration: dynamic/lazy slot policy, recurrent-state handling, communication and pipeline updates, Inkling, model/C-ABI updates; retain soft Codex idle leases and hybrid VRAM/RAM pool accounting. Leased idle slots are warm/preferred for retention but may be reclaimed when required for admission. Native state fingerprints intentionally change with source/ABI changes; old disk KV may be rejected safely and rebuilt rather than silently reused.
- Python integration: preserve Codex response/tool protocol, exact rendered prefix cache and generated-turn replay. Standard API can canonicalize tool-argument ordering, but whitespace-sensitive content remains distinct and canonical replay uses its own key/cache namespace. Preserve protected markers; add regression cases for namespace isolation, reordered keys, whitespace and retained slots. Retain upstream typed argument coercion, model updates and slot telemetry with Codex retained-slot/hybrid fields.
- Build integration: preserve custom CMake cache identity and add its inputs to Docker build context; retain both CMake test registries; extend CPU and CUDA CI and add non-publishing text/vision SM86 Docker PR validation. No runtime model changes or branch resets. AGENTS.md retained unchanged.
- Baseline CI: prior Linux/Windows CPU and Linux CLI interoperability pass; restricted Windows host-edit interoperability failed before integration (run 48305909547). Tokenizer/direct-tool run 48305909523 and upstream Docker release run 48299893382 passed on their original commits. These are not candidate results.
- Required before promotion: candidate CPU, tokenizer, Linux/Windows CUDA, CTest and Docker workflow results; restricted-host native patch acceptance; local real-GPU Qwen4/DFlash2, repeated reset/release, independent and shared-context agents, restart/disk restore, cache identity, hybrid overflow, dashboard and performance comparison. Compare TTFT, prefill/decode throughput, memory and concurrency against original codex under identical configurations. No performance numbers or live GPU validation yet. GitHub API environment cannot compile/test locally. Existing live acceptance obligations remain in force.
- Do not merge into codex unless required checks pass and hardware regressions are verified. Open a draft validation PR to trigger pull_request CI (not permission to promote). Update this log with verified check outcomes and follow-up fixes before marking ready.

## GPU dashboard identity

The GPU cards now use NVML names plus exact PCI subsystem identities, optional manufacturer part numbers, an offline PCI ID snapshot and optional local per-board names. See [GPU names](docs/gpu-dashboard-names.md). Six CPU identity tests passed in an isolated Python run; the dashboard smoke harness is exercised separately. Exact retail name and VRAM temperature detection on physical Windows GPUs still require live hardware verification.


## 2026-12-10 — Integration CI follow-up and latest Codex dashboard sync

- Initial candidate 8c006ad17ad1858d22d5f5128594f2fbe53bb0b9: 8 of 10 hosted jobs passed. CPU Ubuntu/Windows and Ubuntu interoperability (48314084182), both tokenizer jobs (48314084184), Windows CUDA compile (48314084183), text and vision Docker builds (48314084310). Linux Qwen4 CUDA compilation also passed; CTest 20/21 passed, only VMM test failed at process load: libcuda.so.1 missing on CPU-only hosted runner (job 148338682069). No GPU VMM result.
- Restricted Windows interoperability job 148338681153 repeats the baseline host failure, including absolute-path WinError 5 and relative workspace not found, exact 38,420-byte wire patch/replay and one first-attempt native patch; no invalid tool attempts/retries/transport mismatch. No evidence of an integration-induced protocol regression. Restricted checks remain unchanged. Added an independent same-repo-only Windows full-access scripted native-patch fixture, no live inference and no production permission changes.
- Corrected driverless CTest handling using a temporary toolkit stub path only when libcuda.so.1 is absent; the upstream VMM assertions are unchanged, its own exit 77 denotes hardware unavailable, not a pass. Real Linux GPU VMM gate remains open.
- Codex advanced by two commits, 174b62b27a747260e3ca9ab12939da1121918742 and 9382cb2dbd8ef06fc0e037d3946655cc1c5671d9. Merge the current Codex head into the integration candidate; preserve 12 exact changed blobs plus append-only PROGRESS from both branches (13 newer Codex paths). Retain PCIe telemetry, memory temperature, NVML/NVAPI fallback and GPU board identity. Add the GPU identity and telemetry tests to both CPU jobs.
- New [integration release gate](docs/codex-upstream-2.1.0-validation.md) distinguishes hosted tests, hardware tests, native cache namespace, full-access and restricted host acceptance, benchmark requirements. Next: verify latest candidate ancestry/tree, rerun PR CI, record actual outcomes, resolve remaining failures, complete local GPU and performance tests. Do not promote until required validation passes. No new measurements claimed.


## Custom test suite isolation

Baseline: upstream QEngine 2.1.0 `7793da12c335501fa09e994e13cc9b9363d68810`; integration input `51f441d2b3c7f2d9a46342fc4a456cbd5af789bc`. Restore all 118 original test files byte-for-byte, move 46 custom-only files and seven modified original-test variants into `tests/custom/`. Keep prior regression assertions and fixtures. New independent persistent-store and cache-identity cases, physical GPU telemetry comparator and comparator fixtures, self-tested sequential runner and standalone C++20 test build are registered in `tests/custom/run.py`. Earlier historical commands in this log refer to their former locations; current commands are in `tests/custom/README.md`. Native identity changes on rebuild because root CMakeLists.txt is part of the existing compatibility fingerprint. No production inference logic changed. Real-client, native-build and GPU acceptance remain unverified for this revision until actually run; do not infer them from the structural Git-tree audit.

## 2026-12-10 — Local Windows CPU suite follow-up

The supplied `cpu.json` from the custom suite at `7d203c1` reported 35 PASS
and two FAIL across 37 groups in 24.735 seconds of summed group time.
The parser reported PASS despite skipping its two checkpoint-tokenizer
sections, so the corrected interpretation is 34 PASS, one PARTIAL and two
FAIL. Both failures assert that a previous response must have been evicted.
The adapter also raised WinError 32 while cleaning up its still-open temporary
SQLite database after the failed assertion. No missing dependency errors
remain in this report.

The production response store now assigns a strictly increasing logical write
timestamp inside the insert transaction (including across restart and wall
clock rollback) and uses rowid as a secondary sort key for legacy tied rows.
The schema, budget, entry limit, payload format and model namespace are
unchanged. The adapter eviction fixture closes its database on assertion
failure. Add deterministic tests for equal clock ticks, replacement, restart
with a backwards clock and old tied rows, and runner fixtures for parser
partial-result classification. Isolated SQLite reproductions confirmed the
old ordering bug and passed the revised SQL in four scenarios; the revised
parser skip pattern matched the supplied output. Full repository and Windows
test execution after this patch remains pending. Keep native, host and
live GPU validation separate.

## Generic commentary and completion upgrade

Original source baseline 7d203c15e93ba0901fd89bef941a619ce0517a56; integrated
on top of 86f8052fc856391f9ab198216379439ee202bdd2 without overwriting the
intervening response-store, dashboard or runner changes. Fixed the semantic
short-caption blind spot and the first-occurrence false-completion path. Added
bounded whole text classification, retry before visible output, validated
caption suppression, model-facing replay cleanup, native tool-continuation
phase, stable prompt policy, auxiliary summary filtering and aggregate
diagnostics. Updated the old regression expecting first-time completion and
registered independent custom commentary tests in the runner and CPU CI.
Upstream tests are unchanged. Verification status at implementation: CI
execution and live RTX 3090/Qwen and Windows Codex acceptance are outstanding.
See docs/codex-completion.md.

Follow-up: the committed classifier blob 2f4ee129b2c671f8ea41f3f2f2e4e6e0b4ca33c9
was matched byte-for-byte in a local Python environment. 146,150 focused
phrase, stream-prefix, combination, preservation, replay and prompt-policy
assertions passed. The whole branch could not be cloned in that environment,
and no Actions result was reported at the time of checking. This does not
establish full HTTP/WebSocket, native CUDA or live checkpoint acceptance.
Added server-local suppression markers for repeated tool turns, stronger
caption guidance at six matches, a native Code Mode regression and a dedicated
read-only live-commentary acceptance case. New integration tests remain
pending execution.

## 2026-12-10 — Windows native and Codex 0.175.0 host validation

User-supplied local reports: 38/38 CPU groups (including the added commentary
regression), 6/6 standalone native C++ Release checks, and five real Codex
0.175.0 smoke cases (CLI, no environment, goal, nested MCP/subagent and native
WebSocket) passed with scripted inference. The five smoke reports together
show seven first-attempt native JS calls, ten validated calls and zero
bridges, invalid calls, retries, stream failures or disconnects. The real
CLI benchmark replay fixture also passed HTTP and WebSocket. Restricted
and explicit full-access native patch were blocked before execution by the
0.174.0 version guard. These reports do not embed the Git revision and do
not establish live checkpoint or GPU acceptance.

The test-only host version gate now supports auto selection of the two
smoke-tested versions, exact overrides, and BLOCKED prerequisite results.
The direct smoke and phase-1 defaults remain pinned for existing CI.
All native patch byte-verification, permission restrictions and explicit
full-access opt-in remain intact. The new test infrastructure changes
require a local rerun; do not mark patch acceptance complete until actual
host file edits and receipts pass. No production server code changed.

## 2026-12-10 — Local live regression follow-up

User-supplied reports: independent-session KV reuse passed (5,706 of 5,707
identical prompt tokens reused; 21,944 of 21,961 reused with shared leading
instructions and unchanged new-session context size). Warm phase passed;
reported restart restore returned 322/323 and 21,944/21,961 cached tokens,
but the short prompt returned 0/306 and the fourth case did not execute.
No independently recorded restart instance IDs or storage-tier provenance
are available. Short-prompt persistence remains open.

Windows Codex 0.175.0 restricted HTTP and WS native patches failed preflight
filesystem access; the explicit scripted full-access HTTP fixture passed
exact target/payload/unrelated file verification, including 38,420-byte
wire payload and replay. No permission policy changed.

After earlier idle preflight blocks, supplied diagnostics showed zero active
requests/compactions/warmups. The live commentary test passed tool continuation,
final answer and legacy replay; live DFlash on, grammar off, concurrency 1,
one trial passed all 9 cases. The generation-only native patch simple probe
(effort none) emitted one first-attempt native patch, 64 output tokens,
zero bridges/retries/transport failures, but failed exact canonical content.
The actual patch was not captured, so semantic correctness and failure cause
are unknown. Add opt-in bounded raw patch comparison and default structural
diagnostics to the test report, preserve the strict gate, and classify readiness
prerequisites as BLOCKED. No production inference changes. New fixture checks
and live probe reruns remain required. Historical reports do not establish
acceptance of every change in the current head.

## 2026-12-10 — Concurrent DFlash regression and patch fixture correction

User-supplied live regression passed 27/27 cases across three trials, concurrency
4, DFlash enabled and tool grammar disabled (38.594 s runner time). This gate
checks short/long sentinel replies, greeting behavior, chat and Responses
endpoints, and aggregate diagnostics. It does not certify every speculative
decoding configuration, generation task or sustained workload.

Both generation-only simple patch reports (effort none and medium) had the
same 142-byte, six-line patch hash, with a first difference at character 33,
line 2. The exact candidate using `*** Update File: config.toml`, the correct
5-to-15 edit, and no final LF matches the observed SHA-256
`85f5170dd85c5ea744d5854fb13e0c77a2109188838af90583d30f09c6d39e83`.
The expected patch is 148 bytes including LF. The original synthetic
prompt supplied file contents but never specified the filename. Correct the
fixture instructions for both simple and stress cases to explicitly request
`qwen.config.toml`. Preserve the canonical patch and strict comparison;
include a regression reproducing the wrong-filename output. No production
tool rewriting or inference changes. Both live requests had one first-attempt
native patch call, no bridge/retry/transport errors and zero reported reasoning
tokens. The revised prompt requires live retesting; short-prompt disk
restoration and restricted Windows host access remain unresolved.

## Windows command-policy rejection recovery (2026-12-10)

Distinguish client execution-policy blocks from Windows permission failures. Recognize direct pre-spawn and nested Code Mode failure envelopes, preserve original results, prevent advice to switch executors after denial, and count sanitized guidance requests without logging commands or changing client settings. Added CPU regression fixtures to the existing `error-recovery` catalog and a disposable Windows acceptance procedure in `docs/codex-profile.md`. Verification: copied the exact committed classifier blob `5dadc49479020e3750407ce3060969baf8ee71cc` into the isolated Python environment and verified its Git blob hash. Passed 25 focused checks: nine policy-rejection cases, seven false-positive controls, six existing error classes, and three recovery-guidance checks. Full repository CPU/CI (including translated Responses and diagnostics integration) and real Windows client approval behavior remain to be checked; the environment cannot clone the repository. The server cannot identify an undisclosed host rule or grant permissions.

## 2026-12-10 — P0 autonomous workload reliability, phase 1

User benchmark evidence: all 9 forced direct API matrix phases passed (390
fixture calls). Real Codex CLI 0.175.0 matrix passed 3/6 phases, 23/26 independent
sessions, with 230/260 verified fixture results. One 8-session HTTP agent
accepted only two of ten fixture records and ran for 271 seconds while seven
peers completed in 30–35 seconds; the phase generated 64,051 tokens without
API/schema/stream failures. Failure cause is not proved by aggregate counters.
The sustained 50-call WS fixture passed, and 8-session WS passed 80/80 with
sampled hybrid KV usage of 1,248,149 tokens (722,602 RAM). These are separate
sessions, not spawned child agents, and configurations are historical.
Latest short-prompt restoration passed all four cases but no restart ID or
native read trace was included. Both corrected live patch probes passed.

Implement default-on task-local host rejection detection and bounded
predispatch recovery in addition to existing advisory repetition logic.
Explicit application rejection and transient failure are separate classes.
Use only complete single-call correlated outcomes; don't count replays,
polls, explicit test commands, successful data, changed application error
evidence, or uncertain/transient results as confirmed rejections. Opaque
scripts need explicit cell/client failure evidence. Six identical rejections block that same action in the next
auto-tool response; twelve consecutive literal MCP application rejections
also block further guesses to that tool for that response. Never block the
whole JS host, rewrite commands, change permissions or fabricate results.
Reuse existing finite retry budget; if no alternative/final response is
generated, report stalled_tool_workflow explicitly. Native output and
adaptive reasoning limits are unchanged. Add CPU fixture cases for recovery,
atomic dispatch, exhaustion and negative controls. Remaining: run the new
CPU and real-client/live matrix gates, retain failed-agent evidence and
aggregate turn-level usage, then address prefill/tool-choice and scheduling.

### P0 evidence and cumulative usage follow-up

Add bounded content-free client-turn aggregation to the existing request
budget ledger, using explicit hashed thread/turn or session/turn metadata.
Count retries and sampled partial generation without claiming exact usage
on disconnect; separate unidentified requests and child threads. Merge
observations across reporting replicas; retain only recent bounded state.
No new fixed thinking or global output quota is imposed. The default
rejection guard bounds confirmed stalls; arbitrary cross-response quota
enforcement and broader semantic progress tracking remain future work.

Preserve receipt-free failure evidence in real CLI benchmark reports before
cleaning their isolated homes. Classify invalid receipt, out-of-order step,
invalid step type and exhausted fixture; retain bounded step traces, event
counts, available failed-session usage and observed replay groups. Do not
change fixture inputs/results or acceptance criteria. Add useful verified
tool calls per wall-second and separate rejection/guard counters.
New pure CPU tests exercised locally (five tests); verify their committed
blobs match the tested source. Complete adapter, real Codex and live GPU
checks still need to run. Final-answer prefix reuse, tail latency, RAM
access/eviction, tool-definition transfer and summary performance remain
next phases.
