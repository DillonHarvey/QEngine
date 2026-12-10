# QEngine custom regression and acceptance tests

This directory owns fork-specific tests. The upstream `tests/` tree outside
this directory is byte-for-byte identical to QEngine 2.1.0 revision
[`7793da1`](https://github.com/DillonHarvey/QEngine/commit/7793da12c335501fa09e994e13cc9b9363d68810)
(118 files). The integration branch's 46 additional test/fixture files were
relocated; the custom versions of seven modified upstream tests were preserved
here while the originals were restored. Do not add custom assertions to upstream
test files.

## Run a single test

Run from the repository root. The runner itself requires only Python 3.10+;
individual tests have the same dependencies as the server and existing CI.

```powershell
python tests/custom/run.py --list
python tests/custom/run.py token-cache
python tests/custom/run.py response-store
python tests/custom/run.py tool-protocol
python tests/custom/run.py repetition
python tests/custom/run.py commentary
python tests/custom/run.py reasoning
python tests/custom/run.py task-reasoning
python tests/custom/run.py warmup
python tests/custom/run.py gpu-telemetry
python tests/custom/run.py hybrid-kv
python tests/custom/run.py request-kv-placement dashboard
```

To install the CPU test dependencies in a dedicated Python environment, use
the repository's requirements or the pinned CPU dependency command in
`.github/workflows/codex-cpu.yml`. Node.js is required for the dashboard fixture.
CMake 3.24+ and a C++20 compiler are required for native policy tests.

## Run several or all safe CPU tests

```powershell
python tests/custom/run.py adapter completion error-recovery --report tests/custom/reports/protocol.json
python tests/custom/run.py --suite cpu --report tests/custom/reports/cpu.json
python tests/custom/run.py --suite native --report tests/custom/reports/native.json
python tests/custom/run.py --suite host --report tests/custom/reports/host.json
```

The default suite is CPU only. Each named check runs sequentially in a separate
process; one failure does not stop subsequent checks unless `--fail-fast` is
used. `--timeout` is a per-process override in seconds. `--suite native`
configures a standalone C++20 CMake project, builds each selected target and
runs its exact CTest name. It needs no CUDA toolkit, model, or GPU. The default
native build is `tests/custom/build/`; use `--build-dir` for a different
dedicated custom-test build (not the production engine build directory).
Assertions remain enabled in Release builds.

The full engine CMake project also registers the native checks under the
`custom` label. After building the full project, run
`ctest --test-dir build -C Release -L custom --output-on-failure` for custom
native tests and `ctest --test-dir build -C Release -LE custom --output-on-failure`
for upstream native tests.

Exit status 0 means every selected case passed. FAIL, PARTIAL (some checks
skipped), SKIP, BLOCKED, TIMEOUT and NOT RUN are distinct; all incomplete
selections return nonzero. JSON summaries retain case names, duration,
commands, step return codes, bounded output tails and not-run entries. Child
acceptance reports default to unique files under `reports/`, ignored by Git.
Do not publish local logs without reviewing them for paths and other private
details. An individual unittest method can also be run directly, for example:

```powershell
python tests/custom/test_codex_adapter.py -v CodexTests.test_token_restart_and_namespace
python tests/custom/test_persistent_cache.py -v TokenTests.test_budget_and_integrity
```

## Coverage map

| Component | Named runner checks |
| --- | --- |
| Responses adapter, history, exact replay, streaming and compaction | adapter, completion, real-cli-fixture |
| Model catalog, profile, model routing, reasoning effort and output budgets | models-profile, reasoning, diagnostics, guard |
| Local SearXNG JSON search, bounded results, tool errors, MCP stdio and named profile | searxng |
| Tool declarations, argument validation, namespace/call IDs, native JavaScript, MCP discovery, patches, wait/replay | tool-protocol, native-tool-protocol, qwen-envelope, qwen-mask, patch-acceptance-fixture |
| Recovery, retry limits, repetition, loops and completion phases (including pre-execution command-policy denials, nested Code Mode errors, and successful output false positives) | error-recovery, repetition, guard, completion |
| Reasoning summaries and asynchronous summary scheduling | summaries, adapter, completion |
| HTTP/SSE, WebSocket, replica WebSocket and cache-aware routing | http-websocket, replica-protocol, replica-websocket, cache-routing, warmup |
| Persistent content/response/token stores and corruption, bounds, namespaces | content-store, response-store, token-cache, cache-identity, adapter |
| Prompt-prefix reuse and tokenization correctness | prompt-prefix, parser, turn-key, qwen-checkpoint, json-unicode, prompt-token-audit |
| VRAM/RAM/disk KV policy, shared disk blocks, rejected-input retention, repeat-prefix policy, native cache identity | hybrid-kv, disk-kv, rejected-prompt-kv, repeat-prefix, native-cache-identity |
| Scheduling, admission, slot policy, Inkling settings and native slots | scheduler, slot-policy, inkling-settings, inkling-native-slots |
| Constrained speculative/DFlash row accounting and grammar masks | constrained-step, qwen-mask |
| GPU identity, PCIe, VRAM temperature, dashboard telemetry and presentation | gpu-identity, gpu-telemetry, gpu-comparison-fixture, dashboard, live-gpu-telemetry |
| Real Codex binary with isolated scripted inference; goal, subagents, MCP, patch, transport | host-cli, host-no-environment, host-goal, host-subagents-mcp, host-websocket, host-benchmark, host-native-patch |
| Live Qwen/DFlash/grammar, code generation, native patch and actual independent sessions | live-regression, live-code-mode, live-model-probe, live-native-patch, live-cross-session, live-cache-warm, live-cache-restore |
| Concurrency, physical throughput, HTTP/WS benchmarking | benchmark-fixture, live-websocket, live-workload, live-cli-workload |

The map is subsystem coverage, not a claim of exhaustive line, branch,
hardware, timing or numerical coverage. Individual checks are listed with
`--list`. Real-host tests require the pinned Codex CLI and a disposable fixture.
`inkling-native-slots` requires the native Inkling library at the existing
`build_srv/libqinkling.so` path; that is a separate Linux native gate.

## Live GPU and real-host acceptance

The live cases must be selected explicitly using `--allow-live`. Use an
isolated checkout, fresh test cache path, idle QEngine server, correct checkpoint
and a build matching this commit. Start with bounded trials. An actual model
pass must never be inferred from the scripted fixtures. The runner does not
restart your running server or alter your installed Codex profile.

```powershell
python tests/custom/run.py live-regression --allow-live -- --dflash off --grammar off --concurrency 1 --trials 1
python tests/custom/run.py live-regression --allow-live -- --dflash on --grammar off --concurrency 1 --trials 1
python tests/custom/run.py live-model-probe --allow-live -- --case simple
python tests/custom/run.py live-model-probe --allow-live -- --case stress
python tests/custom/run.py live-cross-session --allow-live
python tests/custom/run.py live-cache-warm --allow-live
```

After the warm phase, gracefully stop/restart the identical isolated server
using the same model and cache directory, then run:

```powershell
python tests/custom/run.py live-cache-restore --allow-live
python tests/custom/run.py live-gpu-telemetry --allow-live -- --dashboard http://127.0.0.1:9393
python tests/custom/run.py live-workload --allow-live -- --agents 1,2,4,8 --turns 4
```

For an exact retail board SKU check, add `--expect-board "PCI_BUS_ID=DISPLAY_NAME"`
after the separator, once per independently verified board. The physical
telemetry check uses bus IDs, not card ordering. It reports unavailable or
asynchronously unmatched driver metrics as partial rather than inventing values.

The existing restricted-host and full-access diagnostics remain different tests.
Full access is permitted only for the deterministic scripted native-patch
fixture; it is not a sandbox-security test or live model run:

```powershell
python tests/custom/run.py host-native-patch
python tests/custom/run.py host-full-access-patch --allow-full-access -- --host-details
```

For actual checkpoint grammar/token counts, set `QE_CODEX_TEST_TOKENIZER` and
`QE_MODEL` as documented in the tokenizer workflow. The CPU parser case also
runs two tokenizer-dependent sections when `QE_MODEL/tokenizer.json` exists.
Use the pinned RedHatAI/Qwen3.8-27B-INT4 tokenizer from
`.github/workflows/codex-tokenizer-regressions.yml` for parity with CI; a
missing tokenizer now makes the parser group PARTIAL, not PASS. Only the
tokenizer is needed for those parser sections. The token audit uses
`prompt-token-audit -- compare <baseline checkout> <model directory> <requests JSON>`.
See [release validation](../../docs/codex-upstream-2.1.0-validation.md),
[Code Mode acceptance](../../docs/codex-code-mode-acceptance.md) and
[cross-session cache](../../docs/codex-cross-session-cache.md).

## Codex client version selection

The host runner automatically selects an installed 0.174.0 or 0.175.0 client.
Select an exact release explicitly to test another version; an exact mismatch
or unknown automatically selected release is BLOCKED, not a functional failure.
The smoke-tested list does not certify patch acceptance. Direct smoke and
phase-1 scripts retain their historical 0.174.0 default for pinned CI, and accept
`--expect-version` explicitly. The runner records the observed client version
for each version-aware case. It never installs, downgrades or modifies Codex.

```powershell
python tests/custom/run.py --suite host --codex-version 0.175.0 --report tests/custom/reports/host-0175.json
python tests/custom/run.py host-native-patch --codex-version 0.175.0 --report tests/custom/reports/host-patch-0175.json
python tests/custom/run.py host-full-access-patch --allow-full-access --codex-version 0.175.0 --report tests/custom/reports/host-full-access-0175.json
```

The explicit full-access case remains scripted-only with a disposable local
workspace and isolated Codex configuration; no permission settings are changed
for the normal user profile. Restricted native patch remains a separate gate.

## Maintenance

Every future custom production change should add a positive and negative
regression here, register the check in `run.py`, and update this map.
Do not weaken tests to make them pass. Native cache identity conservatively
includes the root CMakeLists.txt, so this reorganization changes that fingerprint
on the next engine rebuild; do not bypass the existing compatibility check.

### Commentary acceptance

Run python tests/custom/run.py commentary for the CPU regression suite.
Run python tests/custom/run.py live-commentary --allow-live -- --trials 1
against an idle, restarted server for actual checkpoint output, validated
read-only fixture calls, and a seeded old-commentary replay. No shell or
workspace modifications are performed. A live report is distinct from CPU
verification.

### Live patch generation diagnosis

`live-model-probe` is generation-only and checks the exact canonical fixture
patch (with the original optional trailing LF). It is not a host editing test.
Reports include the server instance, preflight values, patch lengths, SHA-256
and first difference location, without exposing raw patch text by default.
Use `--show-patch` after the runner's `--` separator to include the bounded
synthetic expected/actual patch in the child report. Inspect the child report
named in the runner JSON. No model-produced patch or shell command is executed.

```powershell
python tests/custom/run.py live-model-probe --allow-live --report tests/custom/reports/live-model-debug.json -- --case simple --effort none --show-patch
```

Repeat with `--effort medium` to compare generation behavior separately.
The prompt explicitly identifies the relative target path `qwen.config.toml`.
The exact target remains mandatory: a patch for `config.toml` is not accepted,
even if the old and new setting values are correct. A canonical mismatch is
still a FAIL even if the generated patch might be semantically equivalent.
Do not treat a diagnostic as an acceptance pass.

### P0 host rejection guard

The existing repetition and completion groups now cover correlated host
rejection streaks. An API-valid tool call is not necessarily a successful
host operation. The server recognises explicit MCP rejection envelopes and
deterministic host failures, advises after three consecutive matching failures,
and rejects a batch before publication if it repeats an action already rejected
six times. After twelve consecutive application rejections of an identifiable
literal MCP tool, varying its arguments is no longer considered recovery in
that response. A different authorised strategy remains possible. The existing
bounded response retry budget and atomic publication checks still apply.
This guard applies to automatic tool selection only; it does not change
forced tool choices, host permissions, normal output limits, or adaptive
reasoning. Success, pending or transient results, a different cause/tool,
ambiguous correlation, changed application rejection evidence, explicit
test commands and new tasks do not extend a rejection streak. Opaque JS
requires a failed cell or explicit failure metadata, and never causes a
whole-host ban. Disable with QE_CODEX_HOST_REJECTION_GUARD=0
if comparing a baseline. Diagnostic counts are content-free. CPU acceptance
does not establish live task completion.

```powershell
python tests/custom/run.py repetition completion error-recovery diagnostics
```

### Cumulative turn usage and failed benchmark evidence

The diagnostics endpoint exposes recent_turn_budgets for explicit Codex
thread/turn (or session/turn) identities. It combines observed generation
across responses and retries; active/cancelled partial usage is labelled a
lower bound. Unattributed requests stay separate. Up to 512 completed-turn
entries per worker are retained for one hour after last recorded use, and
128 recent entries are exposed. Replica snapshots combine only matching
hashed identities from reporting workers. Retention and missing usage
mean this is not a durable accounting system or cross-worker hard quota.
Normal response ceilings and adaptive reasoning are unchanged.

Failed CLI benchmarks retain stage, accepted/rejected/missing step counts,
reason categories, bounded first/last step traces, partial client event
counts and available usage, and observed replay step groups before temporary
workspace cleanup. No receipt values, raw transcripts, command output or
call IDs are included in the new evidence. The fixture still rejects wrong
steps/receipts and the strict sequential replay/final receipt gates remain.

```powershell
python tests/custom/run.py p0-evidence diagnostics repetition completion error-recovery
```

Use the detailed benchmark report, not just runner output_tail, for diagnosis.

### Adaptive scheduler

`python tests/custom/test_adaptive_scheduler.py -v` tests the bounded pure scheduling policy, legacy fallback, age bypass, memory-pressure cap and telemetry. The test is also registered in the independent runner catalog as `adaptive-scheduler`. GPU/PCIe performance requires live tests; CPU fixtures are not live acceptance.
