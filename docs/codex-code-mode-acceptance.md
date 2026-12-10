# Codex Code Mode compatibility and acceptance

The protocol baseline is upstream Codex CLI 0.174.0, tag `rust-v0.174.0`, commit `2d42293d1d32079068f1e4ed8aa70fdbf146ec01`. QEngine adapts the model to the tool declarations on each Responses request. Codex runs the JavaScript and owns the tools, execution cells, approvals, sandbox and agents.

## Protocol matrix

| Capability | QEngine handling | Evidence and limits |
| --- | --- | --- |
| Code Mode selection | Qwen model entries and reasoning aliases default to `code_mode_only` with `supports_search_tool`. Generated named profile enables the four Code Mode features. Explicit direct mode is supported. | Upstream catalog mode takes precedence over feature flags. Strict-only mode stays strict when the host is unavailable. [Mode selection](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/tools/mod.rs) · [Features](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/features/src/lib.rs) |
| Freeform execution | Native Qwen tool envelope carries the exact JavaScript input. The request registry restores the original custom name and namespace and preserves call/item identities. | The upstream exec grammar accepts source and an optional first-line pragma. QEngine reserves native delimiter lines and rejects ambiguous batches. JavaScript syntax and runtime exceptions belong to the client. [Exec declaration](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/tools/code_mode/execute_spec.rs) |
| JSON functions, namespaces, tool choice, parallel calls | Request-scoped aliases, offline schema validation, selected/allowed/required tools and all-or-nothing batch admission. | Function arguments travel as a JSON string. Custom input travels as an uninterpreted string. [Wire item definitions](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/protocol/src/models.rs) |
| Discovery | `ALL_TOOLS`, nested ranked search and deferred schemas are provided by Codex. QEngine transports client-side `tool_search_call`, search outputs, namespaces and incremental additions. | Client-side discovery can change between calls. The adapter handles the stock removal/update wording and structured declarations. Arbitrarily customized prose does not authorize a shell bridge. A client owns the complete private inventory. [Description format](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/code-mode-protocol/src/description.rs) · [Incremental updates](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/context/world_state/top_level_tools.rs) |
| Async cells and interruption | Exec and wait replay as separate tool types. Cell IDs, partial results, repeated notifications and final results remain client data. A declared wait function can carry its terminate argument. | The bundled function requires `cell_id` and permits `yield_time_ms`, `max_tokens`, `terminate`. QEngine stores no cell scheduler. [Wait declaration](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/tools/code_mode/wait_spec.rs) · [Wait handler](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/tools/code_mode/wait_handler.rs) |
| Subagents and goals | Each agent has its own requests, identities, scoped history and selected tools. QEngine transports agent tool calls and goal continuations. | The runner checks the real goal-completed event and verifies subagent spawn plus result exchange. Codex exec serializes only certain collaboration events, including spawn, send-input, wait/resume and close. [CLI event mapping](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/exec/src/event_processor_with_jsonl_output.rs) · [Goal lifecycle](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/app-server/tests/suite/v2/thread_goal_empty_responses.rs) |
| Streaming and request cancellation | HTTP SSE provides creation, progress, item, text/reasoning or tool deltas, and one terminal event on a writable stream. Invalid batches have no runnable item. Disconnects propagate to inference and replica workers. | Pinned Codex consumes custom-input deltas and completed output items. Function-argument delta/done events are accepted informational events. A closed connection cannot receive a terminal frame. Background Responses jobs, provider WebSockets and the OpenAI background cancel endpoint are outside this local synchronous HTTP provider. [Codex SSE decoder](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/codex-api/src/sse/responses.rs) |
| Replay and compaction | Supports `previous_response_id`, full replay, result-only continuation, dynamic tool metadata and QEngine compaction references. Explicit thread IDs scope continuity. | Fresh sessions do not inherit another conversation. Opaque summaries refer to the producing QEngine store. Shared storage or origin routing is necessary across replicas. [Response and compaction items](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/protocol/src/models.rs) |
| Reasoning and model discovery | Catalog reports fitted per-agent context and supported efforts. Responses include optional generated reasoning summaries. | Raw hidden reasoning is not a public reasoning summary. Catalog aliases address one loaded checkpoint. [Model metadata](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/protocol/src/openai_models.rs) |
| Native constraints and persistent cache | Tool envelopes use the existing token mask/verification path. Matching prompt prefixes may reuse compatible live or persisted state. Changes to relevant tokenizer/template/model inputs affect the compatibility signature. | Validation includes CPU simulated tokens, optional real checkpoint tokenizer, source/build checks and a real GPU workload. First-attempt validity, DFlash effects, 12–15k input and ≥99% cache hit require local measurements. |
| Hosted features and media | Direct client tools execute under the client. Structured text and supported inline images replay through QEngine's supported model modalities. | Provider-hosted web search, image generation, remote MCP execution, foreign encrypted content and full audio replay need separate provider support. Client tool success is directly asserted by the acceptance client and cannot be inferred from a valid transport item alone. |

## Reproducible checks

From the checked-out repository run the CPU tests in `.github/workflows/codex-cpu.yml`. The `interoperability` job installs the exact Codex CLI and calls the real host against a loopback QEngine adapter with scripted model output. Each CI artifact contains structural request captures collected by that job. Captures omit paths, instructions, tool arguments and results. The committed release fixture comes from run [48231231505](https://github.com/DillonHarvey/QEngine/actions/runs/48231231505) on `9ab2b42`. Both OS jobs passed all three real-host scenarios. The sanitized request keys, declared grammar and wait schema, item sequence and retained synthetic call IDs matched on Windows and Ubuntu. The first app-server request offered three tools. Its body and declarations measured 26,639 and 17,790 bytes on Windows and 26,331 and 17,628 bytes on Ubuntu. Qwen token counts require rendering and tokenization on the matching checkpoint. `tests/custom/test_codex_release_fixture.py` reconstructs private values with synthetic text and replays the captured async and goal item shapes, including the goal tool output without a call ID. The extended [target-release run](https://github.com/DillonHarvey/QEngine/actions/runs/48232242106) passed four scenarios per OS and added captured parent and child requests. Each OS verified six first-attempt native JavaScript calls, two ordinary waits, zero shell bridges, zero retries, zero invalid attempts and zero stream disconnects. This establishes client transport with scripted inference. Qwen generation validity requires the hardware workload below.

For an installed Codex CLI 0.174.0 with its official host and the Python dependencies listed in the workflow, the following are independent commands.

```powershell
python tests/custom/codex_cli_smoke.py --capture codex-wire-shapes.json
python tests/custom/codex_cli_smoke.py --no-environment --capture codex-app-server-shapes.json
python tests/custom/codex_cli_smoke.py --goal --capture codex-goal-shapes.json
python tests/custom/codex_cli_smoke.py --nested --capture codex-nested-shapes.json
```

The normal smoke uses read-only permissions and verifies a real V8 calculation, a yielded cell, an explicit wait, matching result IDs and a final model-facing message. The no-environment smoke uses an app-server thread without attached filesystem environments. The goal smoke sets a genuine thread goal through the public app-server API and waits for Codex to confirm completion. The nested scenario does ranked discovery, invokes a read-only MCP fixture, forks a child and checks that its answer reaches the parent. It uses separate thread IDs and the effective parent/child catalogs. These scenarios replace generation with fixed output.

The QEngine named provider uses standard HTTP. In 0.174.0 the incremental tool catalog is enabled for Responses Lite and for the Bedrock/GCP legacy routes selected by `incremental_tools_feature`. The ordinary local catalog does not advertise Lite. WebSocket continuations are where Codex sets `previous_response_id`. Local adapter tests separately exercise explicit previous IDs, incremental declarations, schema withdrawal and search outputs. [Route selection](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/core/src/session/step_context.rs) · [Wire request types](https://github.com/openai/codex/blob/2d42293d1d32079068f1e4ed8aa70fdbf146ec01/codex-rs/codex-api/src/common.rs)

### Windows GPU acceptance

Use a rebuilt native executable/DLL from this branch, the Windows Qwen profile and an otherwise idle server. Reusing the current launcher preserves the machine's checkpoint, fitted context, RAM pool and persistent cache settings. Stop the server gracefully before switching configurations. Keep its existing disk cache. Start a new Codex process after a profile refresh. The single-server Windows launcher automatically refreshes a local Qwen endpoint on port 8080. For a non-default endpoint use `python server/codex_profile.py --base-url http://127.0.0.1:PORT/v1`.

In PowerShell, set the two options **in the terminal that starts QEngine** and run the usual launcher in that terminal. Repeat for the four combinations in the table. Values reported by `/v1/codex/diagnostics` must match the requested settings. The loaded-drafter flag confirms availability; Qwen4 may still choose MTP for individual steps. Keep the same build, model, tokenizer, server settings and cache directory between a matrix run and its restore.

| Matrix | Server environment `FLASH_DFLASH` | Server environment `QE_CODEX_TOOL_GRAMMAR` | Arguments for both commands |
| --- | ---: | ---: | --- |
| DFlash2 and constrained | 1 | 1 | `--dflash on --grammar on` |
| DFlash2 and unconstrained | 1 | 0 | `--dflash on --grammar off` |
| MTP and constrained | 0 | 1 | `--dflash off --grammar on` |
| MTP and unconstrained | 0 | 0 | `--dflash off --grammar off` |

Example for the first row, using the model path on the local machine and two PowerShell terminals.

```powershell
$env:FLASH_DFLASH = '1'
$env:QE_CODEX_TOOL_GRAMMAR = '1'
```

Start the existing launcher. If starting the single server directly from its configured Python environment, this invocation reads the checkpoint and the same cache settings as that environment. Set `$env:FLASH_DFLASH_MODEL` to the actual drafter safetensors path if the checkpoint is outside standard locations.

```powershell
$model = 'C:\Users\Dillon\Desktop\Qwen4\Models\Qwen4-35B-A3B-KF4-DenseINT8-QEngine'
python server/codex_profile.py --launch -- --model "$model" --port 8080 --devices 0,1 --max-ctx 1M --reasoning-effort xhigh
```

In the test terminal run this command after the server is ready. The default three trials cover each advertised reasoning level. On the described Qwen4 catalog this yields 180 observed client tasks per matrix combination. The results file is updated after every task. It contains statistics and failure categories. A private temporary workspace and one synthetic read-only MCP server provide verifiable challenges without using a personal connector for the test.

```powershell
$model = 'C:\Users\Dillon\Desktop\Qwen4\Models\Qwen4-35B-A3B-KF4-DenseINT8-QEngine'
python tests/custom/codex_live_acceptance.py --dflash on --grammar on --tokenizer "$model\tokenizer.json" --report acceptance-on-on.json --trials 3
```

After the run, gracefully stop and restart QEngine using identical settings. Before any other workload, check the saved prefix with the same report. Each run seeds a unique probe prefix. The runner checks that the restarted instance has served zero Responses requests, that all configured replicas are ready, and that at least 99% of the identical probe's input came from cache on its first request.

```powershell
python tests/custom/codex_live_acceptance.py --phase restore --dflash on --grammar on --tokenizer "$model\tokenizer.json" --report acceptance-on-on.json
```

Run the other rows with the corresponding flags and a distinct report file. A failed task, stream disconnect, invalid call, failed restoration or reliability below threshold returns a nonzero exit. Read the per-task outcome and server counters alongside the CLI usage. Retries and shell bridges have separate counters. The first-attempt validity denominator counts the first tool batch in each tool-generating response. An unparseable batch contributes at least one rejected call. Valid native functions, including wait, count as successes. Bridged calls, rejected batches and calls produced only on a retry contribute zero successes. A second gate divides first-attempt native JS calls by all delivered native or bridged orchestration calls. Both thresholds are 99%. Any invalid call, incomplete response or direct-mode request fails the workload independently.

The 12,000–15,000 input-token band is the supplied baseline under Dillon's original local configuration. The CLI's installed skills, date, workspace path and offered tools can change the measured value. If establishing a different controlled baseline, pass measured limits using `--min-context` and `--max-context`, retain the original failing run and explain the difference using top-level tool count, tool bytes and initial logical versus cached input. No tool schema, secret, generated command or private connector output is needed in a shared report.


## P0 native file editing

When the client's enabled Code Mode catalog declares the freeform `apply_patch(input: string)` method, QEngine advertises a literal Begin Patch/End Patch input form. The adapter uses a JSON string literal to call that native method without shell, template-literal, or PowerShell interpretation. Direct `apply_patch` declarations remain direct. The host retains permissions, patch parsing and filesystem ownership. This preserves the patch string, not an arbitrary binary file or host-specific line-ending policy. The adapter rejects invalid Unicode scalar values and incomplete raw patches before dispatch; it does not attempt to repair ambiguous edits.

Run `python tests/custom/codex_phase1_acceptance.py --scripted --native-patch --effort none --report p0-cpu.json` for scripted real-client HTTP and WebSocket verification with a >32 KiB synthetic payload. Run `python tests/custom/codex_phase1_acceptance.py --native-patch --effort xhigh --trials 3 --report p0-live.json` against the rebuilt local QEngine server for real Qwen generation. Each case independently checks exact bytes, the unrelated file, and the audit receipt. The scripted case verifies the precise raw patch in the client transcript; live generation can choose different equivalent patch context. Failure stages distinguish adapter validation, absent native route, delivery/replay, host execution or model patch content, and readback. No live model result is implied by scripted success. `native_patch_calls` and `first_attempt_patch_calls` are separate from `native_js_calls` and legacy shell bridges.


### P0 live failure follow-up

The Windows live case on 9 December returned zero native patches after 151,149 generated tokens. The new model-only `apply_patch` tool is available only when the real host declares its freeform patch method and no direct declaration conflicts. Its raw string becomes the existing client-owned exec item before dispatch. Availability counters distinguish missing declarations from model non-selection. This does not expose a new client wire tool or grant filesystem permissions.

Start with a single live HTTP case: `python tests/custom/codex_phase1_acceptance.py --native-patch --transport http --effort xhigh --trials 1 --timeout 120 --report p0-live-2.json`. Update and restart QEngine before testing. The runner defaults to stopping after the first live failure, with a 12-request and 16,384 completed-generation token budget for native patch tests; `--keep-going` opts into the complete matrix and zero disables either budget. These counters are sampled, not in-flight token limits, so a generation can exceed the token budget before it is observed. The process timeout uses files and bounded process-tree termination rather than waiting for inherited pipes. Partial CLI events are counted even when killed. Global diagnostics require an exclusive server; an HTTP case observing WebSocket traffic aborts as a transport mismatch or concurrent traffic, not proof of client misconfiguration. Reports contain counts and categories, not transcripts.


### Windows permission failure investigation

The scripted server now captures client-replayed patch and readback results independently of the local transcript and filesystem. Reports preserve each case when workspace inspection or cleanup raises an OS error, recording the phase, errno and Windows error code. `--host-details` (scripted CPU only) adds bounded raw synthetic host results for local diagnosis; review these before sharing because they may contain paths. `--keep-fixture` (scripted only) retains the disposable directory and prints its location. The default remains cleanup and sanitized reporting. `--windows-sandbox` selects a backend only in the disposable test profile; it never changes installed Codex permissions. The default remains unelevated; alternative modes must be supported by the host. No permission bypass, automatic escalation, or ACL reset is performed. Windows host root cause remains unverified.


### Explicit Windows workspace probe

The user report on `2660d39` verified the 38,420-byte patch and replay, zero invalid calls/retries, and one first-attempt native patch, but the native host returned `Failed to write file` for the absolute workspace target and its shell readback returned `FileNotFoundError` for the relative target. This does not establish an NTFS ACL or working-directory root cause. The fixture now sets `--cd` and `--add-dir` to the same disposable workspace, passes explicit `workdir` to scripted shell calls, and checks relative/absolute target visibility and readability before attempting the patch. The real host still performs edits, and every byte must still verify. `--fixture-parent` selects an existing directory under which a new random fixture directory is created; only the workspace child is an explicit writable root. Windows CI compares the original system-temp location and an explicit non-temp location. For a local test, use `python tests/custom/codex_phase1_acceptance.py --scripted --native-patch --transport http --effort none --timeout 60 --fixture-parent "$HOME" --host-details --keep-fixture --report p0-host-3.json` from PowerShell. This is diagnostic, not a claim that the backend is fixed. No installed profile, ACL, or sandbox mode is changed.


### Match the user's Code Mode Only permission configuration

The user clarified that their ordinary Codex installation is Code Mode Only with full filesystem access and no sandbox. Earlier test failures were under a fresh isolated CODEX_HOME that explicitly requested workspace-write plus windows.sandbox=unelevated, not that ordinary configuration. Their third report also shows WinError 5 during the absolute-path read probe outside system TEMP and an unexpected shell cwd. The explicit `--full-access` diagnostic requests the official `danger-full-access` CLI mode without a Windows backend override, while retaining the separate temporary CODEX_HOME, Code Mode Only catalog and byte-exact acceptance checks. It is accepted only with `--scripted --native-patch`; no live-model or automatic permission escalation is allowed. This is an unsandboxed process and is not a test of sandbox security. The default restricted test is unchanged. Run `python tests/custom/codex_phase1_acceptance.py --scripted --native-patch --full-access --transport http --effort none --timeout 60 --host-details --keep-fixture --report p0-host-full.json` to diagnose the user configuration without changing installed permissions. Full-access success would establish the ordinary transport/host combination, not fix or establish the exact restricted-token backend cause.


### Verified local Windows full-access result and next generation gate

The user-provided f585104 scripted HTTP run passed: 38,420 bytes exact, 1.46 seconds, one first-attempt patch, two successful read-only shell calls, four requests, zero invalid calls/retries/bridges, all three files and four preflight checks verified. Restricted sandbox failures remain separate. After updating and restarting the live server, run `python tests/custom/codex_p0_model_probe.py --case simple --effort none --timeout 60 --report p0-model-simple.json`. Then repeat with `--case stress` and a fresh report. Each is one live HTTP Responses call, auto tool choice, simplified synthetic Codex catalog, requested 4096 maximum output tokens and no host execution. Canonical minimal patch comparison excludes equivalent contextual patches. This tests generation separately, not end-to-end live task completion. The scripted-only full-access diagnostic guard is unchanged.
