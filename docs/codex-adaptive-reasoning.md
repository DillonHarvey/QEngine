# P1: Adaptive-only reasoning allocation

Default-on for Qwen Codex Responses (HTTP, SSE and WebSocket). The ordinary
4K/8K/16K/32K/64K effort-based thinking ceilings and configured server thinking
budget maps are bypassed in adaptive mode. All non-off effort values use the
same native template default and adaptive allocation policy, but have distinct
request-local behavioral profiles enabled by default. The existing Codex
effort names/aliases remain accepted; no new wire enum is required.
None/off disables thinking. Max retains its 262144-token total output default;
other presets retain 131072. Explicit max_output_tokens, real context room,
the answer-tail reservation, repetition/loop guards and cancellation remain
in force. The existing short fresh-greeting output guard also remains.

## Behavioral effort profiles

| Codex effort | Model guidance |
| --- | --- |
| none | Thinking disabled; direct execution and essential verification |
| low | Simplest correct approach; focused reads, edits and verification |
| medium | Balance speed, dependencies, practical alternatives and tests |
| high | Root causes, edge cases, assumptions and regressions |
| xhigh | Architecture, competing approaches, failure modes and integration |
| max | Resolve material uncertainty and systemic causes; end-to-end validation |

The exact text is in `server/codex_reasoning.py` (`EFFORT_PROFILES`). These
are instructions, not native effort settings or guaranteed thinking-token
counts. Every enabled profile still follows the common next-action policy
below. Even Max should immediately execute an obvious authorized action.

The original resolved Codex effort is captured before Qwen native template
aliases can collapse it. The profile is appended after the common policy
inside the first system message, or in a new render-only system message if
one is absent. A disabled thinking request (including an explicit zero
budget) gets the none profile. The catalog displays distinct descriptions
without changing model slugs, supported wire values or the shared base
instructions. Warmup, HTTP/SSE, WebSocket generation and eligible retries
use the same render path. History, tool payloads and cache namespaces are
unchanged. Same-effort requests render identically for identical inputs;
switching effort changes the prompt at the profile and can invalidate
the following cached prefix. Existing exact-prefix checks remain in force.

Set `QE_CODEX_EFFORT_PROFILES=0` before server startup to restore the shared
policy and catalog descriptions for A/B comparison **without** restoring
fixed thinking limits. `QE_CODEX_ADAPTIVE_REASONING=0` remains the separate
legacy rollback and disables the adaptive policy and profiles.

## Task-aware action guidance

Default-on in adaptive Qwen Responses. Alongside the shared reasoning
policy and selected effort, a compact action playbook gives the model
specific methods to apply to the **next** action in a larger task.

| Task profile | Specific focus |
| --- | --- |
| list_files | Known directory, bounded scope, no duplicate listings |
| read_file | Exact file/range, truncation checks, reuse verified content |
| process_status | Poll the existing process; do not restart to check it |
| search_code | Exact symbols and paths, expand only useful results |
| simple_edit | Minimal correct edit, preserve other changes, verify diff |
| run_tests | Relevant checks, actual exit status, avoid redundant runs |
| test_results | Distinguish product, fixture and environment failures |
| module | Interfaces, coherent implementation, failure paths and tests |
| debugging | Evidence-driven hypotheses, root cause, regression tests |
| architecture | Design alternatives, invariants, state and resource costs |
| code_review | Prioritized concrete findings, no unrequested edits |
| tool_recovery | Actual error/schema, authorized correction and verification |

The exact instructions and deterministic selector live in
`server/codex_task_reasoning.py`. Only an unambiguous, bounded, full-match
latest user instruction selects a focused prompt. Mixed, long or rich input
falls back to the general playbook; during complex tasks Qwen uses the
applicable next-action rule itself. The server does not guess the next
action from a previous tool call, tool output or arbitrary Code Mode JS.
A matched focus is advisory and follows the current user turn across
tool results and retries, not a command to repeat the completed action.
Historical tool outputs represented as user messages are excluded.

The general playbook is stable in the system prefix; the focus is rendered
as an in-place developer message immediately after the current user turn.
Identical input renders identically, and the focus does not split tool-call
batches. Focus changes can invalidate the cached suffix beginning at a
previous or current user turn, not the common system prefix. Neither
profile text nor focus markers are stored in canonical history. The
existing strict standalone fast-budget classifier still runs before any
guidance injection; task profiles do not change token limits, tool
selection, validation, cancellation or permissions.

Set `QE_CODEX_TASK_PROFILES=0` before server startup for A/B comparison
without disabling the effort profiles or adaptive budgets. The native
generation diagnostics expose only a whitelisted `task_reasoning_profile`
label (including `general`) per attempt when enabled, not prompt text.

A client that explicitly supplies a numeric reasoning.max_tokens still gets
that limit (0 disables thinking, negative means no separate cap). Internal
retries of explicitly capped requests retain their measured unused allowance.
These are request contracts, not automatic effort ceilings.

| Next action | Suggested thinking tokens |
| --- | ---: |
| Listing files | 0–128 |
| Reading a known file | 0–256 |
| Checking a process | 0–256 |
| Straightforward edit | 256–1024 |
| Interpreting test results | 512–2048 |
| Implementing a module | 2048–8192 |
| Complex debugging | 4096–16384 |
| Architecture and difficult reasoning | 16384–65536 |

Ranges are soft targets, not fixed ceilings. Difficult work can exceed
65536 if total generation and actual context capacity allow it. A stable
render-only system policy guides each next action without modifying stored
history or tool payloads. Warmup and generation use the same policy.
Updating the rendered prefix causes a one-time matching-prefix change per
effective effort. Cross-effort reuse is limited to tokens before divergence;
no KV state is relabeled as compatible.

The conservative standalone listing/reading/process classifier can apply
a temporary native first-attempt threshold, only for unambiguous requests
with tools, auto choice, no explicit cap, and no guard. If existing whole
response validation permits retry before visible output or tool dispatch,
the temporary threshold is removed. The retry shares the remaining total
generation capacity; no new output allowance, fixed thinking cap, additional
retry count, or host-side execution is introduced. A syntactically valid but
incorrect response cannot automatically be detected by this adapter.

Set QE_CODEX_ADAPTIVE_REASONING=0 only for rollback/comparison: this restores
the legacy preset ceilings. Ordinary Chat Completions, Anthropic and non-Qwen
models are unchanged. Native forced closing still requires supported
tokenizer/grammar APIs.

## Verification

Run python tests/custom/test_codex_reasoning.py -v and Codex guard/diagnostics
regressions. CI includes this suite on Windows and Ubuntu. Scripted tests
cover uncapped adaptive requests, explicit limits, fast-path retries,
catalog labels and budget telemetry, distinct profiles, alias/off resolution,
render-only idempotence, rollback, same-effort warmup/continuation, and
checkpoint-template/tokenizer rendering in the native test suite. Compare
the profile flag 0/1 on the real checkpoint
using disposable Codex workloads across HTTP and WebSocket. Test exact edits,
correctness, concurrent workers, median/p95 reasoning tokens and wall time,
and prefix reuse after warmup. Exercise a hard task that actually needs more
than the former 32K/64K thinking limit. Keep synthetic and live results separate.

In /v1/codex/diagnostics adaptive requests report thinking_policy=adaptive
and preset_thinking_budget=null. Per-attempt thinking_budget=null and source
adaptive mean no independent thinking cap. A temporary threshold reports
adaptive_fast with its action label and numeric thinking_budget. Remaining
thinking allowance is null when uncapped; remaining_output_tokens and
remaining_generation_capacity remain finite. Explicit/legacy caps retain
numeric remaining_thinking_tokens. No raw prompt or reasoning text is added
to these diagnostics. The suggested ranges are not measured optima.
