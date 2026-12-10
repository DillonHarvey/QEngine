# Preventing silent Codex turn completion

Codex normally streams Responses API requests. A model can generate hidden reasoning and then EOS without an assistant answer or a usable tool call. Before this change the adapter reported `response.completed` even with an empty output array or only a reasoning summary. A coding harness can treat that as successful task completion.

The adapter validates the terminal reason and the entire tool batch. Code Mode allows two retries by default and direct mode allows one. Invalid calls receive a request-local correction. Retry is possible while the client has received no visible text or tool calls. A length or content-filter stop produces an incomplete response with partial calls removed. Exhausted recovery produces an error. Only validated turns enter response history.

The existing native chat endpoint reports a parser fallback flag to the Codex adapter only, so malformed tool markup cannot masquerade as a valid answer. Other chat clients retain their existing fallback behaviour. Retries include attempted output tokens in usage and preserve the first attempt's input/cache accounting.

Set `QE_CODEX_EMPTY_RETRIES=0` to disable adapter resampling (errors remain explicit); values 0–3 are accepted. Recovery may cost additional decode time, and deterministic decoding may fail again. Logs identify `empty_model_response`, `invalid_model_tool_call`, or `invalid_model_finish` without copying hidden reasoning or prompt content.

CPU test: `python tests/custom/test_codex_completion.py -v`. A real GPU model may still legitimately decide to finish early with visible text; the adapter cannot judge whether the coding task is actually complete. Test a real Codex session and inspect server logs to diagnose the specific incident.


## Assistant phases and bounded workflow guidance

A completed assistant message accompanying validated tool calls now carries `phase: commentary`; a completed ordinary answer carries `phase: final_answer`. Interrupted or incomplete text has no final-answer phase. Buffered messages carry their known phase when added; long streaming messages may initially have no phase until generation completes. Explicitly replayed assistant phases are retained, and a commentary item followed by a call is rendered in the same Qwen assistant message. This follows the Codex 0.174.0 protocol without pretending to know whether the user's task is actually complete.

The model catalog also instructs the local assistant to reuse findings, consult authoritative schemas, group independent reads where appropriate, and stop when the requested change is verified. When at least three recent tool turns in the current task share the same short progress preamble, the adapter can append a bounded request-local developer note. This catches repetitive narration even when the individual tool calls/results differ. It does not reject calls, alter tool output, create additional inference, or persist new instructions into response history. Set `QE_CODEX_PROGRESS_GUIDANCE=0` to disable that note. Legitimate polling and new user tasks are not hard-limited.

CPU regressions: `python tests/custom/test_codex_completion.py -v`. A live Codex workload must still measure total commands, repeated preambles, first-attempt tool validity, completion correctness, and latency before claiming a speedup.


## Phase 1: terminal lifecycle and tool result correlation

Non-streaming inference replies must contain exactly one well-formed assistant choice. Invalid token accounting and malformed stream frames are rejected explicitly; a second terminal marker or generation after a finish reason cannot produce a successful response. An interrupted stream closes any already-published text item as incomplete before `response.failed`, includes reported usage when available, and never dispatches a partially assembled tool call. Failed responses are not stored as successful continuation state. No automatic transport retry is attempted after interruption because the consumed token budget or delivered side effects may be uncertain.

Tool-result replay retains explicitly supplied status, success and exit-code metadata in the model view, without changing stored result text. A queued/in-progress result does not clear its pending identity. Explicit alternate references must match a known call; unrelated local outputs arriving alongside a pending generated call remain historical data rather than being attributed to that call. Codex still owns tool execution, waits, permissions and cancellation. The adapter does not claim that a successful response proves the user's overall task is complete. Long streaming text still uses an unknown phase until its completed item is available.

Regression coverage: `python tests/custom/test_codex_completion.py -v` and `python tests/custom/test_codex_adapter.py -v`. Live Codex/GPU acceptance is required separately.


## Phase 1: explicit phase continuation and reconnect safety

The adapter accepts the internal chat backend's optional `message.phase` / `delta.phase` values `commentary`, `partial_answer` and `final_answer`, validates consistency, and preserves a nonfinal phase with a validated tool batch. A nonfinal message without a continuation or a final phase with tools is rejected and may receive a bounded corrective retry before visible output. Legacy Qwen generation does not have to emit these fields; absent explicit metadata, validated tool preambles and ordinary terminal answers retain the existing fallback. The generic commentary guard described below supersedes the history-dependent exact-prefix fallback. `QE_CODEX_PROGRESS_GUIDANCE=0` disables this heuristic, not explicit phase validation. No arbitrary prose classifier or task-success claim is introduced. Explicit partial answers are supported with tool calls; multiple phase-changing assistant messages inside a single native generation remain unsupported.

Tool-result fingerprints include nondefault execution status so a pending result cannot be mistaken for a completed or failed result on replay. Both HTTP and WebSocket use `previous_response_not_found` for unavailable or wrong-scope previous responses; the client can explicitly replay its own input. On socket disconnect, cancelled inference is closed and request state is released. QEngine does not execute or cancel client-owned tools; Codex owns those lifecycles. Token totals are derived from reported input/output counts and nullable details are normalized. Real CLI smoke scenarios exercise commentary, partial answer, a yielded JavaScript cell, wait, and final answer on both transports. Hardware inference and actual task success remain separate verification gates.


## Phase 1: replica and compaction failure boundaries

The HTTP replica relay enforces contiguous event sequence numbers and stable response identity. A torn worker stream retains already-delivered assistant text and completed items in a terminal failure, closes open text items as incomplete, and does not synthesize completed tool calls from partial arguments. The router retains its existing 404 status for an unavailable stored owner but supplies the same `previous_response_not_found` code as the direct adapter. No side-effecting call is automatically replayed by QEngine. Compaction validates its backend result and fails explicitly without returning a replacement context when generation is malformed, unfinished or nonterminal. Shared usage formatting normalizes both inference and compaction. Generic commentary prefix checks are bounded to small text windows and do not repeatedly process long streamed answers.


## Phase 1 acceptance gate

Malformed tool envelopes and invalid adapter options are rejected before tool dispatch. Explicit result references must resolve consistently; historical client outputs preserve media and status without attaching to unrelated calls. The phase-specific real-client gate reproduces a one-setting TOML edit in a disposable workspace and CODEX_HOME, validates exact target bytes and an unrelated file, requires a readback confirmation, and records command counts, retries, token usage and elapsed time. The at-most-eight shell execution target is reported separately from correctness. CI runs `python tests/custom/codex_phase1_acceptance.py --scripted --effort none --report codex-phase1-cpu.json` with a real CLI and controlled backend, including nonterminal-response recovery on both transports. On an idle local QEngine server run `python tests/custom/codex_phase1_acceptance.py --effort xhigh --trials 3 --report codex-phase1-live.json`. Do not use `--scripted` for GPU acceptance. The full live matrix in `docs/codex-code-mode-acceptance.md` remains the broader hardware gate. No adapter can independently prove completion of arbitrary tasks; verify real task effects. Native Qwen's unphased generation still uses the documented compatibility fallback.

## Generic commentary guard (default on)

Tool-enabled Responses requests now recognize bounded, whole low-information
announcements even on their first occurrence. Case, punctuation, whitespace,
short variants and combinations are handled without classifying arbitrary prose.
A standalone announcement with no continuation raises nonterminal_model_response
and uses the existing bounded corrective retry budget before exposing text.
Exhausted retries fail explicitly. No tool is fabricated, forced or re-executed.
Native parsed tool batches carry commentary phase; final-answer phase is
assigned after terminal validation. Native Qwen does not emit semantic
partial-answer markers; explicit provider partial answers remain supported.

Validated tool batches accompanied only by generic narration omit that narration
from the wire output and newly saved assistant history. The complete tool batch,
IDs, arguments, results, usage and terminal events are preserved. Potentially
generic short stream prefixes are buffered until divergence or validation;
substantive text streams normally and published text is never retracted.
Output-length and content-filter terminations remain incomplete.

Old generic tool preambles are omitted only from the model-facing copy of
history, leaving canonical history and wire fingerprints intact. Repetition
analysis examines original correlated results. Preserve useful commentary,
reasoning, tool outputs, final and partial answers, quoted/code examples,
tool-free/no-tool requests and explicit literal output. An auxiliary reasoning
summary containing only generic narration is omitted; automatic tool summaries
remain enabled. The stable native prompt policy encourages action instead of
announcements. A repeated failed correction escalates without bypassing the
existing retry budget, explicit client constraints or tool permissions.
No cache namespace or token ID is rewritten; changed rendered prompts can
naturally miss old prefixes.

QE_CODEX_COMMENTARY_GUARD=0 disables the new enforcement independently;
QE_CODEX_PROGRESS_GUIDANCE=0 also disables it for legacy rollback compatibility.
Explicit phase validation remains mandatory. GET /v1/codex/diagnostics reports
generic_terminal_rejected, generic_commentary_suppressed,
generic_commentary_chars, generic_replay_omitted, generic_replay_chars and
generic_summary_suppressed. Replica aggregation includes these counters.
Character counts measure omitted text, not estimated token savings.

Run python tests/custom/run.py commentary completion repetition diagnostics summaries http-websocket.
Run the existing live native-patch and live-regression suites on the actual
checkpoint separately. This is not proof that the model completed an arbitrary
user task; useful task effects and real GPU behavior require live verification.

Server-retained histories also record an internal boolean when a validated
tool preamble is suppressed. It carries no raw text, is never emitted on
the wire or rendered to the model, and lets the bounded repetition detector
recognize repeated narration after suppression. After six matching tool turns
guidance explicitly asks the model to emit the next necessary call directly.
Stateless full wire replay has no such private marker; it still receives the
stable prompt policy and first-occurrence guard. No global conversation state
is added. Run the live-commentary case separately to measure actual checkpoint
continuation and replay:
python tests/custom/run.py live-commentary --allow-live -- --trials 1
