# P1: Adaptive reasoning allocation

Default-on for Qwen Codex responses. None/Low/Medium/High/Extra high/Max
retain the native thinking-close thresholds 0/4096/8192/16384/32768/65536.
Default total output is unchanged: 131072, or 262144 for Max. Smaller
explicit budgets are honored. Native forced-close overhead can add a
small number of thinking tokens; context and answer-tail limits still apply.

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

A stable render-only system policy guides each next action without adding
turn-specific text to history or altering tool payloads. Both warmup and
generation render it. The upgrade changes the prompt prefix once: old KV
entries only match the unchanged portion, with normal reuse afterward.

Most ranges are soft and the model can escalate immediately. The strict
standalone listing/reading/process classifier alone reduces the native first
attempt threshold, only with tools, auto choice, no explicit budget and no
loop guard. Ambiguous or ongoing work retains the full selected ceiling.
If existing response validation allows a retry before visible output or
tool dispatch, measured unused reasoning from the shared ceiling becomes
available. No additional retries or host tool execution are introduced.
A valid but incorrect answer is not automatically detected by the adapter.

Set QE_CODEX_ADAPTIVE_REASONING=0 before starting QEngine to disable both
the guidance and fast threshold. The selected ceiling still applies.
Ordinary chat-completions, Anthropic, and non-Qwen models are unchanged.
Native enforcement requires existing tokenizer/grammar support.

## Verification

Run python tests/test_codex_reasoning.py -v and the Codex guard/diagnostics
regressions. CI runs the new suite on Windows and Ubuntu. Compare flag 0/1
on the same real checkpoint, DFlash2 settings, effort and disposable tasks
using existing workload/native patch acceptance harnesses. Include fresh
and replayed HTTP/WS requests, simple read-only tasks, edits, passing/failing
tests, complex debugging, architecture and parallel workers.

Record median/p95 reasoning tokens and wall time, task completion, exact
file bytes, first-attempt valid tool calls, retries, and cached tokens.
Diagnostics include preset_thinking_budget, per-attempt thinking_budget,
thinking_ceiling, adaptive_action, reasoning_tokens and remaining_thinking_tokens.
No raw prompt or reasoning content is added to telemetry.
Acceptance: lower simple-task reasoning/latency without worse correctness,
completion or warm-cache reuse. The initial ranges are not measured optima.
