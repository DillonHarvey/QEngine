# P1 — Intelligent repetition guidance

The Codex Responses adapter evaluates bounded, task-local evidence before
generation. It does not execute tools, modify replay history, synthesize tool
results, change call IDs, or terminate an agent. Codex still owns execution and
permissions. The existing in-generation exact/prose guard and finite output
limits are unchanged.

## Policy

- Compare correlated, complete batches; never count duplicate calls inside
  one parallel batch as separate turns.
- Recognize identical commands and short cycles, literal reads (including cat
  and Get-Content), repeated tests, failed edit strategies and shared agent
  infrastructure errors. Native JavaScript is recognized only for simple
  single-call literal wrappers; arbitrary code remains opaque.
- Exact text/result digests retain whitespace, paths, numbers and parameters.
  Recognized shell/Code Mode transport headers and test-duration footer fields
  are ignored. Unknown or oversized data cannot prove unchanged content.
- Changes in results, possible writes, new user instructions and incomplete
  history invalidate relevant evidence. Failed edits clear read/test evidence
  because failure does not prove an atomic patch. Explicit completed plan steps
  plus unchanged investigation results and matching commentary can support a
  resolved-step reminder; an inferred fact never marks a task completed.
- Pending cells/processes, wait/status tools and recognized transient failures
  are exempt. A real edit, new test selection or changing output can be
  legitimate progress. Commentary and replayed reasoning use conservative
  lexical similarity and a small synonym vocabulary, not embeddings.
- Guidance is emitted at 3, 6, 12, 24 and 48 matching observations (within
  the applicable history windows). It redirects the next action without
  rejecting or fabricating calls. The generic cross-turn guard is bypassed
  when P1 provides a note or identifies a wait, avoiding competing penalties
  or extra reasoning. It remains available for other cases.
- Inspect at most 256 recent messages, 48 batches of 8 calls each, 128 Ki
  characters per batch and 2 Mi characters across inspected batches. No external
  model, embeddings, persistent ledger or additional inference request is used.

## Controls and telemetry

Enabled by default: QE_CODEX_REPETITION_GUIDANCE=1. Set it to 0 to restore
the previous exact progress guidance and generic cross-turn guard.
QE_CODEX_PROGRESS_GUIDANCE=0 disables commentary/replayed-reasoning reminders,
not tool/result evidence. The native generation guards have separate settings.
The independent Codex error recovery guidance remains active.

GET /v1/codex/diagnostics exposes aggregate repetition_guidance_requests,
repetition_polling_exempt_requests and repetition_<category> counters. These
contain no arguments, paths, output, reasoning text or session identifiers.
A count measures a guidance observation, not proof of saved tokens or prevented
calls. Replicas sum the counters.

## Verification and limitations

Run python tests/custom/test_codex_repetition.py -v and
python tests/custom/test_codex_completion.py -v. The Codex CPU workflow runs both on
Windows and Ubuntu. Live Qwen4 and official client behavior still needs testing
on the target server. Compaction or truncated replay can remove old evidence;
arbitrary JS, external workspace changes and opaque errors are not semantically
understood. Repetition guidance cannot guarantee model compliance, and no
automatic tool rejection is introduced because retries can be legitimate.

## Short generic commentary

Whole generic captions receive a canonical signature even when removing filler
words leaves fewer than four terms. Recognized variants can match across
different legitimate tool actions. The existing bounded advisory thresholds
remain; actual suppression and nonterminal recovery are independent and require
complete tool validation. See docs/codex-completion.md for enforcement, flags,
literal-output exemptions and metrics.
