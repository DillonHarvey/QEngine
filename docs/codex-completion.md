# Preventing silent Codex turn completion

Codex normally streams Responses API requests. A model can generate hidden reasoning and then EOS without an assistant answer or a usable tool call. Before this change the adapter reported `response.completed` even with an empty output array or only a reasoning summary. A coding harness can treat that as successful task completion.

The adapter validates the terminal reason and the entire tool batch. Code Mode allows two retries by default and direct mode allows one. Invalid calls receive a request-local correction. Retry is possible while the client has received no visible text or tool calls. A length or content-filter stop produces an incomplete response with partial calls removed. Exhausted recovery produces an error. Only validated turns enter response history.

The existing native chat endpoint reports a parser fallback flag to the Codex adapter only, so malformed tool markup cannot masquerade as a valid answer. Other chat clients retain their existing fallback behaviour. Retries include attempted output tokens in usage and preserve the first attempt's input/cache accounting.

Set `QE_CODEX_EMPTY_RETRIES=0` to disable adapter resampling (errors remain explicit); values 0–3 are accepted. Recovery may cost additional decode time, and deterministic decoding may fail again. Logs identify `empty_model_response`, `invalid_model_tool_call`, or `invalid_model_finish` without copying hidden reasoning or prompt content.

CPU test: `python tests/test_codex_completion.py -v`. A real GPU model may still legitimately decide to finish early with visible text; the adapter cannot judge whether the coding task is actually complete. Test a real Codex session and inspect server logs to diagnose the specific incident.


## Assistant phases and bounded workflow guidance

A completed assistant message accompanying validated tool calls now carries `phase: commentary`; a completed ordinary answer carries `phase: final_answer`. Interrupted or incomplete text has no final-answer phase. Buffered messages carry their known phase when added; long streaming messages may initially have no phase until generation completes. Explicitly replayed assistant phases are retained, and a commentary item followed by a call is rendered in the same Qwen assistant message. This follows the Codex 0.174.0 protocol without pretending to know whether the user's task is actually complete.

The model catalog also instructs the local assistant to reuse findings, consult authoritative schemas, group independent reads where appropriate, and stop when the requested change is verified. When at least three recent tool turns in the current task share the same short progress preamble, the adapter can append a bounded request-local developer note. This catches repetitive narration even when the individual tool calls/results differ. It does not reject calls, alter tool output, create additional inference, or persist new instructions into response history. Set `QE_CODEX_PROGRESS_GUIDANCE=0` to disable that note. Legitimate polling and new user tasks are not hard-limited.

CPU regressions: `python tests/test_codex_completion.py -v`. A live Codex workload must still measure total commands, repeated preambles, first-attempt tool validity, completion correctness, and latency before claiming a speedup.
