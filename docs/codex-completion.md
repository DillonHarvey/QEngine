# Preventing silent Codex turn completion

Codex normally streams Responses API requests. A model can generate hidden reasoning and then EOS without an assistant answer or a usable tool call. Before this change the adapter reported `response.completed` even with an empty output array or only a reasoning summary. A coding harness can treat that as successful task completion.

The adapter validates the terminal reason and the entire tool batch. Code Mode allows two retries by default and direct mode allows one. Invalid calls receive a request-local correction. Retry is possible while the client has received no visible text or tool calls. A length or content-filter stop produces an incomplete response with partial calls removed. Exhausted recovery produces an error. Only validated turns enter response history.

The existing native chat endpoint reports a parser fallback flag to the Codex adapter only, so malformed tool markup cannot masquerade as a valid answer. Other chat clients retain their existing fallback behaviour. Retries include attempted output tokens in usage and preserve the first attempt's input/cache accounting.

Set `QE_CODEX_EMPTY_RETRIES=0` to disable adapter resampling (errors remain explicit); values 0–3 are accepted. Recovery may cost additional decode time, and deterministic decoding may fail again. Logs identify `empty_model_response`, `invalid_model_tool_call`, or `invalid_model_finish` without copying hidden reasoning or prompt content.

CPU test: `python tests/test_codex_completion.py -v`. A real GPU model may still legitimately decide to finish early with visible text; the adapter cannot judge whether the coding task is actually complete. Test a real Codex session and inspect server logs to diagnose the specific incident.
