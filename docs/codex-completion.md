# Preventing silent Codex turn completion

Codex normally streams Responses API requests. A model can generate hidden reasoning and then EOS without an assistant answer or a usable tool call. Before this change the adapter reported `response.completed` even with an empty output array or only a reasoning summary. A coding harness can treat that as successful task completion.

The adapter now validates the model's terminal reason and actionable output before returning completion, including full batches of function/custom/client tools. Empty stop or invalid tool calls are resampled once by default, using the same prompt and requested model/effort; only if no visible text or executable calls were emitted. No client tool is executed by QEngine. Once visible text was sent, an invalid tool batch fails rather than resampling or silently completing. A length/content-filter finish remains incomplete and no partial calls are dispatched. Exhausted recovery returns an explicit error instead of inventing a successful response. Reasoning summaries are generated only after actionable output passes validation. Failed responses are not saved as successful conversation turns.

The existing native chat endpoint reports a parser fallback flag to the Codex adapter only, so malformed tool markup cannot masquerade as a valid answer. Other chat clients retain their existing fallback behaviour. Retries include attempted output tokens in usage and preserve the first attempt's input/cache accounting.

Set `QE_CODEX_EMPTY_RETRIES=0` to disable adapter resampling (errors remain explicit); values 0–3 are accepted. Recovery may cost additional decode time, and deterministic decoding may fail again. Logs identify `empty_model_response`, `invalid_model_tool_call`, or `invalid_model_finish` without copying hidden reasoning or prompt content.

CPU test: `python tests/test_codex_completion.py -v`. A real GPU model may still legitimately decide to finish early with visible text; the adapter cannot judge whether the coding task is actually complete. Test a real Codex session and inspect server logs to diagnose the specific incident.
