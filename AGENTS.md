# QEngine development

Work from the current branch head and preserve unrelated changes. Check PROGRESS.md for the latest verified state and outstanding hardware runs.

## Codex integration

Use the tagged OpenAI Codex implementation as the wire protocol authority. Keep client tool declarations, aliases and retry state request-local. The Codex host executes JavaScript, shell commands and MCP tools and owns cell, subagent and permission state. Validate a whole tool batch before publishing any call.

Delegated workers must make small, independently verifiable writes, check tool results, and leave concise handovers (files, checks, remaining work, blockers). Resume from verified files and tool results after interruption; do not restart completed work or claim a truncated tool call succeeded. The coordinator uses Codex-owned resumption, not a second scheduler.

Keep prompt construction deterministic. Preserve exact custom input, namespace, call ID and output item ID through replay. Only share compatible token prefixes across independent requests. Record CPU fixture results separately from live checkpoint results. Update PROGRESS.md when a verification gate changes.

Qwen4 normally loads `chat_template.jinja` from the checkpoint. Exercise the effective `Profile.tokenizer()` and that template when changing prompt construction. The sanitized Codex 0.174.0 fixture records real HTTP replay and declared host tools. Use the Windows acceptance procedure for first-attempt generation, DFlash2 and post-restart KV measurements.

## Live inference regression gate

Read docs/codex-live-regression.md before enabling experimental constrained DFlash2 or always-on Code Mode grammar by default. Preserve existing cache namespaces. Never interpret mock inference or CUDA compilation as a live correctness result. Record bounded live GPU runs and exact failing settings in PROGRESS.md.

## Adaptive Qwen reasoning

In default Codex adaptive mode, do not reintroduce fixed effort-based thinking ceilings or server budget-map defaults. All non-off efforts share the adaptive policy; distinct behavioral profiles use the original request effort (before native aliases), not numeric allocations. Keep these profiles render-only, deterministic for each effective effort, and separate from canonical history. Task-aware guidance must be advisory: select a focused profile only from clear latest user intent before rendering, use the stable action playbook for complex steps, and never classify tool output or opaque JavaScript as a new instruction. Preserve the common prefix and tool-call batch order; do not change the fast-budget classifier. The ranges are soft next-action targets, and temporary read-only fast-path thresholds must not constrain eligible retries. Preserve explicit client limits, total output/context capacity, off mode, and existing safety guards. Keep telemetry explicit about uncapped reasoning versus finite total generation.

## Test ownership

Keep upstream tests outside `tests/custom/` identical to the selected upstream revision. Add fork regression cases inside `tests/custom/` and register them in its `run.py` catalog. Use `python tests/custom/run.py --list` to select independent cases. Preserve both positive and negative checks, native assertions in Release, and explicit skipped/blocked results. Do not count scripted CPU tests as live GPU acceptance. Update `tests/custom/README.md` and PROGRESS.md for new features or verified gates.

## Commentary completion

Keep low-information commentary handling bounded and deterministic. Retry
unsupported progress-only termination before publication within the existing
budget or report explicit failure. Suppress only whole generic tool captions
after validation; preserve useful updates, literal requests, partial answers,
tool identity, host permissions and canonical history. Keep the native prompt
policy stable for prefill and replay. Run the independent commentary,
completion, repetition, diagnostics, summaries and HTTP/WebSocket tests.
Scripted CPU fixtures do not prove live Qwen task completion.
