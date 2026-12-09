# Codex local Qwen profile

The Codex branch serves a normal OpenAI model list at `GET /v1/models` and a Codex model catalog at `GET /v1/codex/models`. Requests to `/v1/models?client_version=...` also return the Codex catalog. The catalog uses the loaded engine's fitted per-sequence context window, not its aggregate KV capacity. Replica mode uses the smallest context of the responding replicas.

For loaded Qwen4 and Qwen3.8 checkpoints the Codex base slug supports none, low, medium, high, xhigh and max. The Codex picker lists only the flexible base model; its reasoning submenu contains all six efforts. Fixed-effort aliases of the same checkpoint remain in the catalog with Codex visibility `hide` for API and old-session compatibility. They do not load separate model weights. The flexible model defaults to xhigh when supported. Fixed aliases override stale reasoning values in a request. Unknown Responses model IDs return model_not_found.

Default Codex budgets (1k = 1024 tokens):

| Effort | Thinking tokens | Total generation tokens |
| --- | ---: | ---: |
| None / off | 0 | 131072 |
| Low | 4096 | 131072 |
| Medium | 8192 | 131072 |
| High | 16384 | 131072 |
| Extra High | 32768 | 131072 |
| Max | 65536 | 262144 |

Total generation includes reasoning, final text and tool calls, per the Responses API; the actual remaining model context can reduce it. Qwen4 renders medium as native high and max as native xhigh without collapsing their Codex budgets. Qwen3.8 renders high and max as native xhigh. Thinking-off disables reasoning. The existing fresh simple-greeting guard remains capped at 512 thinking and 1024 total tokens by default. Explicit request max_output_tokens, reasoning.max_tokens and server thinking-budget overrides retain precedence; QE_CODEX_DEFAULT_OUTPUT_TOKENS overrides the normal total limit and QE_CODEX_MAX_OUTPUT_TOKENS overrides the Max total limit. These are ceilings, not required token consumption.

With the engine already serving localhost:8080, run:

```sh
python server/codex_profile.py
codex --profile qwen
```

Use `/model` in Codex to choose the base model and then its reasoning level. Refreshing an old profile with a selected fixed alias migrates it to the base slug while preserving its effective reasoning level in normal and plan mode. Restart Codex after a checkpoint or context change. The helper reads the live catalog, writes `qwen.models.json` and `qwen.config.toml` in CODEX_HOME (default ~/.codex), and sets reasoning xhigh when available, automatic summaries, actual context, and a conservative auto-compaction threshold (80 percent of the context). It leaves unrelated settings intact, backs up changed configuration files, and migrates only the obsolete inline qwen profile. It does not change credentials, sandbox, or approval policy. Hosted web search remains disabled. Native Responses WebSockets are preferred when the live server advertises support; HTTP/SSE remains available. Set `QE_CODEX_WEBSOCKETS=0` before starting the server and refreshing the profile to force HTTP. Independent replica routers advertise WebSockets when all responding worker catalogs support them. A connection remains on its selected worker; HTTP/SSE stays available. A fresh Codex installation must support named profile files (0.134 or newer).

### Configuration warning migration

Current Codex (including the pinned 0.174.0 client) no longer recognises the legacy TOML key `model_supports_reasoning_summaries`. Profile refresh removes that key from the named Qwen profile, including when imported from an old inline Qwen profile. The catalog still advertises `supports_reasoning_summaries` and `supports_reasoning_summary_parameter`. The supported `model_reasoning_summary` preference is preserved, defaulting to `"auto"` if unset. Backups retain the original configuration. Other profiles and unrelated global settings are not changed.

Code Mode's under-development warning is separate and expected. QEngine does not suppress it or disable Code Mode. Users who explicitly want to hide that informational notice can set `suppress_unstable_features_warning = true` at the top level of their own `config.toml`; this does not stabilise experimental features.

To supervise server startup and refresh the profile when the fitted context is known:

```sh
python server/codex_profile.py --launch -- --model /path/to/checkpoint --port 8080 --max-ctx 1M --reasoning-effort xhigh
```

The launcher uses this mode and waits for the local catalog. It refuses an occupied API port rather than configuring against the wrong instance.

The configured context is the actual served per-agent maximum. A requested 1M window may be smaller on the host. No catalog entry claims to switch to an unloaded checkpoint: select another checkpoint and restart the server to change weights. These changes do not replace the need for native CUDA and real Codex integration testing.

## Compact Codex Code Mode (Qwen default)

Qwen entries including all reasoning aliases advertise `tool_mode: code_mode_only` and `supports_search_tool: true`. The named Qwen profile enables Code Mode, the standalone host, and ranked tool discovery inside exec. Structured settings are preserved and global config is unchanged except for existing legacy-profile migration. Catalog refresh backs up the previous JSON.

The Codex client owns discovery, execution and permissions. Do not disable MCP servers to reduce prompt size. Start a fresh Codex session after updating the server/profile. Strict Code Mode requires a working `codex-code-mode-host` companion. If necessary, deliberately start QEngine with `QENGINE_CODEX_TOOL_MODE=direct` for compatibility (or `code_mode` for optional Code Mode), restart the server and refresh the profile. Non-Qwen checkpoints retain their direct-mode default. Do not mix modes across replicas.

Validate with fresh hey sessions, local read-only commands, MCP discovery/execution, concurrent calls, subagents and /goal. Compare actual logical input tokens, not just cached input. CPU tests simulate the model; real Windows/CUDA/Codex validation is required before claiming a token reduction.

The native Windows single-server startup refreshes the local Qwen profile on a loopback port 8080. The profile preserves valid model and reasoning preferences, reasoning-summary settings and provider-specific options when refreshed; hidden fixed-effort aliases migrate to the base model. Set `QENGINE_CODEX_AUTO_PROFILE=0` to opt out of server-side refresh. A supervised launch with `--home` updates only the requested profile directory.

See the pinned source matrix, CPU host checks and Windows live test commands in the [Code Mode acceptance guide](codex-code-mode-acceptance.md).
