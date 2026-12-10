# Codex local Qwen profile

The Codex branch serves a normal OpenAI model list at `GET /v1/models` and a Codex model catalog at `GET /v1/codex/models`. Requests to `/v1/models?client_version=...` also return the Codex catalog. The catalog uses the loaded engine's fitted per-sequence context window, not its aggregate KV capacity. Replica mode uses the smallest context of the responding replicas.

For loaded Qwen4 and Qwen3.8 checkpoints the Codex base slug supports none, low, medium, high, xhigh and max. The Codex picker lists only the flexible base model; its reasoning submenu contains all six efforts. Fixed-effort aliases of the same checkpoint remain in the catalog with Codex visibility `hide` for API and old-session compatibility. They do not load separate model weights. The flexible model defaults to xhigh when supported. Fixed aliases override stale reasoning values in a request. Unknown Responses model IDs return model_not_found.

Default Qwen Codex behavior (1k = 1024 tokens):

| Effort | Thinking policy | Total generation tokens |
| --- | --- | ---: |
| None / off | Disabled; direct execution | 131072 |
| Low | Adaptive; fast, focused reasoning | 131072 |
| Medium | Adaptive; balanced reasoning | 131072 |
| High | Adaptive; root causes and regressions | 131072 |
| Extra High | Adaptive; comprehensive integration analysis | 131072 |
| Max | Adaptive; deepest reasoning when warranted | 262144 |

Total generation includes reasoning, final text and tool calls, per the
Responses API; actual remaining context can reduce it. All enabled adaptive
efforts use the same native template default and different behavioral
profiles. There is no fixed thinking ceiling except an explicit client
limit; the fresh-greeting total guard and temporary read-only thresholds
remain. Explicit request `max_output_tokens` and `reasoning.max_tokens` take
precedence. `QE_CODEX_DEFAULT_OUTPUT_TOKENS` and
`QE_CODEX_MAX_OUTPUT_TOKENS` override the corresponding total defaults.
`QE_CODEX_EFFORT_PROFILES=0` restores the common adaptive prompt only;
`QE_CODEX_ADAPTIVE_REASONING=0` restores legacy 4K/8K/16K/32K/64K ceilings.
See [adaptive reasoning](codex-adaptive-reasoning.md) for the complete policy
and cache/verification details.

With the engine already serving localhost:8080, run:

```sh
python server/codex_profile.py
codex --profile qwen
```

Use `/model` in Codex to choose the base model and then its reasoning level. Refreshing an old profile with a selected fixed alias migrates it to the base slug while preserving its effective reasoning level in normal and plan mode. Restart Codex after a checkpoint or context change. The helper reads the live catalog, writes `qwen.models.json` and `qwen.config.toml` in CODEX_HOME (default ~/.codex), and sets reasoning xhigh when available, automatic summaries, actual context, and a conservative auto-compaction threshold (80 percent of the context). It leaves unrelated settings intact, backs up changed configuration files, and migrates only the obsolete inline qwen profile. It does not change credentials, sandbox, or approval policy. OpenAI-hosted web search remains disabled; local live search is provided by the QEngine SearXNG MCP server (see below). Native Responses WebSockets are preferred when the live server advertises support; HTTP/SSE remains available. Set `QE_CODEX_WEBSOCKETS=0` before starting the server and refreshing the profile to force HTTP. Independent replica routers advertise WebSockets when all responding worker catalogs support them. A connection remains on its selected worker; HTTP/SSE stays available. A fresh Codex installation must support named profile files (0.134 or newer).

### Local web search (SearXNG)

The standard local QEngine profile (port 8080) registers the read-only
`qengine_searxng` MCP server automatically, using the same Python interpreter
and a bundled stdio adapter. Codex discovers the `web_search` tool through its
normal tool discovery and Code Mode execution; it is not an OpenAI-hosted
Responses tool. Direct mode can use the same MCP function. Search requests go
to `http://127.0.0.1:8888/search` by default. No API key or extra Python package
is required. The adapter runs on the Codex client machine, which must be able
to reach the local SearXNG instance (a LAN client needs its own local instance
or an explicitly configured local tunnel). SearXNG forwards queries to its
configured search engines; never send secrets in search queries.

Enable JSON responses in the existing SearXNG `settings.yml` search section:

```yaml
search:
  formats:
    - html
    - json
```

Restart SearXNG after editing its configuration. On Windows, check it and refresh
the Qwen profile after starting QEngine:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8888/search?q=QEngine&format=json' | Select-Object -ExpandProperty results | Select-Object -First 3 title,url
python server/codex_profile.py
codex --profile qwen
```

Ask Codex to use the SearXNG web search tool and cite its result URLs. In the
profile, `web_search = "disabled"` intentionally disables only the incompatible
OpenAI-hosted search, not this MCP tool. `codex --profile qwen mcp list` lists the
configured MCP servers. Set `QE_SEARXNG_URL` before profile refresh to use a
different local HTTP origin, e.g. port 9999. Set `enabled = false` under
`[mcp_servers.qengine_searxng]` in the named profile to disable it; refresh
preserves that choice. No global MCP configuration or permissions are changed.
Search supports optional result limits and day/month/year freshness filters;
it returns bounded snippets and links, not full-page browsing. Failed HTTP
requests are returned as explicit MCP tool errors, never invented results.
Run `python tests/custom/run.py searxng` (or
`python tests/custom/test_codex_searxng.py -v`) for offline regression tests.
A live SearXNG and Codex model smoke test is still required.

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

## Windows command-policy rejections

A host error such as `exec_command failed: CreateProcess ... Rejected(... rejected: blocked by policy)` is distinct from PowerShell syntax, NTFS access-denied and sandbox filesystem failures. QEngine classifies this as `policy_rejection`, preserves the original tool result, and supplies bounded recovery guidance. A rejected process did not start; other commands in a Code Mode cell or parallel batch may already have executed. The server does not grant permissions, rewrite a denied command into another shell, or modify execution rules.

Full filesystem access and the approval policy are separate. Upstream Windows reports describe forced PowerShell deletion being rejected even with Full Access and approvals set to Never. See [upstream issue #45403](https://github.com/openai/codex/issues/45403). This is consistent with a command-safety decision, not proof of the specific rule on any given machine. A profile refresh continues to preserve the user's configured permissions. The active Codex session may override file settings.

If a legitimate command is rejected, first record the exact CLI/Code Mode host version, effective session approval and filesystem policy, and the sanitized host error. Use the client's documented interactive approval/review option if available and authorized; otherwise report the blocked action. Do not switch executors, rewrite the command to evade policy, or disable protections. No server-side setting can override a client prohibition.

To verify on Windows, start a fresh Qwen-profile session in a disposable workspace, create a uniquely named regular test file, and verify it exists. Ask Codex to remove that exact test file using native PowerShell and the ordinary client approval workflow. Record whether the host accepts, requests review, or rejects the action, and independently verify the file's presence afterwards. If rejected, stop the cleanup attempt and retain the disposable fixture for user review. Do not test against existing user files. A rejection must be reported as such, not silently converted to a different deletion mechanism. CPU fixtures cover direct and nested host errors and successful stdout containing the same words; real Windows acceptance remains a separate gate.

`/v1/codex/diagnostics` exposes `policy_rejection_guidance_requests`, a count of generation requests whose latest tool results triggered policy-rejection recovery guidance (including applicable replay, excluding non-generating warmups). It is not a unique-denial count and does not expose command arguments, rule identifiers or effective host configuration. Run `python tests/custom/run.py error-recovery` for the CPU regression.
