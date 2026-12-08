# Codex tool compatibility

QEngine translates Codex Responses requests into its model-native chat path. Codex remains the execution host for local commands, custom tools, MCP servers and client tool discovery; QEngine never launches those tools itself.

- Namespaces map to stable model-visible aliases; response items restore the exact original namespace/name and call ID.
- Client tool discovery and additional tool declarations are accepted on replay and persisted with the response history. Structured text and inline image tool results are preserved, subject to model modality support.
- Custom freeform input stays text, including newlines. Parallel calls retain separate identities; when parallel calls are disabled only one generated call is exposed.
- Missing IDs are recovered only from unambiguous request-local history. Named unmatched client results are historical data, not tool calls for another agent.
- The adapter handles split UTF-8 SSE frames, tool arguments, terminal events and stored response replay.
- Hosted web/image generation, remote Responses API MCP execution and unsupported audio/opaque media require separate capabilities; they are not emulated by executing local commands.

CPU regressions: `python tests/test_codex_adapter.py -v`, `python tests/test_codex_tool_protocol.py -v`, and `python tests/test_codex_models.py -v`. The Codex CPU workflow runs these on Windows and Linux. A live Codex CLI session with a real MCP server is still required to verify end-to-end execution and model behavior.
