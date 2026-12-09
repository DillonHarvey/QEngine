# Codex tool compatibility

QEngine translates Codex Responses requests into its model-native chat path. Codex remains the execution host for local commands, custom tools, MCP servers and client tool discovery; QEngine never launches those tools itself.

- Namespaces map to stable model-visible aliases; response items restore the exact original namespace/name and call ID.
- Client tool discovery and additional tool declarations are accepted on replay and persisted with the response history. Structured text and inline image tool results are preserved, subject to model modality support.
- Custom freeform input stays text, including newlines. Parallel calls retain separate identities; when parallel calls are disabled only one generated call is exposed.
- Missing IDs are recovered only from unambiguous request-local history. Named unmatched client results are historical data, not tool calls for another agent.
- The adapter handles split UTF-8 SSE frames, tool arguments, terminal events and stored response replay.
- Hosted web/image generation, remote Responses API MCP execution and unsupported audio/opaque media require separate capabilities; they are not emulated by executing local commands.

CPU regressions: `python tests/test_codex_adapter.py -v`, `python tests/test_codex_tool_protocol.py -v`, and `python tests/test_codex_models.py -v`. The Codex CPU workflow runs these on Windows and Linux. A live Codex CLI session with a real MCP server is still required to verify end-to-end execution and model behavior.

## Code Mode transport

Qwen defaults to `code_mode_only` and advertises client tool search. Codex's freeform exec declaration becomes a Qwen function with a single `input` string. QEngine returns that string as the original `custom_tool_call` with namespace and call ID; Codex executes it in its own host and sends `custom_tool_call_output`. Namespaced wait calls remain ordinary functions. QEngine never executes the JavaScript or changes Codex permissions.

Discovered direct-tool schemas remain in the request-local registry and replay metadata, but the translated search result lists identities/aliases instead of repeating the full schemas in a second visible message. No registered tools are removed. The context trace reports serialized tool counts/bytes separately from token usage; the CPU regression exercises exec streaming, multiline input and replay with the compact tool surface.
