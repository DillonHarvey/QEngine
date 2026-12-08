# Codex compatibility

All Codex-specific wire translation lives here. The HTTP server in
`server/app.py` remains the transport and inference entry point; the
`server/responses_api.py` shim preserves existing imports.

- Named standalone `function_call_output` items without a call ID (including
  `agent.goal_objective`) become labelled external user-role context, not fake
  model calls or privileged instructions. Real paired outputs retain call IDs;
  malformed numeric/empty IDs are rejected.
- Flat functions and function/custom members of namespaces become model-side
  functions. A namespaced alias is `namespace__name`; collisions are rejected.
  Output items restore the original wire name and namespace.
- Custom/freeform tools use a single string `input` parameter internally.
  Their raw text is restored in `custom_tool_call` items and corresponding SSE
  events. A supplied grammar is included in the tool description; it is not
  independently enforced by QEngine. Codex remains responsible for execution,
  permissions, validation and goal state.
- The mapping is request-local, replay is stateless, and no goal text is logged.
  Existing hosted-tool rejections and previous_response_id restrictions remain.

Regression: `python -m unittest discover -s tests -p 'test_*codex*.py' -v`
and `python -m unittest discover -s tests -p test_responses_api.py -v`.

Upstream example: https://github.com/openai/codex/issues/62665
