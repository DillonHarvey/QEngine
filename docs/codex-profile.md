# Codex local Qwen profile

The Codex branch serves a normal OpenAI model list at `GET /v1/models` and a Codex model catalog at `GET /v1/codex/models`. Requests to `/v1/models?client_version=...` also return the Codex catalog. The catalog uses the loaded engine's fitted per-sequence context window, not its aggregate KV capacity. Replica mode uses the smallest context of the responding replicas.

For a loaded Qwen4 checkpoint the base slug supports none, low, high and xhigh; Qwen3.8 templates use none, low, medium and xhigh. The catalog exposes a flexible base model plus fixed-effort aliases of that same checkpoint. These aliases do not load separate model weights. The flexible model defaults to xhigh when supported. Fixed aliases override stale reasoning values in a request. Unknown Responses model IDs return model_not_found.

With the engine already serving localhost:8080, run:

```sh
python server/codex_profile.py
codex --profile qwen
```

Use `/model` in Codex to choose the base model and its reasoning level or a fixed preset. Restart Codex after a checkpoint or context change. The helper reads the live catalog, writes `qwen.models.json` and `qwen.config.toml` in CODEX_HOME (default ~/.codex), and sets reasoning xhigh when available, automatic summaries, actual context, and a conservative auto-compaction threshold (80 percent of the context). It leaves unrelated settings intact, backs up changed configuration files, and migrates only the obsolete inline qwen profile. It does not change credentials, sandbox, or approval policy. Hosted web search and Responses WebSockets are disabled for this local provider. A fresh Codex installation must support named profile files (0.134 or newer).

To supervise server startup and refresh the profile when the fitted context is known:

```sh
python server/codex_profile.py --launch -- --model /path/to/checkpoint --port 8080 --max-ctx 1M --reasoning-effort xhigh
```

The launcher uses this mode and waits for the local catalog. It refuses an occupied API port rather than configuring against the wrong instance.

The configured context is the actual served per-agent maximum. A requested 1M window may be smaller on the host. No catalog entry claims to switch to an unloaded checkpoint: select another checkpoint and restart the server to change weights. These changes do not replace the need for native CUDA and real Codex integration testing.
