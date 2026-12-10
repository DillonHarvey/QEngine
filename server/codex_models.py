"""Codex model catalog for the checkpoint actually served by QEngine.

Aliases select reasoning presets, never pretend another checkpoint is loaded.
The normal OpenAI models list remains available to other clients.
"""
import copy
import os

from codex_guard import CODEX_THINKING_LIMITS, CODEX_OUTPUT_LIMIT, CODEX_MAX_OUTPUT_LIMIT
from codex_reasoning import enabled as adaptive_enabled, effort_profiles_enabled

EFFORT_DESCRIPTIONS = {
    "none": "Thinking disabled; fastest direct answers.",
    "low": "Light reasoning for straightforward tasks.",
    "medium": "Balanced reasoning for ordinary coding tasks.",
    "high": "Deeper reasoning for complex tasks.",
    "xhigh": "Highest native reasoning effort for difficult tasks.",
    "max": "Maximum native reasoning effort.",
}
ADAPTIVE_DESCRIPTIONS = {
    "low": "Fast, focused reasoning and targeted verification.",
    "medium": "Balanced reasoning and practical verification.",
    "high": "Deeper root-cause, edge-case and regression analysis.",
    "xhigh": "Comprehensive architecture and integration analysis when needed.",
    "max": "Maximum depth when warranted and end-to-end validation.",
}
BASE_INSTRUCTIONS = (
    "You are a coding assistant running locally through QEngine in Codex. "
    "Follow the user's task and applicable repository instructions. Inspect the code before editing, "
    "use the provided tools for file and terminal operations, preserve unrelated changes, "
    "and verify changes with relevant tests. Report errors and limitations accurately. "
    "Match investigation to the task: use authoritative documentation or the actual configuration "
    "schema before guessing; reuse discovered facts and paths instead of repeatedly searching. "
    "Group independent reads when the available tools safely support it. Prefer native client "
    "tools and small targeted edits to temporary helper scripts when possible. "
    "Keep progress updates specific and brief; do not repeat generic investigation messages. "
    "Higher reasoning effort is a ceiling, not a requirement to exhaust the budget. "
    "Once the requested change is verified, give the result rather than continuing unrelated checks. "
    "If work remains, issue the next necessary tool call instead of ending on progress narration. "
    "If blocked, report the actual blocker and unfinished work. "
    "Codex owns subagent spawning, waiting, and resumption; use its declared tools, not a separate agent system. "
    "When delegated a task, work on the assigned files in small independently verifiable writes. "
    "Check each tool result, validate completed sections, and avoid one enormous tool payload or speculative rewrite. "
    "After interruption, inspect existing files and confirmed tool results, then continue from the last successful write. "
    "Return a concise handover naming changed files, checks, remaining work and blockers. "
    "As coordinator, use confirmed worker handovers and resume incomplete assigned work through Codex before duplicating it. "
    "If a worker repeatedly fails for the same reason, narrow or reassign only the unfinished part instead of restarting successful work."
)


CODEX_TOOL_MODES = {"direct", "code_mode", "code_mode_only"}


def model_catalog(model_name, rules, context_window, modalities=("text",), *, tool_mode=None):
    context = int(context_window)
    if context <= 0:
        raise ValueError("model context window must be positive")
    native = tuple(dict.fromkeys(e for e in rules.levels if e in EFFORT_DESCRIPTIONS and e != "none"))
    qwen = rules.name.startswith("qwen")
    adaptive = qwen and adaptive_enabled()
    instructions = (BASE_INSTRUCTIONS.replace(
        "Higher reasoning effort is a ceiling, not a requirement to exhaust the budget.",
        "Use adaptive next-action reasoning; think only as much as necessary, with no fixed effort-based thinking cap.")
        if adaptive else BASE_INSTRUCTIONS)
    # The catalog overrides Codex feature flags. Default Qwen to compact,
    # client-owned orchestration; retain an explicit compatibility escape hatch.
    if tool_mode is None:
        tool_mode = os.environ.get("QENGINE_CODEX_TOOL_MODE", "code_mode_only" if qwen else "direct")
    if tool_mode not in CODEX_TOOL_MODES:
        raise ValueError("QENGINE_CODEX_TOOL_MODE must be direct, code_mode or code_mode_only")
    code_mode = tool_mode != "direct"
    # Keep Codex's recognized effort values and old aliases wire-compatible.
    # Adaptive mode shares the native template default and soft policy;
    # the server adds the selected effort profile during rendering.
    # Max still selects the larger total output limit.
    levels = tuple(CODEX_THINKING_LIMITS) if qwen else native
    if not levels:
        levels = ("none",)
    default = "xhigh" if "xhigh" in levels else "high" if "high" in levels else levels[-1]
    # Keep reasonable room for output, instructions and the summarization prompt.
    compact = max(1, min(context * 8 // 10, context - min(8192, context // 5)))
    def describe(e):
        if not qwen:
            return EFFORT_DESCRIPTIONS[e]
        output = CODEX_MAX_OUTPUT_LIMIT if e == "max" else CODEX_OUTPUT_LIMIT
        if adaptive:
            if e == "none":
                return f"Thinking disabled; {output:,} total generation tokens (default)."
            profile = ADAPTIVE_DESCRIPTIONS[e] + " " if effort_profiles_enabled() else ""
            return f"{profile}Adaptive reasoning; no fixed thinking cap; {output:,} total generation tokens (default)."
        thinking = CODEX_THINKING_LIMITS[e]
        return f"Up to {thinking:,} thinking tokens; {output:,} total generation tokens (default limits). Reason only as needed."

    def entry(slug, name, options, effort, priority, description, *, visibility="list"):
        return {
            "slug": slug, "display_name": name, "description": description,
            "default_reasoning_level": effort,
            "supported_reasoning_levels": [{"effort": e, "description": describe(e)} for e in options],
            "shell_type": "shell_command", "visibility": visibility, "supported_in_api": True,
            "priority": priority, "availability_nux": None, "upgrade": None,
            "base_instructions": instructions,
            "model_messages": {"instructions_template": instructions},
            "supports_reasoning_summaries": True,
            "supports_reasoning_summary_parameter": True,
            "default_reasoning_summary": "none" if effort == "none" else "auto",
            "support_verbosity": False, "default_verbosity": None,
            "apply_patch_tool_type": "freeform", "web_search_tool_type": "text",
            "truncation_policy": {"mode": "tokens", "limit": min(16384, max(256, context // 16))},
            "supports_parallel_tool_calls": True, "supports_image_detail_original": False,
            "context_window": context, "max_context_window": context,
            "auto_compact_token_limit": compact, "effective_context_window_percent": 95,
            "experimental_supported_tools": [], "input_modalities": list(modalities),
            "supports_search_tool": code_mode, "supports_experimental_context": False,
            "supports_reasoning_effort_updates": False,  # effort is sent on each ordinary Responses request
            "tool_mode": tool_mode, "include_apps_usage_instructions": False,
            "additional_speed_tiers": [], "service_tiers": [],
        }
    models = [entry(model_name, model_name, levels, default, 0, "Loaded local checkpoint; selectable reasoning.")]
    aliases = {}
    if qwen:
        for i, effort in enumerate(levels, 1):
            slug = model_name + "-" + ("off" if effort == "none" else effort)
            aliases[slug] = effort
            # Codex already displays these efforts under the primary model.
            # Keep legacy slugs resolvable, but never list them as separate models.
            models.append(entry(slug, model_name + " / " + ("Off" if effort == "none" else effort.upper()),
                                (effort,), effort, i, ("Same loaded checkpoint; " + describe(effort)),
                                visibility="hide"))
    return {"models": models}, aliases


def route_model(body, aliases):
    """Fixed presets take precedence over stale client reasoning values.

    The flexible base model is unaffected. Return a copy, never mutate caller history.
    """
    name = body.get("model")
    if not isinstance(name, str) or name not in aliases:
        return body
    effort = aliases[name]
    result = dict(body)
    result["reasoning_effort"] = effort
    result["enable_thinking"] = effort != "none"
    result["chat_template_kwargs"] = dict(body.get("chat_template_kwargs") or {},
                                           reasoning_effort=effort, enable_thinking=effort != "none")
    if isinstance(body.get("reasoning"), dict):
        result["reasoning"] = dict(body["reasoning"], effort=effort, enabled=effort != "none")
    if isinstance(body.get("thinking"), dict):
        result["thinking"] = dict(body["thinking"], type="disabled" if effort == "none" else "enabled")
    return result


def openai_list(catalog, limits):
    return {"object": "list", "data": [
        dict(limits, id=m["slug"], object="model", owned_by="qengine",
             input_modalities=m["input_modalities"],
             supported_reasoning_levels=m["supported_reasoning_levels"],
             default_reasoning_level=m["default_reasoning_level"])
        for m in catalog["models"]
    ]}


def merge_replica_catalogs(catalogs):
    """Only advertise entries all responding replicas serve, using their smallest window."""
    if not catalogs:
        raise ValueError("no replica catalog")
    by_slug = [{m["slug"]: m for m in c["models"]} for c in catalogs]
    models = []
    for item in catalogs[0]["models"]:
        slug = item["slug"]
        if not all(slug in m for m in by_slug):
            continue
        other = [m[slug] for m in by_slug]
        new = copy.deepcopy(item)
        # Never re-expose a hidden compatibility alias during a mixed-version rollout.
        if any(m.get("visibility") == "none" for m in other):
            new["visibility"] = "none"
        elif any(m.get("visibility") == "hide" for m in other):
            new["visibility"] = "hide"
        for field in ("context_window", "max_context_window", "auto_compact_token_limit"):
            new[field] = min(m[field] for m in other)
        new["input_modalities"] = [m for m in item["input_modalities"]
                                   if all(m in x["input_modalities"] for x in other)]
        new["supported_reasoning_levels"] = [level for level in item["supported_reasoning_levels"]
                                             if all(any(level["effort"] == l["effort"] for l in x["supported_reasoning_levels"]) for x in other)]
        if any(m.get("tool_mode", "direct") != item.get("tool_mode", "direct") for m in other):
            raise ValueError("replica Codex tool modes differ; configure the same QENGINE_CODEX_TOOL_MODE")
        new["supports_search_tool"] = all(m.get("supports_search_tool", False) for m in other)
        options = [l["effort"] for l in new["supported_reasoning_levels"]]
        if new["default_reasoning_level"] not in options:
            if not options:
                continue
            new["default_reasoning_level"] = options[-1]
        models.append(new)
    if not models:
        raise ValueError("replicas have no common models")
    result = {"models": models}
    for field in ("supports_websockets", "supports_prefill_only"):
        if any(field in c for c in catalogs):
            result[field] = all(c.get(field) is True for c in catalogs)
    return result
