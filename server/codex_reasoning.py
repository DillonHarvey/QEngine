"""Adaptive, request-local reasoning for Qwen Codex responses."""
import os
import re

from codex_guard import preset_effort, reasoning_limit

# Initial targets, not measured optima or minimums.
TARGETS = {
    "list_files": (0, 128),
    "read_file": (0, 256),
    "process_status": (0, 256),
    "simple_edit": (256, 1024),
    "test_results": (512, 2048),
    "module": (2048, 8192),
    "debugging": (4096, 16384),
    "architecture": (16384, 65536),
}
FAST_ACTIONS = frozenset(("list_files", "read_file", "process_status"))
_LABELS = ("list files", "read a known file", "check a process",
           "straightforward edit", "interpret tests", "implement a module",
           "complex debugging", "architecture or difficult reasoning")
POLICY = (
    "Adaptive reasoning is the only ordinary thinking allocation policy. "
    "There is no separate fixed effort-based thinking-token ceiling. "
    "Assess the complexity of the NEXT action, not the entire project. "
    "Suggested thinking-token ranges: "
    + "; ".join(f"{label} {lo}-{hi}" for label, (lo, hi) in zip(_LABELS, TARGETS.values()))
    + ". These are soft targets, never minimums or hard ceilings. "
    "Stop when the next correct action is clear; exceed a suggested range "
    "when genuinely necessary. Respect the request's total generation and "
    "context capacity, and any explicit client thinking limit. "
    "For an obvious authorized action, stop thinking and call the declared "
    "tool immediately. Reuse confirmed facts and paths. After each tool result "
    "reassess the next action; if evidence is missing, ambiguous, conflicting, "
    "or a test/tool failed, think longer as needed. Do not skip verification, "
    "permissions or safety checks to save tokens. The ranges govern thinking, "
    "not the size of source code, patches, tool arguments or the final answer."
)


def enabled():
    return os.environ.get("QE_CODEX_ADAPTIVE_REASONING", "1") != "0"



# These profiles guide depth and verification, never allocate a fixed token budget.
# Keep the common policy first so a change of effort only invalidates the suffix.
EFFORT_PROFILES = {
    "none": (
        "Reasoning effort profile: none. Thinking is disabled. Execute instructions directly. "
        "Use the necessary tools, inspect relevant evidence, make the requested change and "
        "perform essential verification. Do not add extended deliberation or progress narration."
    ),
    "low": (
        "Reasoning effort profile: low. Prioritise speed and efficiency. Choose the simplest "
        "correct approach, use targeted reads and edits, and perform focused verification. "
        "Avoid speculative exploration; investigate further when evidence or a failure warrants it."
    ),
    "medium": (
        "Reasoning effort profile: medium. Balance speed, accuracy and reasoning depth. "
        "Inspect relevant dependencies, compare practical alternatives when useful, and verify "
        "the implementation against the requirements and likely regressions."
    ),
    "high": (
        "Reasoning effort profile: high. For complex work, investigate root causes, dependencies, "
        "edge cases and potential regressions before committing to a solution. Validate assumptions "
        "with evidence and use relevant tests to verify the chosen implementation."
    ),
    "xhigh": (
        "Reasoning effort profile: xhigh. For difficult work, reason comprehensively across "
        "architecture, interacting components, competing approaches, failure scenarios and "
        "integration requirements. Verify the complete requested scope; act immediately when "
        "the next step is obvious."
    ),
    "max": (
        "Reasoning effort profile: max. Apply the deepest reasoning when warranted. Resolve "
        "material uncertainty using evidence, challenge consequential assumptions, investigate "
        "systemic causes and evaluate alternatives and failure modes. Validate correctness "
        "end to end, including important negative cases, until the requested scope is complete. "
        "Do not redo verified work or prolong an obvious action."
    ),
}
_PROFILE_BLOCKS = tuple(POLICY + "\n\n" + profile for profile in EFFORT_PROFILES.values())


def effort_profiles_enabled():
    """Independent A/B or rollback switch; never changes adaptive token limits."""
    return os.environ.get("QE_CODEX_EFFORT_PROFILES", "1") != "0"


def policy_text(effort=None, *, thinking=True):
    if not effort_profiles_enabled():
        return POLICY
    effective = preset_effort(effort) if thinking else "none"
    return POLICY + "\n\n" + EFFORT_PROFILES[effective]


def policy_messages(messages, effort=None, *, thinking=True):
    """Render-only system policy, stable for the same effective effort.

    Use the original Codex effort before native template aliases collapse it.
    Never mutate canonical history. Re-rendering replaces an existing exact
    policy block rather than accumulating profiles or conflicting instructions.
    """
    policy = policy_text(effort, thinking=thinking)
    out = list(messages)
    if out and out[0].get("role") == "system":
        first = dict(out[0])
        content = first.get("content")
        if isinstance(content, str):
            previous = next((block for block in _PROFILE_BLOCKS if block in content), None)
            if previous is None and POLICY in content:
                previous = POLICY
            first["content"] = (content.replace(previous, policy, 1) if previous is not None
                                else content + "\n\n" + policy)
            out[0] = first
            return out
        if isinstance(content, list):
            parts = list(content)
            for i, part in enumerate(parts):
                if (isinstance(part, dict) and part.get("type") == "text"
                        and part.get("text") in (POLICY, *_PROFILE_BLOCKS)):
                    parts[i] = dict(part, text=policy)
                    break
            else:
                parts.append({"type": "text", "text": policy})
            first["content"] = parts
            out[0] = first
            return out
    return [{"role": "system", "content": policy}, *out]


# Strict complete matches only: never classify arbitrary files, tool results,
# mixed intent, or a previous tool as the next action.
_PATH = r"(?:[A-Za-z]:[\\/])?[\w./\\-]+"
_FILE = r"(?:[A-Za-z]:[\\/])?[\w./\\-]*[\w-]+\.[\w.-]+"
_PATTERNS = (
    ("list_files", re.compile(r"(?:please )?(?:list|show) (?:the )?(?:files|directory contents)(?: in (?:the current directory|" + _PATH + r"))?[?]?", re.I)),
    ("read_file", re.compile(r"(?:please )?(?:read|show) (?:the )?(?:file )?" + _FILE + r"[?]?", re.I)),
    ("process_status", re.compile(r"(?:please )?(?:check (?:whether|if)|is) (?:the process )?[\w.-]+ (?:is )?running[?]?", re.I)),
)


def standalone_action(messages):
    """Classify only a standalone user request; continuations use soft policy."""
    user = None
    for msg in messages:
        role = msg.get("role")
        if role in ("system", "developer") and user is None:
            continue
        if role != "user" or user is not None:
            return None
        user = msg.get("content")
        if not isinstance(user, str):
            return None
    if user is None or len(user) > 256 or "\n" in user or "\r" in user:
        return None
    for action, pattern in _PATTERNS:
        if pattern.fullmatch(user.strip()):
            return action
    return None


def selected_budget(effort, greeting, budget, source, thinking, *, adaptive=False):
    """Adaptive mode bypasses every fixed server/effort thinking cap.

    Explicit client limits (including remaining retry limits) still apply.
    None/off stays disabled. The legacy cap is available only with the
    explicit adaptive opt-out, for rollback and comparison.
    """
    if not thinking or reasoning_limit(effort) == 0:
        return None, "disabled"
    if adaptive:
        if source == "request":
            return budget, source
        # Defaults, effort maps and legacy preset limits are not client limits.
        # A negative explicit request budget also means no separate cap.
        return None, "adaptive"
    ceiling = reasoning_limit(effort)
    if budget is None:
        return reasoning_limit(effort, greeting), "codex_default"
    if budget > ceiling:
        return ceiling, "codex_ceiling"
    return budget, source


def first_attempt_budget(action, budget, source, *, attempt, tools, choice,
                         guarded, can_force, explicit=False):
    """Return a temporary fast-path threshold, source, and action label.

    This threshold is not a request-wide ceiling. Validation retries are
    allowed the remaining total generation capacity, not a preset budget.
    Only the unbounded adaptive path can be tightened here.
    """
    if (action not in FAST_ACTIONS or source != "adaptive" or budget is not None
            or explicit or attempt != 0 or not tools or choice not in (None, "auto")
            or guarded or not can_force):
        return budget, source, None
    return TARGETS[action][1], "adaptive_fast", action
