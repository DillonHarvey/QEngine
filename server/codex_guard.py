"""Finite Codex turn budgets and bounded lexical repetition detection."""
import os
import re
from collections import Counter

_GREETING = re.compile(r"(?:hey|hi|hello|hiya|g'day|good morning|good afternoon|good evening)[.!? ]*", re.I)
_WORD = re.compile(r"[a-z0-9]+", re.I)


def simple_greeting(messages):
    if not messages or any(m.get("role") not in ("system", "developer", "user") for m in messages):
        return False
    m = messages[-1]
    if m.get("role") != "user":
        return False
    content = m.get("content")
    if isinstance(content, list):
        if not content or any(not isinstance(p, dict) or p.get("type") not in ("text", "input_text")
                              or not isinstance(p.get("text"), str) for p in content):
            return False
        content = "\n".join(p["text"] for p in content)
    return isinstance(content, str) and bool(_GREETING.fullmatch(content.strip()))


def _positive_env(name, default):
    try:
        n = int(os.getenv(name, str(default)))
        return n if n > 0 else default
    except ValueError:
        return default


# Codex presets use binary k (1024 tokens). max_output_tokens includes both
# reasoning and answer/tool-call tokens, matching the Responses API.
CODEX_THINKING_LIMITS = {
    "none": 0, "low": 4 * 1024, "medium": 8 * 1024,
    "high": 16 * 1024, "xhigh": 32 * 1024, "max": 64 * 1024,
}
CODEX_OUTPUT_LIMIT = 128 * 1024
CODEX_MAX_OUTPUT_LIMIT = 256 * 1024


def preset_effort(effort):
    """Resolve client spelling without collapsing distinct Codex budget tiers."""
    if not isinstance(effort, str):
        return "medium"
    effort = effort.strip().lower()
    effort = {"off": "none", "minimal": "low"}.get(effort, effort)
    return effort if effort in CODEX_THINKING_LIMITS else "medium"


def response_limit(value, greeting=False, *, effort=None):
    if value is not None:
        if type(value) is not int or value <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        return value
    if preset_effort(effort) == "max":
        default = _positive_env("QE_CODEX_MAX_OUTPUT_TOKENS", CODEX_MAX_OUTPUT_LIMIT)
    else:
        default = _positive_env("QE_CODEX_DEFAULT_OUTPUT_TOKENS", CODEX_OUTPUT_LIMIT)
    # Keep the existing short fresh-greeting guard. It is not an ordinary task.
    return min(default, _positive_env("QE_CODEX_GREETING_OUTPUT_TOKENS", 1024)) if greeting else default


def reasoning_limit(effort, greeting=False):
    limit = CODEX_THINKING_LIMITS[preset_effort(effort)]
    return min(limit, 512) if greeting else limit


def retry_remaining(remaining, usage):
    used = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return max(0, remaining - used) if type(used) is int and used >= 0 else 0


def prose_loop(text, *, reasoning=False):
    """Lexical proxy, not a semantic classifier. Require multiple recurring
    phrases across four separate windows; do not inspect code/tool payloads."""
    if "```" in text or "<tool_call>" in text or "<function=" in text:
        return False
    words = _WORD.findall(text.lower())
    if len(words) < 1200:
        return False
    words = words[-1200:]
    grams = [tuple(words[i:i+3]) for i in range(len(words)-2)]
    counts = Counter(grams)
    windows = [set(tuple(words[i:i+3]) for i in range(start, start+298))
               for start in range(0, 1200, 300)]
    anchor = max((counts[g] for g in set.intersection(*windows)), default=0)
    repeated = sum(n-1 for n in counts.values()) / len(grams)
    distinct = sum(n >= 3 for n in counts.values())
    if reasoning:
        return anchor >= 12 and repeated >= .06 and distinct >= 10
    return anchor >= 16 and repeated >= .09 and distinct >= 16
