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


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_PROGRESS_NOTE = (
    "QEngine workflow guidance: several recent tool turns have repeated the same "
    "progress narration. Use the evidence already obtained. Do not repeat generic "
    "updates or investigate another variant of a resolved question. Choose a "
    "materially different action only if a specific uncertainty remains; use "
    "the actual returned paths and authoritative schemas. If the requested "
    "change is ready, make the targeted edit, verify it, and report the result. "
    "If the task genuinely needs more work, continue with that work. "
    "Follow the user's requirements and repository instructions."
)


def _progress_signature(content):
    from codex_commentary import is_generic
    if is_generic(content):
        return ("__generic_progress__",)
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") in ("text", "output_text")
                   and isinstance(p.get("text"), str) for p in content):
            return None
        content = "".join(p["text"] for p in content)
    if not isinstance(content, str) or not content.strip() or len(content) > 2000:
        return None
    if any(marker in content for marker in (chr(96), "<tool_call>", "<function=")):
        return None
    prefix = " ".join(_SENTENCE_END.split(content.strip(), maxsplit=2)[:2])
    words = _WORD.findall(prefix.lower())
    if not 6 <= len(words) <= 40:
        return None
    return tuple(words)


def repeated_progress_count(messages):
    """Soft, request-local correction for repeated tool preambles.

    Exact command/result loop detection misses repeated narration attached to
    different calls. Compare only short assistant preambles, within a bounded
    window of the current task, never tool payloads or final-answer text.
    This is advisory: no calls are blocked, no output/history is rewritten,
    and no extra inference or global session state is required.
    """
    if os.environ.get("QE_CODEX_PROGRESS_GUIDANCE", "1") == "0":
        return None
    if not messages or messages[-1].get("role") != "tool":
        return None
    signatures = []
    recent = messages[-32:]
    for i in range(len(recent) - 2, -1, -1):
        m = recent[i]
        if m.get("role") == "user":
            break
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        # Older clients replay preambles as a separate unphased assistant item.
        content = m.get("content")
        if not content and i and recent[i-1].get("role") == "assistant":
            previous = recent[i-1]
            if not previous.get("tool_calls") and previous.get("phase") in (None, "commentary"):
                content = previous.get("content")
        signature = None
        if m.get("phase") not in ("final_answer", "partial_answer"):
            signature = (("__generic_progress__",) if m.get("_qe_codex_generic_commentary") is True
                         else _progress_signature(content))
        signatures.append(signature)
        if len(signatures) == 8:
            break
    if not signatures or signatures[0] is None:
        return None
    count = signatures.count(signatures[0])
    # Issue guidance at three and six matches in the bounded window rather
    # than adding a correction after every tool call.
    return count if count in (3, 6) else None


def repeated_progress_note(messages):
    """Legacy advisory text, retained for callers and the rollback path."""
    return _PROGRESS_NOTE if repeated_progress_count(messages) else None

