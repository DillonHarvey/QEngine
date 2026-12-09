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


def response_limit(value, greeting=False):
    if value is not None:
        if type(value) is not int or value <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        return value
    default = _positive_env("QE_CODEX_DEFAULT_OUTPUT_TOKENS", 32768)
    return min(default, _positive_env("QE_CODEX_GREETING_OUTPUT_TOKENS", 1024)) if greeting else default


def reasoning_limit(effort, greeting=False):
    return 512 if greeting else {"low": 2048, "high": 8192, "medium": 8192,
                                 "xhigh": 16384, "max": 16384}.get(effort, 8192)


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
