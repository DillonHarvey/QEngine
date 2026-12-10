"""Bounded Codex progress handling, independent of model inference."""
import os
import re

MAX_CHARS = 512
_PREFIX = ("i need to", "i have to", "i should", "i will", "i'll", "let me",
           "we need to", "we should", "we will", "we'll", "let's")
_ACTION = ("investigate this further", "investigate further", "investigate this",
           "investigate the issue", "look into this further", "look into this",
           "look into the issue", "look at this more closely", "check the details",
           "check this further", "check this", "check further",
           "examine this further", "review the details")
_PHRASES = frozenset({a + " " + b for a in _PREFIX for b in _ACTION}
                     | {"investigating", "investigating further", "checking the details",
                        "looking into this", "looking into this further", "checking further"})
_PREFIXES = frozenset(p[:i] for p in _PHRASES for i in range(len(p) + 1))
_END = re.compile(r"[.!…]+")
_LITERAL = re.compile(r"\b(?:verbatim|word for word|transcribe|"
                      r"(?:say|repeat|output|return|print|echo|quote)\s+(?:exactly|only))\b", re.I)
_QUOTE = re.compile(r"\b(?:say|repeat|echo|output|return|print|quote|translate|write)\b", re.I)
POLICY = (
    "For Codex tool work, perform the next necessary authorized action directly "
    "when it is clear. Do not announce a vague intention to investigate or check "
    "again. Use commentary only for a concrete new finding, meaningful milestone, "
    "specific next action or blocker. A progress update is not a final answer. "
    "If work remains, continue with the necessary declared tool; if completed or "
    "blocked, report the verified result or the specific blocker. Preserve useful "
    "partial answers, necessary polling, verification and explicit user output requirements."
)


def enabled():
    return (os.environ.get("QE_CODEX_COMMENTARY_GUARD", "1") != "0"
            and os.environ.get("QE_CODEX_PROGRESS_GUIDANCE", "1") != "0")


def plain_text(value, limit=MAX_CHARS):
    """Read only bounded, unannotated text, never flatten media or metadata."""
    if isinstance(value, str):
        return value if len(value) <= limit else None
    if not isinstance(value, list) or not value or len(value) > 16:
        return None
    parts, size = [], 0
    for part in value:
        if (not isinstance(part, dict) or part.get("type") not in
                ("text", "input_text", "output_text")
                or not isinstance(part.get("text"), str)
                or part.get("annotations") or set(part) - {"type", "text", "annotations"}):
            return None
        size += len(part["text"])
        if size > limit:
            return None
        parts.append(part["text"])
    return "".join(parts)


def _normalized(text):
    return " ".join(text.casefold().replace("\u2019", "'").replace("\u2018", "'").split())


def _clauses(value):
    text = plain_text(value)
    if text is None:
        return None
    text = _normalized(text)
    return [part.strip() for part in _END.split(text)] if text else None


def is_generic(value):
    """Only whole generic announcements, not substrings of useful answers."""
    clauses = _clauses(value)
    if not clauses:
        return False
    if clauses[-1] == "":
        clauses.pop()
    return bool(clauses) and all(part in _PHRASES for part in clauses)


def candidate(value):
    """A bounded prefix that could still be a complete generic announcement."""
    clauses = _clauses(value)
    if not clauses:
        return False
    return all(part in _PHRASES for part in clauses[:-1]) and clauses[-1] in _PREFIXES


def literal_requested(messages):
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        text = plain_text(message.get("content"), 8192)
        if text is None:
            return False
        value = _normalized(text)
        return (bool(_LITERAL.search(value))
                or bool(_QUOTE.search(value) and
                        any(len(p) > 12 and p in value for p in _PHRASES)))
    return False


def active(translated):
    """Enforce only tool-enabled Responses work, not ordinary chat or quotes."""
    return (enabled() and bool(translated.get("tools"))
            and translated.get("tool_choice") != "none"
            and not literal_requested(translated.get("messages") or []))


def suppress(value, calls, phase, finish, guard):
    return (guard and phase not in ("partial_answer", "final_answer")
            and is_generic(value) and (bool(calls) or finish in ("length", "content_filter")))


def prune_replay(messages):
    """Omit only paired generic preambles from the model-facing copy.

    Do not modify original history, reasoning, calls, arguments, result messages
    or final/partial answers. A separate legacy caption must be directly
    adjacent to an assistant call and have no reasoning or extra metadata.
    """
    out, count, chars = [], 0, 0
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            if (out and out[-1].get("role") == "assistant"
                    and out[-1].get("phase") in (None, "commentary")
                    and not out[-1].get("tool_calls")
                    and not out[-1].get("reasoning_content")
                    and set(out[-1]) <= {"role", "content", "phase", "reasoning_content", "tool_calls"}
                    and is_generic(out[-1].get("content"))):
                chars += len(plain_text(out.pop()["content"]))
                count += 1
            if (message.get("phase") in (None, "commentary")
                    and is_generic(message.get("content"))):
                chars += len(plain_text(message["content"]))
                count += 1
                message = dict(message, content=None)
                message.pop("phase", None)
        out.append(message)
    return out, count, chars


def policy_messages(messages):
    """Stable prompt prefix shared by prefill, inference and continuation."""
    out = list(messages)
    if out and out[0].get("role") == "system":
        first = dict(out[0])
        content = first.get("content")
        if isinstance(content, str):
            if POLICY not in content:
                first["content"] = content + "\n\n" + POLICY
            out[0] = first
            return out
        if isinstance(content, list):
            if not any(isinstance(p, dict) and p.get("text") == POLICY for p in content):
                first["content"] = [*content, {"type": "text", "text": POLICY}]
            out[0] = first
            return out
    return [{"role": "system", "content": POLICY}, *out]
