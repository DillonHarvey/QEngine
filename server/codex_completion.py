"""Response completion checks shared by streaming and non-streaming Codex requests."""
import os


class TurnError(ValueError):
    def __init__(self, code, message, retry=False):
        super().__init__(message)
        self.code, self.retry = code, retry


def retries(code_mode=False):
    default = 2 if code_mode else 1
    try:
        return max(0, min(3, int(os.environ.get("QE_CODEX_EMPTY_RETRIES", str(default)))))
    except ValueError:
        return default


def validate_turn(text, calls, finish, translated, malformed=False):
    """A reasoning item is not a final answer. A tool batch must be dispatchable in full."""
    if finish not in ("stop", "tool_calls", "length", "content_filter"):
        raise TurnError("invalid_model_finish", "QEngine generation ended without a recognized finish reason.")
    if finish in ("length", "content_filter"):
        return  # the adapter reports an incomplete response; no partial tools are dispatched
    if malformed:
        reason = malformed if isinstance(malformed, str) else "The tool envelope could not be parsed."
        raise TurnError("invalid_model_tool_call", reason, True)
    if translated.get("parallel_tool_calls") is False and len(calls) > 1:
        raise TurnError("invalid_model_tool_call", "Only one call is allowed per turn.", True)
    names = {t["function"]["name"] for t in translated.get("tools", [])}
    choice = translated.get("tool_choice")
    ids = set()
    for call in calls:
        try:
            cid, f = call["id"], call["function"]
            if not isinstance(cid, str) or not cid.strip() or cid in ids:
                raise ValueError("missing or duplicate call ID")
            ids.add(cid)
            if f["name"] not in names:
                raise ValueError("The generated tool is unavailable.")
            if choice == "none":
                raise ValueError("No tool calls are allowed for this turn.")
            if isinstance(choice, dict) and f["name"] != choice["function"]["name"]:
                raise ValueError("The call must use the selected tool.")
        except (KeyError, ValueError, TypeError, AttributeError) as ex:
            reason = str(ex) if type(ex) is ValueError else "Malformed tool envelope."
            raise TurnError("invalid_model_tool_call", reason, True) from ex
    if not calls and (finish == "tool_calls" or choice == "required" or isinstance(choice, dict)):
        raise TurnError("invalid_model_tool_call", "QEngine finished without the requested tool call.", True)
    if not calls and not (isinstance(text, str) and text.strip()):
        raise TurnError("empty_model_response", "QEngine stopped without an assistant answer or executable tool call (reasoning alone is not completion).", True)


def accumulate_usage(first, current, spent):
    """Count failed attempts' generated tokens, keeping the original prompt accounting."""
    if first is None:
        return dict(current)
    out = dict(current)
    for k in ("prompt_tokens", "prompt_tokens_details"):
        if k in first:
            out[k] = first[k]
    out["completion_tokens"] = current.get("completion_tokens", 0) + spent.get("completion_tokens", 0)
    out["total_tokens"] = out.get("prompt_tokens", 0) + out["completion_tokens"]
    if current.get("completion_tokens_details") or spent.get("completion_tokens_details"):
        details = dict(current.get("completion_tokens_details") or {})
        details["reasoning_tokens"] = details.get("reasoning_tokens", 0) + (spent.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        out["completion_tokens_details"] = details
    return out


def checked_usage(value):
    """Validate backend token accounting before it reaches terminal events."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TurnError("invalid_model_usage", "QEngine returned invalid token usage.")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "qe_tool_tokens"):
        if key in value and (type(value[key]) is not int or value[key] < 0):
            raise TurnError("invalid_model_usage", "QEngine returned invalid token usage.")
    for key, field in (("prompt_tokens_details", "cached_tokens"),
                       ("completion_tokens_details", "reasoning_tokens")):
        details = value.get(key)
        if details is not None and (not isinstance(details, dict) or
                field in details and (type(details[field]) is not int or details[field] < 0)):
            raise TurnError("invalid_model_usage", "QEngine returned invalid token details.")
    return value


def checked_result(result):
    """The Responses adapter supports one assistant choice, not arbitrary chat JSON."""
    if not isinstance(result, dict):
        raise TurnError("invalid_model_response", "QEngine returned an invalid generation response.")
    choices = result.get("choices")
    if (not isinstance(choices, list) or len(choices) != 1 or
            not isinstance(choices[0], dict)):
        raise TurnError("invalid_model_response", "QEngine did not return one assistant choice.")
    choice = choices[0]
    msg = choice.get("message")
    if (not isinstance(msg, dict) or msg.get("role", "assistant") != "assistant"
            or msg.get("content") is not None and not isinstance(msg["content"], str)
            or msg.get("reasoning_content") is not None and not isinstance(msg["reasoning_content"], str)
            or msg.get("tool_calls") is not None and not isinstance(msg["tool_calls"], list)):
        raise TurnError("invalid_model_response", "QEngine returned a malformed assistant message.")
    return choice, checked_usage(result.get("usage"))


MESSAGE_PHASES = frozenset(("commentary", "partial_answer", "final_answer"))
NONFINAL_PHASES = frozenset(("commentary", "partial_answer"))


def checked_phase(value):
    if value is not None and (not isinstance(value, str) or value not in MESSAGE_PHASES):
        raise TurnError("invalid_model_phase", "QEngine returned an unsupported assistant message phase.")
    return value


# A narrow legacy fallback, not a classifier of arbitrary prose. Require
# a prior occurrence of the same generic narration attached to a tool call
# in the current task; otherwise the unphased provider remains authoritative.
_LEGACY_PROGRESS = (
    "i need to investigate this further. let me check the details.",
    "i need to investigate this further.",
    "let me check the details.",
)


def legacy_progress_prefixes(translated):
    if os.environ.get("QE_CODEX_PROGRESS_GUIDANCE", "1") == "0":
        return ()
    messages = translated.get("messages") or []
    if (not messages or messages[-1].get("role") != "tool"
            or not translated.get("tools") or translated.get("tool_choice") not in (None, "auto")):
        return ()
    found = set()
    for m in reversed(messages[-32:]):
        if m.get("role") == "user":
            break
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        if m.get("phase") in ("partial_answer", "final_answer"):
            continue
        text = m.get("content")
        if isinstance(text, list):
            parts = text[:8]
            if not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in parts):
                continue
            text = "".join(p["text"][:256] for p in parts)
        if isinstance(text, str):
            text = " ".join(text[:256].casefold().split())
            found.update(prefix for prefix in _LEGACY_PROGRESS if text.startswith(prefix))
    return tuple(sorted(found))


def progress_candidate(text, prefixes):
    # This runs on streamed text. Never normalize a growing full answer.
    if not prefixes or len(text) > 256:
        return False
    value = " ".join(text.casefold().split())
    return bool(value) and any(prefix.startswith(value) for prefix in prefixes)


def resolve_message_phase(text, calls, finish, explicit=None, progress_prefixes=()):
    """Preserve known phases; never treat explicit nonterminal text as completion."""
    explicit = checked_phase(explicit)
    if finish in ("length", "content_filter"):
        return explicit if explicit in NONFINAL_PHASES else None
    if calls:
        if explicit == "final_answer":
            raise TurnError("conflicting_model_phase", "QEngine declared a final answer while requesting additional tools.", True)
        return explicit or "commentary"
    if explicit in NONFINAL_PHASES or (explicit is None and isinstance(text, str)
            and progress_prefixes and len(text) <= 256
            and " ".join(text.casefold().split()) in progress_prefixes):
        raise TurnError("nonterminal_model_response",
                        "QEngine stopped after nonterminal progress text without an executable continuation.", True)
    return explicit or "final_answer"


def response_usage(value):
    """Translate verified chat usage into the Responses API shape."""
    prompt = value.get("prompt_tokens", 0)
    generated = value.get("completion_tokens", 0)
    return {"input_tokens": prompt, "output_tokens": generated,
            "total_tokens": prompt + generated,
            "input_tokens_details": {"cached_tokens": 0, **(value.get("prompt_tokens_details") or {})},
            "output_tokens_details": {"reasoning_tokens": 0, **(value.get("completion_tokens_details") or {})}}


def validate_call_envelopes(calls):
    """Reject malformed model batches before Code Mode translation or dispatch."""
    if not isinstance(calls, list):
        raise TurnError("invalid_model_tool_call", "Malformed tool batch.", True)
    for call in calls:
        if (not isinstance(call, dict) or call.get("type", "function") != "function"
                or not isinstance(call.get("id"), str) or not call["id"].strip()
                or not isinstance(call.get("function"), dict)):
            raise TurnError("invalid_model_tool_call", "Malformed tool envelope.", True)
        function = call["function"]
        if (not isinstance(function.get("name"), str) or not function["name"].strip()
                or not isinstance(function.get("arguments"), str)):
            raise TurnError("invalid_model_tool_call", "Malformed tool name or arguments.", True)


def validate_request_options(body):
    """Validate options used by the adapter before inference or host dispatch."""
    if not isinstance(body, dict):
        raise ValueError("request must be an object")
    for key in ("stream", "store", "parallel_tool_calls"):
        if key in body and type(body[key]) is not bool:
            raise ValueError(key + " must be boolean")
    for key in ("metadata", "reasoning"):
        if body.get(key) is not None and not isinstance(body[key], dict):
            raise ValueError(key + " must be an object")
    if body.get("instructions") is not None and not isinstance(body["instructions"], str):
        raise ValueError("instructions must be text")
    reasoning = body.get("reasoning") or {}
    for key in ("summary", "generate_summary"):
        if reasoning.get(key) not in (None, "none", "auto", "concise", "detailed"):
            raise ValueError("unsupported reasoning summary mode")
