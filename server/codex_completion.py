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
