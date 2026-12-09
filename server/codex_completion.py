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
