"""OpenAI Responses API compatibility for Codex CLI.

Stateless item replay is supported; clients must include prior output items and tool results
in subsequent requests. No external web-search or hosted tool execution is performed here.
"""
import json
import time
import uuid


class ResponseInputError(ValueError):
    def __init__(self, param, message):
        super().__init__(message)
        self.param = param


def _error(field, message):
    raise ResponseInputError(field, message)


def _text_parts(value, field):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        _error(field, "content must be text or an array of content parts")
    parts = []
    for part in value:
        if not isinstance(part, dict):
            _error(field, "content parts must be objects")
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text"):
            if not isinstance(part.get("text"), str):
                _error(field, "text parts must have a string text")
            parts.append({"type": "text", "text": part["text"]})
        elif kind in ("input_image", "image_url"):
            image = part.get("image_url")
            if isinstance(image, dict):
                image = image.get("url")
            if not isinstance(image, str) or not image:
                _error(field, "image_url must be a nonempty URL/data URL")
            parts.append({"type": "image_url", "image_url": image})
        elif kind in ("input_file", "file"):
            _error(field, "input_file content is not supported")
        else:
            _error(field, "unsupported content part type: " + str(kind))
    return parts


def _msg_content(value, field):
    parts = _text_parts(value, field)
    return parts if isinstance(parts, list) else parts


def convert_request(body):
    """Return a chat-compatible body, retaining Responses reasoning/sampling options."""
    if not isinstance(body, dict):
        _error("body", "request body must be an object")
    # Optional fields whose meaning requires server state or external execution cannot be
    # silently accepted: Codex must get explicit failures instead of bogus success.
    if body.get("tools") is not None and not isinstance(body["tools"], list):
        _error("tools", "tools must be an array")
    if body.get("previous_response_id") is not None:
        _error("previous_response_id", "server-side previous_response_id is not supported; replay previous output items in input")
    if body.get("conversation") is not None:
        _error("conversation", "server-side conversations are not supported; replay items in input")
    if body.get("background"):
        _error("background", "background mode is not supported")
    if body.get("truncation") not in (None, "disabled"):
        _error("truncation", "automatic truncation is not supported")
    inp = body.get("input")
    if isinstance(inp, str):
        inp = [{"role": "user", "content": inp}]
    if not isinstance(inp, list):
        _error("input", "input must be a string or an array of items")
    messages = []
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            _error("instructions", "instructions must be a string")
        if instructions:
            messages.append({"role": "system", "content": instructions})
    for i, item in enumerate(inp):
        field = f"input[{i}]"
        if not isinstance(item, dict):
            _error(field, "input items must be objects")
        kind = item.get("type")
        if kind == "function_call":
            name, call_id, args = item.get("name"), item.get("call_id"), item.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(call_id, str) or not call_id:
                _error(field, "function_call needs a nonempty name and string call_id")
            if not isinstance(args, (dict, str)):
                _error(field + ".arguments", "arguments must be a JSON string or object")
            if isinstance(args, str):
                try:
                    json.loads(args)
                except ValueError:
                    _error(field + ".arguments", "arguments must be valid JSON")
            messages.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function", "function": {"name": name, "arguments": args}}]})
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                _error(field + ".call_id", "call_id must be a nonempty string")
            output = item.get("output", "")
            if not isinstance(output, (str, list)):
                _error(field + ".output", "output must be a string or array")
            messages.append({"role": "tool", "tool_call_id": call_id, "content": _msg_content(output, field + ".output")})
        elif kind in (None, "message"):
            role = item.get("role")
            if role not in ("system", "developer", "user", "assistant", "tool"):
                _error(field + ".role", "message role must be system, developer, user, assistant, or tool")
            role = "system" if role == "developer" else role
            messages.append({"role": role, "content": _msg_content(item.get("content"), field + ".content")})
        elif kind == "reasoning":
            # A reasoning item represents a preceding assistant turn, but its plaintext
            # is deliberately not replayed as an untrusted reasoning transcript.
            continue
        else:
            _error(field + ".type", "unsupported input item type: " + str(kind))
    tools = []
    if body.get("tools") is not None and not isinstance(body["tools"], list):
        _error("tools", "tools must be an array")
    for i, item in enumerate(body.get("tools") or []):
        if not isinstance(item, dict):
            _error(f"tools[{i}]", "tool must be an object")
        kind = item.get("type")
        if kind != "function":
            _error(f"tools[{i}].type", "hosted tool " + str(kind) + " is not supported by QEngine")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            _error(f"tools[{i}].name", "function name must be nonempty")
        parameters = item.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(parameters, dict):
            _error(f"tools[{i}].parameters", "parameters must be an object")
        tools.append({"type": "function", "function": {
            "name": name, "description": item.get("description") or "", "parameters": parameters}})
    result = dict(body, messages=messages, tools=tools)
    # Codex transports tool names in Responses form; the model template sees Chat form.
    # Reject unknown generated-tool kinds instead of silently claiming to execute them.
    result["max_tokens"] = body.get("max_output_tokens")
    if result["max_tokens"] is not None and (type(result["max_tokens"]) is not int or result["max_tokens"] <= 0):
        _error("max_output_tokens", "max_output_tokens must be a positive integer")
    if "stream" in body and not isinstance(body["stream"], bool):
        _error("stream", "stream must be a boolean")
    formatting = body.get("text")
    if formatting is not None:
        if not isinstance(formatting, dict):
            _error("text", "text must be an object")
        f = formatting.get("format")
        if f is not None:
            if not isinstance(f, dict):
                _error("text.format", "text.format must be an object")
            if f.get("type") == "json_schema":
                result["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": f.get("name", "response"), "schema": f.get("schema"),
                    "strict": f.get("strict", False)}}
            elif f.get("type") == "json_object":
                result["response_format"] = {"type": "json_object"}
            elif f.get("type") != "text":
                _error("text.format.type", "unsupported text format")
    return result


def new_response(model):
    now = int(time.time())
    return {"id": "resp_" + uuid.uuid4().hex, "object": "response", "created_at": now,
            "status": "in_progress", "background": False, "model": model, "output": [],
            "parallel_tool_calls": True, "error": None, "incomplete_details": None,
            "usage": None}


def usage(stats):
    reason = (stats.get("think") or {}).get("tokens", 0)
    return {"input_tokens": stats["prompt_tokens"],
            "input_tokens_details": {"cached_tokens": stats.get("cached_tokens", 0)},
            "output_tokens": stats["completion_tokens"],
            "output_tokens_details": {"reasoning_tokens": reason},
            "total_tokens": stats["prompt_tokens"] + stats["completion_tokens"]}


def output_items(content, calls):
    out = []
    if content:
        out.append({"id": "msg_" + uuid.uuid4().hex, "type": "message",
                    "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": content, "annotations": []}]})
    for call in calls:
        out.append({"id": "fc_" + uuid.uuid4().hex, "type": "function_call",
                    "status": "completed", "call_id": "call_" + uuid.uuid4().hex[:24],
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False)})
    return out


def finish(response, stats, items):
    response = dict(response, output=items, usage=usage(stats))
    if stats.get("finish") == "length":
        response["status"] = "incomplete"
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    else:
        response["status"] = "completed"
    return response


def event(kind, payload):
    return "event: " + kind + "\ndata: " + json.dumps({"type": kind, **payload}, ensure_ascii=False) + "\n\n"
