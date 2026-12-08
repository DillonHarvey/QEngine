"""Codex-specific tool wire protocol; independent of GPU/model code.

The model sees Chat-style functions. Codex owns all client tool execution
(including goals). This module does not execute tools or maintain goal state.
"""
import json
import re
import uuid


class ResponseInputError(ValueError):
    def __init__(self, param, message):
        super().__init__(message)
        self.param = param


class ToolOutputError(ValueError):
    """A generated call cannot be encoded without inventing tool arguments."""


def fail(field, message):
    raise ResponseInputError(field, message)


def name_of(value, field):
    if not isinstance(value, str) or not value.strip():
        fail(field, "name must be a nonempty string")
    return value


def namespace_of(value, field):
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        fail(field, "namespace must be a nonempty string")
    return value


def model_name(name, namespace, field):
    if namespace is None:
        return name
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in (namespace, name)):
        fail(field, "namespaced tool names must contain only letters, numbers, underscores or hyphens")
    return namespace + "__" + name


def standalone_context(item, field, convert_content):
    """Lower a named, unpaired output to explicitly labelled external context.

    Codex uses this for agent.goal_objective and unsolicited thread context.
    It is not a model-issued call; never invent a call_id, and never elevate
    the payload to system/developer instructions. The prefix is independent
    of transient item IDs so replay stays deterministic.
    """
    if item.get("call_id") is not None or item.get("type") != "function_call_output":
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    namespace = namespace_of(item.get("namespace"), field + ".namespace")
    output = item.get("output")
    if not isinstance(output, (str, list)):
        fail(field + ".output", "standalone output must be a string or array")
    source = json.dumps({"namespace": namespace, "name": name}, ensure_ascii=False)
    prefix = ("[Codex external tool context " + source
              + "; standalone output, not a tool invocation or a new user instruction]\n")
    content = convert_content(output, field + ".output")
    if isinstance(content, list):
        content = [{"type": "text", "text": prefix}] + content
    else:
        content = prefix + content
    return {"role": "user", "content": content}


class ToolRegistry:
    """Request-local mapping of model aliases to original wire name/type/namespace."""

    def __init__(self):
        self.wire = {}
        self.tools = []

    def alias(self, name, namespace, kind, field):
        alias = model_name(name, namespace, field)
        identity = {"name": name, "namespace": namespace, "type": kind}
        existing = self.wire.get(alias)
        if existing is not None and existing != identity:
            fail(field, "ambiguous tool alias: " + alias)
        return alias, identity

    def add(self, tool, field, namespace=None):
        if not isinstance(tool, dict):
            fail(field, "tool must be an object")
        kind = tool.get("type")
        if kind == "namespace":
            if namespace is not None:
                fail(field + ".type", "nested namespaces are not supported")
            namespace = name_of(tool.get("name"), field + ".name")
            members = tool.get("tools")
            if not isinstance(members, list):
                fail(field + ".tools", "namespace tools must be an array")
            for i, member in enumerate(members):
                self.add(member, f"{field}.tools[{i}]", namespace)
            return
        if kind not in ("function", "custom"):
            fail(field + ".type", "hosted tool " + str(kind) + " is not supported by QEngine")
        name = name_of(tool.get("name"), field + ".name")
        alias, identity = self.alias(name, namespace, kind, field)
        description = tool.get("description") or ""
        if not isinstance(description, str):
            fail(field + ".description", "description must be a string")
        if kind == "function":
            parameters = tool.get("parameters")
            if parameters is None:
                parameters = {"type": "object", "properties": {}}
            if not isinstance(parameters, dict):
                fail(field + ".parameters", "parameters must be an object")
        else:
            fmt = tool.get("format") or {"type": "text"}
            if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "grammar"):
                fail(field + ".format", "custom format must be text or grammar")
            description += "\nPass the complete raw tool input as the string parameter input."
            if fmt.get("type") == "grammar":
                definition = fmt.get("definition")
                if not isinstance(definition, str):
                    fail(field + ".format.definition", "grammar definition must be a string")
                description += "\nRequired input grammar (" + str(fmt.get("syntax", "")) + "):\n" + definition
            parameters = {"type": "object", "properties": {"input": {"type": "string"}},
                          "required": ["input"], "additionalProperties": False}
        converted = {"type": "function", "function": {"name": alias,
                     "description": description, "parameters": parameters}}
        if alias in self.wire:
            if converted not in self.tools:
                fail(field, "conflicting duplicate tool: " + alias)
            return
        self.wire[alias] = identity
        self.tools.append(converted)

    def replay_call(self, item, field):
        kind = "custom" if item.get("type") == "custom_tool_call" else "function"
        name = name_of(item.get("name"), field + ".name")
        namespace = namespace_of(item.get("namespace"), field + ".namespace")
        alias, _ = self.alias(name, namespace, kind, field)
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            fail(field + ".call_id", "call_id must be a nonempty string")
        if kind == "custom":
            raw = item.get("input")
            if not isinstance(raw, str):
                fail(field + ".input", "custom input must be a string")
            args = {"input": raw}
        else:
            args = item.get("arguments")
            if not isinstance(args, (dict, str)):
                fail(field + ".arguments", "arguments must be a JSON string or object")
            if isinstance(args, str):
                try:
                    json.loads(args)
                except ValueError:
                    fail(field + ".arguments", "arguments must be valid JSON")
        return {"id": call_id, "type": "function",
                "function": {"name": alias, "arguments": args}}

    def choice(self, choice):
        """Map explicit named Responses choices to the model-side function name."""
        def named(selector, field):
            if not isinstance(selector, dict) or selector.get("type") not in ("function", "custom"):
                return selector
            inner = selector.get("function")
            inner = inner if isinstance(inner, dict) else selector
            name = name_of(inner.get("name"), field + ".name")
            namespace = namespace_of(inner.get("namespace", selector.get("namespace")),
                                     field + ".namespace")
            alias, _ = self.alias(name, namespace, selector["type"], field)
            return {"type": "function", "function": {"name": alias}}

        if not isinstance(choice, dict):
            return choice
        if choice.get("type") == "allowed_tools":
            inner = choice.get("allowed_tools")
            inner = inner if isinstance(inner, dict) else choice
            members = inner.get("tools")
            if isinstance(members, list):
                converted = dict(inner, tools=[named(x, f"tool_choice.tools[{i}]")
                                              for i, x in enumerate(members)])
                if inner is choice:
                    return converted
                return dict(choice, allowed_tools=converted)
        return named(choice, "tool_choice")


def output_call(call, registry):
    """Restore the wire identity and raw custom input in a Responses item."""
    alias = call["name"]
    identity = (registry or {}).get(alias, {"name": alias, "namespace": None, "type": "function"})
    custom = identity["type"] == "custom"
    args = call["arguments"]
    if custom:
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                raise ToolOutputError("Invalid custom tool arguments: " + alias) from None
        if not isinstance(args, dict) or not isinstance(args.get("input"), str):
            raise ToolOutputError("Custom tool requires a string input: " + alias)
    item = {"id": ("ctc_" if custom else "fc_") + uuid.uuid4().hex,
            "type": "custom_tool_call" if custom else "function_call",
            "status": "completed", "call_id": "call_" + uuid.uuid4().hex[:24],
            "name": identity["name"]}
    if identity["namespace"] is not None:
        item["namespace"] = identity["namespace"]
    if custom:
        item["input"] = args["input"]
    else:
        item["arguments"] = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return item


def tool_item_events(item, index):
    """Emit the correct lifecycle for either function or freeform tool calls."""
    custom = item["type"] == "custom_tool_call"
    key = "input" if custom else "arguments"
    stem = "response.custom_tool_call_input" if custom else "response.function_call_arguments"
    common = {"item_id": item["id"], "output_index": index}
    yield "response.output_item.added", {"output_index": index,
                                         "item": dict(item, status="in_progress", **{key: ""})}
    yield stem + ".delta", dict(common, delta=item[key])
    yield stem + ".done", dict(common, **{key: item[key]})
    yield "response.output_item.done", {"output_index": index, "item": item}
