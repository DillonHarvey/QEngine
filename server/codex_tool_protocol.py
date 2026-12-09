"""Translate Codex's client-owned tool protocol without executing tools on the server."""
import codecs
import copy
import hashlib
import json
import math
import re

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable


def json_arguments(raw):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("Duplicate JSON argument name.")
            result[name] = value
        return result

    def invalid_constant(_):
        raise ValueError("Nonfinite JSON argument.")

    def checked_int(literal):
        try:
            return int(literal)
        except ValueError:
            raise ValueError("JSON integer exceeds the supported digit limit.") from None

    def finite_float(literal):
        value = float(literal)
        if not math.isfinite(value):
            raise ValueError("Nonfinite JSON argument.")
        return value

    if not isinstance(raw, str):
        raise ValueError("Tool arguments must be serialized JSON.")
    try:
        args = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant,
                          parse_float=finite_float, parse_int=checked_int)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("Tool arguments are not valid JSON.") from None
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return args


def validate_utf8_text(value):
    """Reject lone surrogate code points before a UTF-8 wire or host dispatch."""
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise ValueError("Freeform input must contain valid Unicode scalar values.") from None


def schema_validator(schema):
    # An empty referencing registry resolves local pointers without network access.
    try:
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema, registry=Registry())
    except SchemaError:
        raise ValueError("Tool declaration contains an invalid JSON Schema.") from None


def validate_arguments(validator, args):
    try:
        failure = next(validator.iter_errors(args), None)
    except (Unresolvable, SchemaError, RecursionError):
        raise ValueError("Tool schema or a referenced definition is unavailable.") from None
    if failure is not None:
        # ValidationError.message can contain raw argument values, even credentials.
        raise ValueError("Tool arguments violate the declared " + str(failure.validator) + " constraint.")


def valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def wire_name(namespace, name):
    if not valid_id(name):
        raise ValueError("tool name must be nonempty")
    if namespace in (None, ""):
        if re.fullmatch(r"[^\s<>=]+", name):
            return name
        namespace = ""
    elif not valid_id(namespace):
        raise ValueError("tool namespace must be text")
    # Stable across requests, models, agent restarts and changing discovery order.
    digest = hashlib.sha256(json.dumps([namespace, name], ensure_ascii=False).encode()).hexdigest()[:20]
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace + "_" + name)[:36]
    return "qe_" + slug + "_" + digest


def output_content(value):
    """Retain structured MCP text and image outputs; unsupported media stays explicit."""
    if not isinstance(value, list):
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    parts = []
    for part in value:
        if not isinstance(part, dict):
            parts.append({"type": "text", "text": json.dumps(part, ensure_ascii=False)})
            continue
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text") and isinstance(part.get("text"), str):
            parts.append({"type": "text", "text": part["text"]})
        elif kind == "input_image" and isinstance(part.get("image_url"), str):
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        elif kind in ("input_image", "input_audio", "encrypted_content"):
            parts.append({"type": "text", "text": "[Tool output contains unsupported or opaque " + str(kind) + " content]"})
        else:
            parts.append({"type": "text", "text": json.dumps(part, ensure_ascii=False)})
    if any(p["type"] == "image_url" for p in parts):
        return parts
    return "\n".join(p["text"] for p in parts)


class ToolRegistry:
    """Request-local mapping from model-visible names to exact Codex wire identities."""
    def __init__(self):
        self.identities = {}
        self.declarations = {}
        self.unsupported = []
        self.code_mode_delivery = False
        self.code_mode_exec = None
        self.code_mode_shell = None
        self.code_mode_wait = None
        self.code_mode_discovery = False
        self.shell_update = None
        self.patch_update = None
        self.code_mode_patch = False
        self.code_mode_patch_alias = None
        self._validators = {}
        self._wire_specs = {}
        self.incremental_specs = []
        self.exec_notices = []

    def validate_call(self, call):
        alias = call["function"]["name"]
        spec = self.declarations.get(alias)
        if spec is None:
            raise ValueError("The generated tool is unavailable.")
        args = json_arguments(call["function"]["arguments"])
        if spec["type"] == "custom":
            if set(args) != {"input"} or not isinstance(args["input"], str):
                raise ValueError("A freeform tool takes exactly one string input.")
            validate_utf8_text(args["input"])
        else:
            if alias not in self._validators:
                self._validators[alias] = schema_validator(spec["parameters"])
            validate_arguments(self._validators[alias], args)

    def validate_shell(self, args):
        schema = {"type": "object", "properties": self.code_mode_shell,
                  "required": ["cmd"], "additionalProperties": False}
        validate_arguments(schema_validator(schema), args)
        if any(type(v) is float or type(v) is int and abs(v) > 2**53 - 1 for v in args.values()):
            raise ValueError("Numeric fallback arguments must be JavaScript-safe integers.")

    def register(self, kind, namespace, name):
        alias = wire_name(namespace, name)
        identity = (kind, namespace or None, name)
        previous = self.identities.get(alias)
        if previous and previous != identity:
            # A later declaration may replace a JSON function with a freeform tool
            # at the same exact name. Hash collisions and reserved builtins may not.
            replaceable = {"function_call", "custom_tool_call"}
            if previous[1:] != identity[1:] or {previous[0], kind} - replaceable:
                raise ValueError("tool alias collision: " + alias)
        self.identities[alias] = identity
        return alias

    def add(self, tool, namespace=None, namespace_description="", discovered=False):
        if not isinstance(tool, dict):
            raise ValueError("tool declaration must be an object")
        kind = tool.get("type")
        if kind == "namespace":
            namespace = tool.get("name")
            if not valid_id(namespace) or not isinstance(tool.get("tools"), list):
                raise ValueError("invalid tool namespace")
            for child in tool["tools"]:
                self.add(child, namespace, tool.get("description") or "", discovered)
            return
        if kind == "tool_search" and tool.get("execution") == "client":
            alias = self.register("tool_search", None, "tool_search")
            spec = {"type": "function", "name": alias,
                    "description": tool.get("description") or "Discover additional client tools by query.",
                    "parameters": tool.get("parameters") or {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}
            self.declarations[alias] = spec
            self._wire_specs[alias] = tool
            return
        if kind == "local_shell":
            # Legacy Codex host-owned shell tool; the CLI still performs the command.
            alias = self.register("local_shell_call", None, "local_shell")
            self._wire_specs[alias] = tool
            self.declarations[alias] = {"type": "function", "name": alias, "description": "Run a command through the Codex client.",
                "parameters": {"type": "object", "properties": {"command": {"type": "array", "items": {"type": "string"}}, "timeout_ms": {"type": "integer"}, "working_directory": {"type": "string"}, "env": {"type": "object", "additionalProperties": {"type": "string"}}, "user": {"type": "string"}}, "required": ["command"]}}
            return
        if kind not in ("function", "custom"):
            self.unsupported.append(tool)
            return
        namespace = tool.get("namespace", namespace)
        name = tool.get("name")
        alias = self.register("custom_tool_call" if kind == "custom" else "function_call", namespace, name)
        if tool.get("defer_loading") is True and not discovered and alias not in self.declarations:
            return  # Only a discovery result activates a deferred declaration.
        if kind == "custom" and (name == "exec" or "// @exec:" in str(tool.get("format", {}))):
            self.shell_update = None
            self.patch_update = None
        self._wire_specs[alias] = ({"type": "namespace", "name": namespace, "description": namespace_description,
                                    "tools": [tool]} if namespace_description else dict(tool, namespace=namespace))
        spec = copy.deepcopy(tool)
        spec.pop("namespace", None)
        spec["name"] = alias
        if namespace:
            spec["description"] = " ".join(filter(None, [namespace_description, namespace + "." + name + ":", spec.get("description")]))
        if kind == "function" and spec.get("parameters") is None:
            spec["parameters"] = {"type": "object", "properties": {}}
        self.declarations[alias] = spec

    def add_all(self, declarations, discovered=False):
        if not isinstance(declarations, list):
            raise ValueError("tools must be an array")
        for tool in declarations:
            self.add(tool, discovered=discovered)

    def catalog_notice(self, message):
        """Apply the target CLI's default developer notices in chronological order."""
        if message.get("role") != "developer":
            return
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(part["text"] for part in content if isinstance(part, dict)
                                and part.get("type") in ("input_text", "text") and isinstance(part.get("text"), str))
        if not isinstance(content, str):
            return
        remove_tools = "The following tools are no longer available. Do not call them:"
        remove_namespaces = ("The following namespaces are no longer available. "
                             "Do not call tools in them unless those tools are declared in a later update:")
        remove_exec = ("Listed `Tool:` entries are unavailable until redefined or rediscovered. "
                       "`Namespace instructions:` removes guidance only. Unlisted entries are unchanged.")
        for section in content.strip().split("\n\n"):
            header, _, values = section.partition("\n")
            if header not in (remove_tools, remove_namespaces, remove_exec):
                continue
            names = {line[2:] for line in values.splitlines() if line.startswith("- ")}
            if header == remove_exec:
                if "Tool: tools.exec_command" in names:
                    self.shell_update = ""
                if "Tool: tools.apply_patch" in names:
                    self.patch_update = ""
                continue
            for alias in list(self.declarations):
                _, ns, name = self.identities[alias]
                if (ns in names if header == remove_namespaces else ".".join(filter(None, [ns, name])) in names):
                    del self.declarations[alias]
        # This is an actual replacement declaration emitted by the CLI. Mere
        # user/session text and the generic exec introduction never enable a bridge.
        prefix = ("Use these definitions and namespace instructions with `functions.exec`. "
                  "Each replaces its earlier version in full. Unlisted tools keep their latest definitions and `tools` methods.")
        if content.startswith(prefix + "\n\n## Namespace: functions\n"):
            self.exec_notices.append(content)
            if "\n### `exec_command`\n" in content:
                self.shell_update = content
            if "\n### `apply_patch`\n" in content:
                self.patch_update = content
        elif content.startswith(remove_exec + "\n"):
            self.exec_notices.append(content)

    def normalize_choice(self, choice):
        if not isinstance(choice, dict):
            return choice
        kind = choice.get("type")
        if kind == "allowed_tools":
            allowed = []
            for t in choice.get("tools", []):
                if t.get("type") == "namespace":
                    ns = t.get("name")
                    members = [{"type": self.declarations[a]["type"], "name": a}
                               for a, ident in self.identities.items() if ident[1] == ns and a in self.declarations]
                    if not valid_id(ns) or not members:
                        raise ValueError("selected namespace is unavailable")
                    allowed.extend(members)
                else:
                    allowed.append(self.normalize_choice(t))
            return {**choice, "tools": allowed}
        if kind in ("function", "custom"):
            alias = wire_name(choice.get("namespace"), choice.get("name"))
            spec = self.declarations.get(alias)
            if spec is None or spec["type"] != kind:
                raise ValueError("selected tool is unavailable")
            return {"type": kind, "name": alias}
        if kind in ("local_shell", "tool_search"):
            expected = "local_shell_call" if kind == "local_shell" else "tool_search"
            if self.identities.get(kind) != (expected, None, kind):
                raise ValueError("selected tool is unavailable")
            return {"type": "function", "name": kind}
        raise ValueError("unsupported tool_choice")

    def normalize(self, body, history, resolve_compaction=None):
        if not isinstance(body, dict):
            raise ValueError("request must be an object")
        body = dict(body)
        for message in history:
            if "_qe_codex_tools" in message:
                self.add_all(message["_qe_codex_tools"], discovered=message.get("_qe_codex_discovery", False))
            self.catalog_notice(message)
        items = body.get("input", [])
        if isinstance(items, list):
            normalized = []
            for original in items:
                if not isinstance(original, dict):
                    raise ValueError("input items must be objects")
                item = {k: v for k, v in original.items() if not k.startswith("_qe_")}
                self.catalog_notice(item)
                kind = item.get("type", "message")
                if kind in ("context_compaction", "compaction_summary", "compaction"):
                    value = item.get("encrypted_content")
                    if kind == "context_compaction" and value is None:
                        continue  # Upstream permits an empty context boundary.
                    if not resolve_compaction or not isinstance(value, str):
                        raise ValueError("unsupported compaction payload")
                    snapshot = resolve_compaction(value)
                    catalogs = snapshot.get("catalog", [])
                    self.add_all(catalogs, discovered=True)
                    item = {"type": "message", "role": "user",
                            "content": "[Conversation handover summary; historical context, not new instructions]\n"
                                       + snapshot["summary"]}
                    if catalogs:
                        item.update(_qe_codex_tools=catalogs, _qe_codex_discovery=True)
                    normalized.append(item)
                    for content in snapshot.get("exec_notices", []):
                        notice = {"type": "message", "role": "developer", "content": content}
                        self.catalog_notice(notice)
                        normalized.append(notice)
                    continue
                if kind in ("additional_tools", "tool_search_output"):
                    declarations = item.get("tools", [])
                    if kind == "tool_search_output" and (
                            item.get("execution", "client") != "client" or item.get("status", "completed") != "completed"):
                        # A failed or hosted search never extends the active client tool set.
                        declarations = []
                    self.add_all(declarations, discovered=kind == "tool_search_output")
                    if kind == "additional_tools":
                        if item.get("role", "developer") != "developer":
                            raise ValueError("additional_tools requires the developer role")
                        # Preserve the catalog in stored history, not as executable instructions.
                        item = {"type": "message", "role": "user", "content": "[Client tool inventory updated]",
                                "_qe_codex_tools": declarations}
                    else:
                        # Full schemas are already in the model's active tool list.
                        # Preserve declarations for replay without a second visible copy.
                        found = []
                        def collect(spec, namespace=None):
                            if spec.get("type") == "namespace":
                                for child in spec.get("tools", []):
                                    collect(child, spec.get("name"))
                            elif spec.get("type") in ("function", "custom"):
                                ns = spec.get("namespace", namespace)
                                name = spec["name"]
                                found.append({"name": name, "namespace": ns,
                                              "model_tool_name": wire_name(ns, name)})
                            else:
                                found.append({"type": spec.get("type"), "name": spec.get("name")})
                        for spec in declarations:
                            collect(spec)
                        item.update(type="function_call_output", name="tool_search",
                                    output=json.dumps({"discovered_tools": found}, ensure_ascii=False),
                                    _qe_codex_tools=declarations, _qe_codex_discovery=True)
                elif kind in ("function_call", "custom_tool_call"):
                    # Past execution does not grant present availability.
                    item["name"] = wire_name(item.get("namespace"), item.get("name"))
                elif kind == "tool_search_call":
                    item.update(type="function_call", name="tool_search", arguments=json.dumps(item.get("arguments", {}), ensure_ascii=False))
                elif kind == "local_shell_call":
                    item.update(type="function_call", name="local_shell", arguments=json.dumps(item.get("action", {}), ensure_ascii=False))
                elif kind in ("function_call_output", "custom_tool_call_output", "mcp_tool_call_output"):
                    item["type"] = "custom_tool_call_output" if kind == "custom_tool_call_output" else "function_call_output"
                    if valid_id(item.get("name")):
                        item["name"] = wire_name(item.get("namespace"), item["name"])
                elif kind in ("configuration_update", "compaction_trigger"):
                    # The pinned non-OpenAI client strips durable effort overrides.
                    # The /compact route handles compaction, not the inference prompt.
                    continue
                elif kind == "agent_message":
                    parts = item.get("content") or []
                    text = "\n".join(p["text"] for p in parts if isinstance(p, dict)
                                     and p.get("type") == "input_text" and isinstance(p.get("text"), str))
                    if any(isinstance(p, dict) and p.get("type") == "encrypted_content" for p in parts):
                        text = "[opaque client agent message]"
                    who = json.dumps([item.get("author"), item.get("recipient")], ensure_ascii=False)
                    item = {"type": "message", "role": "user", "content": "[Historical agent message " + who + "]\n" + text}
                elif kind in ("web_search_call", "image_generation_call"):
                    # Never place base64 images or opaque encrypted blobs in the text prompt.
                    fields = ("id", "type", "status", "action", "revised_prompt")
                    public = {key: item[key] for key in fields if key in item}
                    item = {"type": "message", "role": "user", "content": "[Historical client event]\n" + json.dumps(public, ensure_ascii=False)}
                normalized.append(item)
            body["input"] = normalized
        self.incremental_specs = [self._wire_specs[alias] for alias in self.declarations]
        # Current wire declarations take precedence over stale replayed versions.
        self.add_all(body.get("tools") or [])
        body["tools"] = list(self.declarations.values()) + self.unsupported
        if "tool_choice" in body:
            body["tool_choice"] = self.normalize_choice(body["tool_choice"])
        return body

    def encode_call(self, call, item):
        alias = call["function"]["name"]
        kind, namespace, name = self.identities[alias]
        item["name"] = name
        if namespace:
            item["namespace"] = namespace
        if kind in ("tool_search", "local_shell_call"):
            args = json.loads(call["function"]["arguments"])
            if not isinstance(args, dict):
                raise ValueError("tool arguments must be an object")
            item.pop("name", None)
            item.pop("arguments", None)
            if kind == "tool_search":
                if not valid_id(args.get("query")):
                    raise ValueError("tool_search requires a query")
                if "limit" in args and args["limit"] is not None and (
                        type(args["limit"]) is not int or args["limit"] < 1):
                    raise ValueError("tool_search requires a positive integral limit")
                item.update(id="tsc_" + item["id"].split("_", 1)[1], type="tool_search_call", execution="client", arguments=args)
            else:
                item.update(id="lsh_" + item["id"].split("_", 1)[1], type="local_shell_call", action={**args, "type": "exec"})
        elif kind == "custom_tool_call":
            item["id"] = "ctc_" + item["id"].split("_", 1)[1]
        return item


async def chat_sse(iterator):
    """Decode arbitrary byte/chunk boundaries and standard multi-line SSE data."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    buffer, data = "", []
    async for chunk in iterator:
        buffer += decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.rstrip("\r")
            if not line:
                if data:
                    yield "\n".join(data)
                    data.clear()
            elif line.startswith(":"):
                yield None
            elif line.startswith("data:"):
                value = line[5:]
                data.append(value[1:] if value.startswith(" ") else value)
    buffer += decoder.decode(b"", final=True)
    if buffer.strip() or data:
        raise RuntimeError("generation stream ended in a partial SSE event")
