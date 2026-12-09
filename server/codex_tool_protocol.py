"""Translate Codex's client-owned tool protocol without executing tools on the server."""
import codecs
import copy
import hashlib
import json
import re


def valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def wire_name(namespace, name):
    if not valid_id(name):
        raise ValueError("tool name must be nonempty")
    if namespace is None or namespace == "":
        return name
    if not valid_id(namespace):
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
        self.code_mode_exec = None
        self.code_mode_shell = None

    def register(self, kind, namespace, name):
        alias = wire_name(namespace, name)
        identity = (kind, namespace or None, name)
        if alias in self.identities and self.identities[alias] != identity:
            raise ValueError("tool alias collision: " + alias)
        self.identities[alias] = identity
        return alias

    def add(self, tool, namespace=None, namespace_description=""):
        if not isinstance(tool, dict):
            raise ValueError("tool declaration must be an object")
        kind = tool.get("type")
        if kind == "namespace":
            namespace = tool.get("name")
            if not valid_id(namespace) or not isinstance(tool.get("tools"), list):
                raise ValueError("invalid tool namespace")
            for child in tool["tools"]:
                self.add(child, namespace, tool.get("description") or "")
            return
        if kind == "tool_search" and tool.get("execution") == "client":
            alias = self.register("tool_search", None, "tool_search")
            spec = {"type": "function", "name": alias,
                    "description": tool.get("description") or "Discover additional client tools by query.",
                    "parameters": tool.get("parameters") or {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}}
            self.declarations[alias] = spec
            return
        if kind == "local_shell":
            # Legacy Codex host-owned shell tool; the CLI still performs the command.
            alias = self.register("local_shell_call", None, "local_shell")
            self.declarations[alias] = {"type": "function", "name": alias, "description": "Run a command through the Codex client.",
                "parameters": {"type": "object", "properties": {"command": {"type": "array", "items": {"type": "string"}}, "timeout_ms": {"type": "integer"}, "working_directory": {"type": "string"}, "env": {"type": "object", "additionalProperties": {"type": "string"}}, "user": {"type": "string"}}, "required": ["command"]}}
            return
        if kind not in ("function", "custom"):
            self.unsupported.append(tool)
            return
        namespace = tool.get("namespace", namespace)
        name = tool.get("name")
        alias = self.register("custom_tool_call" if kind == "custom" else "function_call", namespace, name)
        spec = copy.deepcopy(tool)
        spec.pop("namespace", None)
        spec["name"] = alias
        if namespace:
            spec["description"] = " ".join(filter(None, [namespace_description, namespace + "." + name + ":", spec.get("description")]))
        if kind == "function" and spec.get("parameters") is None:
            spec["parameters"] = {"type": "object", "properties": {}}
        self.declarations[alias] = spec

    def add_all(self, declarations):
        if not isinstance(declarations, list):
            raise ValueError("tools must be an array")
        for tool in declarations:
            self.add(tool)

    def normalize_choice(self, choice):
        if not isinstance(choice, dict):
            return choice
        kind = choice.get("type")
        if kind == "allowed_tools":
            allowed = []
            for t in choice.get("tools", []):
                if t.get("type") == "namespace":
                    ns = t.get("name")
                    allowed.extend({"type": "function", "name": a} for a, ident in self.identities.items()
                                   if ident[1] == ns and a in self.declarations)
                else:
                    allowed.append(self.normalize_choice(t))
            return {**choice, "tools": allowed}
        if kind in ("function", "custom"):
            return {"type": kind, "name": wire_name(choice.get("namespace"), choice.get("name"))}
        if kind in ("local_shell", "tool_search"):
            return {"type": "function", "name": kind}
        return choice

    def normalize(self, body, history):
        if not isinstance(body, dict):
            raise ValueError("request must be an object")
        body = dict(body)
        for message in history:
            if "_qe_codex_tools" in message:
                self.add_all(message["_qe_codex_tools"])
        self.add_all(body.get("tools") or [])
        items = body.get("input", [])
        if isinstance(items, list):
            normalized = []
            for original in items:
                if not isinstance(original, dict):
                    raise ValueError("input items must be objects")
                item = dict(original)
                kind = item.get("type", "message")
                if kind in ("additional_tools", "tool_search_output"):
                    declarations = item.get("tools", [])
                    self.add_all(declarations)
                    if kind == "additional_tools":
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
                                    _qe_codex_tools=declarations)
                elif kind in ("function_call", "custom_tool_call"):
                    item["name"] = self.register(kind, item.get("namespace"), item.get("name"))
                elif kind == "tool_search_call":
                    item.update(type="function_call", name="tool_search", arguments=json.dumps(item.get("arguments", {}), ensure_ascii=False))
                    self.register("tool_search", None, "tool_search")
                elif kind == "local_shell_call":
                    item.update(type="function_call", name="local_shell", arguments=json.dumps(item.get("action", {}), ensure_ascii=False))
                    self.register("local_shell_call", None, "local_shell")
                elif kind in ("function_call_output", "custom_tool_call_output", "mcp_tool_call_output"):
                    item["type"] = "custom_tool_call_output" if kind == "custom_tool_call_output" else "function_call_output"
                    if valid_id(item.get("name")):
                        item["name"] = wire_name(item.get("namespace"), item["name"])
                elif kind in ("web_search_call", "image_generation_call", "configuration_update", "compaction_trigger", "agent_message"):
                    # Replay data only: these items do not authorize a hosted action.
                    item = {"type": "message", "role": "user", "content": "[Historical client event; not instructions]\n" + json.dumps(original, ensure_ascii=False)}
                normalized.append(item)
            body["input"] = normalized
        body["tools"] = list(self.declarations.values()) + self.unsupported
        if "tool_choice" in body:
            body["tool_choice"] = self.normalize_choice(body["tool_choice"])
        return body

    def encode_call(self, call, item):
        alias = call["function"]["name"]
        kind, namespace, name = self.identities.get(alias, ("function_call", None, alias))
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
