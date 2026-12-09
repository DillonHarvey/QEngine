"""Small, client-authorized native-tool bridge for Codex Code Mode.

Qwen has learned exec_command/cmd syntax. Code Mode only exposes a freeform
JavaScript exec tool on the Responses wire. Recognize its explicitly advertised
nested shell declaration, and translate model calls into that real client tool.
Never execute code here, infer tool availability from a generic example, or
grant permissions not present in the client's tool host.
"""
import copy
import json
import re


def _shell_properties(description):
    # Codex 0.174 renders enabled nested tools as a heading and TypeScript
    # declaration. Its generic intro mentions exec_command even when disabled.
    section = re.search(r"(?m)^### \x60exec_command\x60[ \t]*\r?$([\s\S]*?)(?=^### |^## |\Z)",
                        description)
    if section is None:
        return None
    signature = re.search(
        r"declare const tools:\s*\{\s*exec_command\s*\(\s*args\s*:\s*\{(.*?)\}\s*\)\s*:\s*Promise",
        section.group(1), re.S)
    if signature is None:
        return None
    sig = signature.group(1)
    def has(key, ts_type, optional):
        opt = r"\s*\??" if optional else ""
        return re.search(r'(?<![\w])(?:"' + key + r'"|' + key + r')' + opt
                         + r"\s*:\s*" + ts_type + r"(?=\s*[;,}\n]|\s*$)", sig) is not None
    if not has("cmd", "string", False):
        return None
    props = {"cmd": {"type": "string", "description": "Command for Codex's actual local shell."}}
    for key, ts, kind in (
        ("workdir", "string", "string"), ("shell", "string", "string"),
        ("yield_time_ms", "number", "integer"), ("max_output_tokens", "number", "integer"),
        ("login", "boolean", "boolean"), ("tty", "boolean", "boolean"),
        ("justification", "string", "string"),
    ):
        if has(key, ts, True):
            props[key] = {"type": kind}
    # Pass explicit permission requests only if the nested declaration includes
    # the exact known enum; the Codex host still owns approval and enforcement.
    if re.search(r'(?:"sandbox_permissions"|sandbox_permissions)\s*\??\s*:', sig):
        if '"use_default"' in sig and '"require_escalated"' in sig:
            props["sandbox_permissions"] = {"type": "string", "enum": ["use_default", "require_escalated"]}
    if has("prefix_rule", r"(?:string\[\]|Array<string>)", True):
        props["prefix_rule"] = {"type": "array", "items": {"type": "string"}}
    return props


def configure_code_mode(translated, registry, custom):
    """Add at most one tiny model-only shell function; keep the wire catalog intact."""
    if translated.get("tool_choice") == "none":
        return
    candidates = []
    for t in translated.get("tools", []):
        f = t["function"]
        name = f["name"]
        identity = registry.identities.get(name)
        description = f.get("description") or ""
        if (name in custom and identity and identity[2] == "exec"
                and "JavaScript" in description and "ALL_TOOLS" in description):
            candidates.append(f)
    if len(candidates) != 1:
        return
    f = candidates[0]
    exec_name = f["name"]
    registry.code_mode_exec = exec_name
    props = _shell_properties(f["description"])
    if props and any(t["function"]["name"] == "exec_command" for t in translated["tools"]):
        props = None  # an actual direct tool has priority over any compatibility alias
    registry.code_mode_shell = props
    guidance = (
        "QWEN CODE MODE: This is a JavaScript orchestration tool, NOT a shell. "
        "To call nested tools, emit the normal Qwen function call for " + exec_name +
        " with parameter input containing raw JavaScript. Use text(await tools.NAME({...})) "
        "with the actual nested name and arguments from this declaration. "
        "Discover unfamiliar tools using ALL_TOOLS or the advertised tool_search inside exec. "
        "Never emit a nested tool as a top-level function unless it is separately declared. "
        "Never paste raw shell commands into input. "
    )
    if props:
        guidance += (
            "For a shell command prefer the separately declared exec_command compatibility function. "
            "It is routed through this same Codex host. Alternatively use input containing "
            "text(await tools.exec_command({cmd:\"your command\"})). "
            "For legacy native calls, cmd and the declared shell parameters are accepted as an "
            "alternative to input, never together. "
        )
        schema = f["parameters"]
        schema["properties"].update(copy.deepcopy(props))
        schema.pop("required", None)
        schema["anyOf"] = [{"required": ["input"]}, {"required": ["cmd"]}]
        # A forced call must still name the actual exec function.
        if not isinstance(translated.get("tool_choice"), dict):
            translated["tools"].append({"type": "function", "function": {
                "name": "exec_command",
                "description": "Run a shell command using Codex's nested exec_command via its JavaScript host. "
                               "This is a native Qwen compatibility alias, not a server-side shell.",
                "parameters": {"type": "object", "properties": copy.deepcopy(props),
                               "required": ["cmd"], "additionalProperties": False}}})
    else:
        guidance += "Do not use exec_command or cmd as top-level calls or parameters unless explicitly declared. "
    f["description"] = guidance + "\n\n" + f["description"]


def normalize_code_mode_calls(calls, registry):
    """Return real client calls; reject ambiguous or unsupported payloads."""
    exec_name = registry.code_mode_exec
    props = registry.code_mode_shell
    if not exec_name:
        return calls
    normalized = []
    for call in calls:
        f = call["function"]
        name = f["name"]
        if name not in (exec_name, "exec_command") or (name == "exec_command" and not props):
            normalized.append(call)
            continue
        args = json.loads(f["arguments"])
        if name == exec_name and "input" in args:
            if set(args) != {"input"} or not isinstance(args["input"], str) or not args["input"].strip():
                raise ValueError("exec input must be nonempty JavaScript, with no extra arguments")
            normalized.append(call)
            continue
        if not props or set(args) - set(props) or not isinstance(args.get("cmd"), str) or not args["cmd"].strip():
            raise ValueError("exec requires JavaScript input or an explicitly advertised shell command")
        for key, value in args.items():
            schema = props[key]
            kind = schema["type"]
            if ((kind == "string" and not isinstance(value, str))
                    or (kind == "integer" and type(value) is not int)
                    or (kind == "boolean" and type(value) is not bool)
                    or (kind == "array" and (not isinstance(value, list) or any(not isinstance(v, str) for v in value)))
                    or ("enum" in schema and value not in schema["enum"])):
                raise ValueError("invalid shell argument: " + key)
        # JSON string escaping keeps shell text as data, never executable JS.
        source = "text(await tools.exec_command(" + json.dumps(args, ensure_ascii=True) + "));"
        normalized.append(dict(call, function={"name": exec_name, "arguments": json.dumps({"input": source})}))
    return normalized


def retry_guidance(registry, translated):
    """One short correction on retry; do not persist or echo invalid model output."""
    if not registry.code_mode_exec:
        return None
    name = registry.code_mode_exec
    names = ", ".join(t["function"]["name"] for t in translated.get("tools", []))
    note = (
        "The previous generation was rejected before any tool executed. Correct the tool call. "
        "Only these top-level tools are available: " + names + ". "
        "For nested tools call " + name + " with exactly one input parameter containing raw JavaScript. "
        "Use text(await tools.NAME({...})) with the actual declared nested signature. "
        "Do not send a nested function directly or put shell commands in JavaScript input."
    )
    if registry.code_mode_shell:
        note += " For shell work use exec_command(cmd=...) if listed, or " + name + " with input containing text(await tools.exec_command({cmd:\"your command\"}))."
    return note
