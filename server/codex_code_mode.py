"""Model-side adaptation for Codex's client-owned V8 tools. Never executes source."""
import json
import re

from codex_tool_protocol import json_arguments, validate_utf8_text
from codex_error_recovery import validation_recovery


def _shell_properties(description):
    """Read only Codex's canonical enabled-tool section and final TS declaration.

    The generic exec introduction contains an exec_command example even when
    shell access is unavailable. Unsupported signature shapes disable fallback.
    """
    sections = re.findall(r"(?m)^### `exec_command`[ \t]*\r?\n([\s\S]*?)(?=^### |^## |\Z)", description)
    if len(sections) != 1:
        return None
    declaration = re.search(
        r"(?m)^exec tool declaration:\r?\n```ts\r?\n"
        r"declare const tools:\s*\{\s*exec_command\(args:\s*\{([\s\S]*?)\}\s*\)"
        r"\s*:\s*Promise<[\s\S]+?>;\s*\};\r?\n```\s*\Z", sections[0])
    if not declaration:
        return None
    fields = re.sub(r"(?m)^[ \t]*//[^\n]*", "", declaration[1])
    # Nested option objects are not part of the fallback subset. Collapse
    # their contents before splitting at semicolons so their keys never become
    # eligible top-level parameters. Native JavaScript retains the full schema.
    while "{" in fields:
        reduced, changed = re.subn(r"\{[^{}]*\}", "unknown", fields)
        if not changed:
            return None
        fields = reduced
    props = {}
    for field in fields.split(";"):
        if not field.strip():
            continue
        match = re.fullmatch(r'\s*"?([A-Za-z_][A-Za-z0-9_]*)"?\s*(\??)\s*:\s*(.*?)\s*', field, re.S)
        if not match:
            return None
        name, optional, ts = match.groups()
        if name in props or (not optional and name != "cmd"):
            return None
        variants = [v.strip() for v in ts.split("|")]
        nullable = "null" in variants
        types = [v for v in variants if v != "null"]
        if types == ["string"]:
            schema = {"type": "string"}
        elif types == ["boolean"]:
            schema = {"type": "boolean"}
        elif types == ["number"]:
            schema = {"type": "integer"}  # Conservatively bridge only JS-safe integral shell limits.
        elif types in (["Array<string>"], ["string[]"]):
            schema = {"type": "array", "items": {"type": "string"}}
        elif types and all(re.fullmatch(r'"[A-Za-z0-9_-]+"', v) for v in types):
            schema = {"type": "string", "enum": [v[1:-1] for v in types]}
        elif optional:
            continue  # Never pass a value for an unrecognized TS type.
        else:
            return None
        if nullable:
            schema = {"anyOf": [schema, {"type": "null"}]}
        props[name] = schema
    if props.get("cmd") != {"type": "string"}:
        return None
    return props


_PATCH_START = re.compile(r"\A\*\*\* Begin Patch\r?\n")
_PATCH_END = re.compile(r"(?:\r?\n)\*\*\* End Patch(?:\r?\n)?\Z")


def _patch_available(description):
    """Only a canonical, unambiguous host freeform declaration grants routing."""
    sections = re.findall(r"(?m)^### `apply_patch`[ \t]*\r?\n([\s\S]*?)(?=^### |^## |\Z)", description)
    return len(sections) == 1 and bool(re.search(
        r"(?m)^exec tool declaration:\r?\n```ts\r?\n"
        r"declare const tools:\s*\{\s*apply_patch\(input:\s*string\)\s*:\s*Promise<unknown>;\s*\};\r?\n"
        r"```\s*\Z", sections[0]))


def is_raw_patch(source):
    return isinstance(source, str) and bool(_PATCH_START.match(source))


def patch_source(patch):
    """Make a host call with a JSON string literal, never a shell or template literal."""
    validate_utf8_text(patch)
    if not is_raw_patch(patch) or not _PATCH_END.search(patch):
        raise ValueError("Raw file edit requires complete Begin Patch and End Patch lines.")
    return "text(await tools.apply_patch(" + json.dumps(patch, ensure_ascii=True) + "));"


def configure_code_mode(translated, registry, custom):
    """Expose request-local model affordances for existing host capabilities only."""
    functions = {tool["function"]["name"]: tool["function"] for tool in translated.get("tools", [])}
    candidates = []
    for alias in custom:
        spec = registry.declarations[alias]
        grammar = (spec.get("format") or {}).get("definition", "")
        desc = spec.get("description") or ""
        # The versioned freeform grammar is also present with overridden descriptions.
        if (("pragma_source: PRAGMA_LINE NEWLINE SOURCE" in grammar and "// @exec:" in grammar.replace("\\/", "/"))
                or (registry.identities[alias][2] == "exec" and "JavaScript" in desc and "ALL_TOOLS" in desc)):
            candidates.append(alias)
    if len(candidates) != 1:
        return
    alias = candidates[0]
    # Delivery describes the host catalog even when this turn suppresses exec.
    registry.code_mode_delivery = True
    choice = translated.get("tool_choice")
    if (choice == "none" or alias not in functions or
            (isinstance(choice, dict) and choice["function"]["name"] != alias)):
        return
    registry.code_mode_exec = alias
    desc = registry.declarations[alias].get("description") or ""
    registry.code_mode_discovery = "ALL_TOOLS" in desc
    namespace = registry.identities[alias][1]
    for name, f in functions.items():
        if (registry.identities[name] == ("function_call", namespace, "wait")
                and "cell_id" in f.get("parameters", {}).get("properties", {})):
            registry.code_mode_wait = name
    registry.code_mode_shell = _shell_properties(desc)
    patch_desc = desc if registry.patch_update is None else registry.patch_update
    registry.code_mode_patch = (_patch_available(patch_desc) and "apply_patch" not in registry.identities)
    if registry.code_mode_patch:
        # The real client owns only exec. This model-visible alias is translated
        # into that exact declared wire identity before any item is published.
        # Do not introduce an alternative when the client forced a named tool.
        if choice in (None, "auto", "required"):
            registry.code_mode_patch_alias = "apply_patch"
            translated["tools"].append({"type": "function", "function": {
                "name": "apply_patch",
                "description": (
                    "Edit workspace text files using the native Codex host. Prefer this tool for text edits. "
                    "Supply one literal patch in input, starting with *** Begin Patch and ending with *** End Patch. "
                    "No JSON quoting inside the input, no Markdown fences, no JavaScript or shell commands. "
                    "Use + and - lines for changes; use *** Add File: or *** Update File: headers. "
                    "Read the target first when its contents are unknown. Inspect the result, verify once, then finish. "
                    "Do not repeat a possibly applied patch without checking the file. "
                    "Example input:\\n*** Begin Patch\\n*** Update File: config.txt\\n@@\\n-old\\n+new\\n*** End Patch"
                ).replace("\\n", "\n"),
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}},
                               "required": ["input"], "additionalProperties": False}}})
        functions[alias]["description"] += (
            "\nFor workspace text edits use the separate apply_patch tool when present. "
            "Do not generate PowerShell here-strings, shell file writes or JavaScript patch wrappers. "
            "Use JavaScript for other host operations, such as reading files. "
            "If a named tool choice restricts you to this tool, you may send a complete literal patch "
            "starting with *** Begin Patch and ending with *** End Patch in the single input parameter. "
            "Inspect the result and verify the file; never retry a possibly applied edit without readback.")
    if registry.shell_update is not None:
        registry.code_mode_shell = _shell_properties(registry.shell_update)
    # A declared direct tool has priority, even if a choice filter excludes it.
    if "exec_command" in registry.declarations:
        registry.code_mode_shell = None


def _validate_source(source):
    if not isinstance(source, str) or not source.strip():
        raise ValueError("The Code Mode tool requires nonempty JavaScript source.")
    validate_utf8_text(source)
    first, _, rest = source.partition("\n")
    first = first.lstrip()
    if not first.startswith("// @exec:"):
        return
    try:
        options = json_arguments(first[len("// @exec:"):])
    except ValueError:
        raise ValueError("The first-line exec pragma must contain a JSON object.") from None
    if not rest.strip() or options.keys() - {"yield_time_ms", "max_output_tokens"}:
        raise ValueError("The exec pragma requires supported options and JavaScript on subsequent lines.")
    for value in options.values():
        if value is not None and (type(value) is not int or not 0 <= value <= 2**53 - 1):
            raise ValueError("Exec pragma limits must be nonnegative safe integers.")


def normalize_code_mode_calls(calls, registry):
    """Translate only exact legacy shell operations. Keep native calls byte-for-byte."""
    exec_name = registry.code_mode_exec
    if not exec_name:
        return calls
    normalized = []
    for call in calls:
        f = call["function"]
        name = f["name"]
        if name == registry.code_mode_patch_alias and registry.code_mode_patch_alias:
            args = json_arguments(f["arguments"])
            if set(args) != {"input"} or not isinstance(args["input"], str):
                raise ValueError("Native apply_patch takes one literal string input.")
            source = patch_source(args["input"])
            normalized.append(dict(call, function={"name": exec_name, "arguments": json.dumps({"input": source})}))
            continue
        if name != exec_name and (name != "exec_command" or not registry.code_mode_shell):
            normalized.append(call)
            continue
        args = json_arguments(f["arguments"])
        if name == exec_name and "input" in args:
            if set(args) != {"input"}:
                raise ValueError("JavaScript input must be the only argument.")
            if is_raw_patch(args["input"]):
                if not registry.code_mode_patch:
                    raise ValueError("Native host apply_patch is not advertised; use an available tool.")
                source = patch_source(args["input"])
                normalized.append(dict(call, function={"name": exec_name, "arguments": json.dumps({"input": source})}))
                continue
            _validate_source(args["input"])
            normalized.append(call)
            continue
        if not registry.code_mode_shell or not isinstance(args.get("cmd"), str) or not args["cmd"].strip():
            raise ValueError("Use the advertised JavaScript tool with one raw input parameter.")
        registry.validate_shell(args)
        source = "text(await tools.exec_command(" + json.dumps(args, ensure_ascii=True, allow_nan=False) + "));"
        normalized.append(dict(call, function={"name": exec_name, "arguments": json.dumps({"input": source})}))
    return normalized


def retry_guidance(registry, translated, reason):
    """Ephemeral, value-free feedback from the failed validation."""
    names = ", ".join(t["function"]["name"] for t in translated.get("tools", []))
    note = "The previous generation was rejected before dispatch. " + reason + " " + validation_recovery(reason)
    choice = translated.get("tool_choice")
    if choice == "none":
        return note + " Respond with ordinary text."
    if isinstance(choice, dict):
        note += " The requested tool is " + choice["function"]["name"] + "."
    elif names:
        note += " Available top-level tools: " + names + "."
    if registry.code_mode_exec:
        note += " Call " + registry.code_mode_exec + " with just input containing raw JavaScript. Use the declared nested signatures."
        if registry.code_mode_patch:
            note += (" For text edits call apply_patch with a complete literal Begin Patch/End Patch input."
                     if registry.code_mode_patch_alias else
                     " For text edits send a complete literal Begin Patch/End Patch input.")
            note += " No shell escaping or Markdown fences."
        if registry.code_mode_shell:
            note += ' For shell commands, use text(await tools.exec_command({cmd:"..."})).'
    return note
