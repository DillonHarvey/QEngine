"""Qwen's native function envelope, as emitted by its chat template.

A Responses call is an atomic batch. A truncated last parameter or call must
invalidate the whole batch, even when the preceding calls were complete. The
outer tool markers are token identities supplied by Detok. Parameter markup is
ordinary text, so standalone delimiter lines inside a raw value are reserved.
"""
import json
import math
import re

from content_markers import OUT_MARK, mark, unmark


class EnvelopeError(ValueError):
    """Fixed, safe-to-log error category. Never includes generated arguments."""


_NAME = r"[^\s<>=]+"
_FUNCTION = re.compile(r"\s*<function=(" + _NAME + r")>")
_PARAM = re.compile(r"\s*<parameter=(" + _NAME + r")>")
_RESERVED = re.compile(r"(?m)^[ \t]*(?:<parameter=[^>\n]+>|</?function(?:=[^>\n]+)?>|</parameter>)[ \t]*\r?$")
_WS = re.compile(r"\s*")
_END_PARAM = {nl: re.compile(re.escape(nl) + r"</parameter>(?=\s*(?:<parameter=|</function>|$))")
              for nl in ("\n", "\r\n")}


def _reject_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise EnvelopeError("duplicate key in JSON argument")
        obj[key] = value
    return obj


def _nonfinite(_):
    raise EnvelopeError("non-finite number in JSON argument")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise EnvelopeError("non-finite number in JSON argument")
    return number


def _typed_value(value, schema):
    kind = schema.get("type") if isinstance(schema, dict) else None
    if kind == "string":
        return value
    try:
        return json.loads(value, object_pairs_hook=_reject_duplicates, parse_constant=_nonfinite,
                          parse_float=_finite_float)
    except json.JSONDecodeError:
        if kind and "string" not in (kind if isinstance(kind, list) else [kind]):
            raise EnvelopeError("invalid JSON for a typed argument") from None
        return value
    except EnvelopeError:
        raise
    except (ValueError, RecursionError):
        raise EnvelopeError("JSON argument exceeds decoder limits") from None


def parse_body(block, schemas):
    """Read exactly one complete function body. Remove only its framing newlines."""
    fn = _FUNCTION.match(block)
    if not fn:
        raise EnvelopeError("missing function header")
    name = fn[1]
    props = schemas.get(name, {}).get("properties") or {}
    args = {}
    pos = fn.end()
    while True:
        pos = _WS.match(block, pos).end()
        if block.startswith("</function>", pos):
            if block[pos + len("</function>"):].strip():
                raise EnvelopeError("trailing data after function")
            return {"name": name, "arguments": args}
        pm = _PARAM.match(block, pos)
        if not pm:
            raise EnvelopeError("incomplete or malformed function body")
        key = pm[1]
        if key in args:
            raise EnvelopeError("duplicate parameter")
        pos = pm.end()
        newline = next((nl for nl in ("\r\n", "\n") if block.startswith(nl, pos)), "")
        if newline:
            pos += len(newline)
            # With a multiline parameter only a delimiter occupying its own line
            # closes the value. Inline JavaScript strings like "</parameter>" survive.
            end = _END_PARAM[newline].search(block, pos)
            if not end:
                raise EnvelopeError("missing parameter terminator")
            value = block[pos:end.start()]
            pos = end.end()
        else:
            end = block.find("</parameter>", pos)
            if end < 0:
                raise EnvelopeError("missing parameter terminator")
            value = block[pos:end]
            pos = end + len("</parameter>")
        if _RESERVED.search(value):
            raise EnvelopeError("ambiguous delimiter line in parameter")
        args[key] = _typed_value(value, props.get(key, {}))


def parse_batch(text, schemas):
    """Parse consecutive real tool markers without accepting a partial prefix."""
    marked = OUT_MARK in text
    start = mark("<tool_call>") if marked else "<tool_call>"
    stop = mark("</tool_call>") if marked else "</tool_call>"
    calls = []
    pos = _WS.match(text).end()
    while pos < len(text):
        if not text.startswith(start, pos):
            raise EnvelopeError("unexpected data between tool calls")
        pos += len(start)
        end = text.find(stop, pos)
        if end < 0 or text.find(start, pos, end) != -1:
            raise EnvelopeError("incomplete or ambiguous tool call")
        calls.append(parse_body(unmark(text[pos:end]), schemas))
        pos = _WS.match(text, end + len(stop)).end()
    if not calls:
        raise EnvelopeError("missing tool call")
    return calls


def tool_schemas(tools, exec_name=None, shell=None):
    schemas = {}
    for tool in tools or []:
        fn = tool.get("function", tool)
        schemas[fn["name"]] = fn.get("parameters") or {}
    if shell and exec_name in schemas:
        # Only for parsing legacy values, never for prompt rendering or grammar.
        # Preserve the shell's exact string "true", "123", or "null".
        schemas.setdefault("exec_command", {"properties": shell})
        schema = schemas[exec_name]
        schemas[exec_name] = {**schema, "properties": {**shell, **schema.get("properties", {})}}
    return schemas

def prompt_tools(tools, exec_name, shell=None, wait=None, discovery=False):
    """Qwen4 uses its checkpoint template. Carry Code Mode guidance in the tool it renders."""
    guidance = ("Use the native function envelope with exactly <parameter=input> and raw JavaScript between its"
                " framing newlines. Keep envelope delimiters off standalone lines. Invoke nested tools by their"
                " advertised names and arguments. Return results with the advertised host helpers.")
    if any(t["function"]["name"] == exec_name and
           "As a special input form" in t["function"].get("description", "") for t in tools):
        guidance += (" Exception: for native file edits use the advertised raw Begin Patch/End Patch "
                     "input form instead of JavaScript. Do not add fences or escape file contents.")
    if shell:
        guidance += ' Example input: text(await tools.exec_command({cmd: "hostname"}));'
        guidance += ' For independent operations use Promise.all and text(results).'
    if discovery:
        guidance += ' For discovery use text(ALL_TOOLS.filter(t => /repository/i.test(t.name))).'
    if wait:
        guidance += " When a cell yields, call " + wait + " with the returned cell_id."
    rendered = []
    for tool in tools:
        fn = tool["function"]
        if fn["name"] == exec_name:
            fn = {**fn, "description": (fn.get("description") or "") + "\n\n" + guidance}
            tool = {**tool, "function": fn}
        rendered.append(tool)
    return rendered
