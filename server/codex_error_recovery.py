"""Bounded advisory recovery for Codex client-owned tool outcomes."""
import json
import os
import re

MAX_TEXT = 32768
MAX_HISTORY = 96
MAX_RESULTS = 8

ACTIONS = {
    "invalid_arguments": "Correct the affected arguments using the actual current tool schema (required fields and types); never invent parameters.",
    "invalid_javascript": "Correct the affected JavaScript using the current host declarations. Check whether earlier statements already executed before retrying.",
    "patch_failure": "Read back the affected file to establish whether the edit applied. Use an advertised native file-editing operation with literal patch input, not another shell escaping workaround.",
    "output_limit": "Retain confirmed progress; checkpoint through the existing client workflow where available. Continue in smaller steps or request narrower output. Do not rerun completed work.",
    "cell_running": "Poll the existing Code Mode cell using its exact returned cell ID and the advertised wait tool. Do not execute the script again or terminate it just because it yielded.",
    "process_running": "Poll the existing process using its exact returned session ID and the advertised process polling operation. Do not start another process.",
    "operation_running": "Use the supported client status or wait operation and returned identity if available; otherwise report the pending state. Do not duplicate the operation.",
    "port_occupied": "Identify the existing listener and its ownership using authorized read-only operations. Do not kill it, change ports, or restart services without authorization.",
    "tool_unavailable": "Consult the current declared tool catalog or advertised discovery operation for a supported alternative. Never infer availability from examples or fabricate names.",
    "policy_rejection": "The client rejected the command under its execution policy. A CreateProcess rejection means that command did not start; earlier JavaScript statements or other parallel calls may already have run. This is not a PowerShell syntax or Windows ACL error. Full filesystem access does not disable command policy. Use only the client\'s normal approval path when offered. If approvals are unavailable, report the blocked action and ask the user to review the effective client approval policy and applicable rules; never retry by changing shell, flags, aliases, wrapper, or execution tool to evade the rejection. Do not claim success.",
    "permission_denied": "Respect the permission and sandbox boundary. Use only the normal client approval mechanism if appropriate and available; otherwise report the blocker. Do not switch tools or paths to bypass the denial.",
    "subagent_failed": "Use the returned agent identity and status to diagnose the cause. Inspect confirmed work and resume or follow up with the same agent if supported; do not duplicate work or repeatedly spawn replacements.",
    "host_rejection": "The host tool rejected the operation. Read the actual rejection and the latest confirmed result; correct the inputs or prerequisite rather than guessing, repeating the same call or fabricating success.",
    "transient_failure": "The tool reported a transient failure. Respect its retry or backoff instructions and check the actual pending operation before a bounded retry; do not duplicate side effects.",
    "unknown_failure": "Inspect the actual failure and confirmed effects before choosing the next action. Never assume success or retry the same failed operation unchanged.",
}

# Only examine these patterns in failure evidence or recognized host envelopes,
# not arbitrary successful stdout, user input, or historical file contents.
POLICY_MARKER = r"\b(?:blocked by policy|approval required by policy|(?:command|execution) (?:was )?(?:blocked|rejected|forbidden) by (?:the )?(?:execution |command )?policy)\b"
POLICY_HOST_ERROR = re.compile(r"\A(?:(?:Error|Script error):\s*)*(?:exec_command failed:\s*|CreateProcess\b|Rejected\(|rejected:\s*|blocked by policy\b|approval required by policy\b|(?:command|execution) (?:was )?(?:blocked|rejected|forbidden) by )", re.I)
PATTERNS = tuple((kind, re.compile(pattern, re.I)) for kind, pattern in (
    ("policy_rejection", POLICY_MARKER),
    ("permission_denied", r"\b(?:permission denied|access (?:is )?denied|permissionerror|eacces|eperm|sandbox(?:ed)? (?:denied|violation)|(?:approval|permission) (?:was )?(?:denied|rejected)|not authorized|unauthorized|forbidden|user rejected)\b"),
    ("port_occupied", r"\b(?:eaddrinuse|address already in use|port (?:\d+ )?(?:is )?already (?:in use|occupied)|only one usage of each socket address)\b"),
    ("patch_failure", r"\b(?:apply_patch|apply patch|patch)\b[^\n]{0,180}\b(?:failed|failure|invalid|escaping|escape|truncated|expected|requires|does not apply)\b|\b(?:failed to (?:apply|parse) (?:the )?patch|invalid patch|patch does not apply|expected \*\*\* (?:begin|end) patch)\b|--codex-run-as-apply-patch"),
    ("invalid_arguments", r"\b(?:failed to parse (?:function |tool )?arguments|invalid (?:tool |function )?(?:arguments|params|parameters)|arguments? (?:must|violate|invalid)|missing (?:required )?(?:field|argument|parameter)|unknown (?:field|parameter)|additional properties|schema validation|invalid type:|duplicate json argument|nonfinite json argument)\b"),
    ("tool_unavailable", r"\b(?:unknown tool|tool (?:is )?(?:unavailable|not found|not registered|not enabled|not supported)|no such tool|unrecognized tool|unsupported tool|(?:tool|method) [^\n]{1,100} (?:is unavailable|not found|not registered|is not a function))\b"),
    ("invalid_javascript", r"\b(?:syntaxerror|referenceerror|typeerror|invalid javascript|unexpected token|unterminated (?:string|template)|javascript syntax error)\b"),
    ("output_limit", r"\b(?:max_output_tokens|output limit (?:reached|exceeded)|output (?:was )?truncated|truncated output|token limit (?:reached|exceeded))\b"),
    ("subagent_failed", r"\b(?:subagent|sub-agent|agent|worker)\b[^\n]{0,100}\b(?:failed|errored|not found|crashed|terminated)\b"),
    ("transient_failure", r"\b(?:temporarily unavailable|rate limit(?:ed| exceeded)?|timed out|timeout|connection reset|service unavailable|HTTP (?:429|502|503|504))\b"),
    ("host_rejection", r"\b(?:rejected:\s*|(?:operation|request|call|tool) (?:was )?rejected\b|wrong step or receipt\b)"),
))
CODES = {key: key for key in ACTIONS}
CODES.update(invalid_params="invalid_arguments", invalid_tool_arguments="invalid_arguments",
             syntax_error="invalid_javascript", patch_escaping_failure="patch_failure",
             max_output_tokens="output_limit", output_limit_reached="output_limit",
             output_truncated="output_limit", eaddrinuse="port_occupied", address_in_use="port_occupied",
             unknown_tool="tool_unavailable", tool_not_found="tool_unavailable",
             policy_denied="policy_rejection", blocked_by_policy="policy_rejection",
             command_policy_denied="policy_rejection", command_policy_rejected="policy_rejection",
             access_denied="permission_denied", sandbox_denied="permission_denied",
             eacces="permission_denied", eperm="permission_denied", agent_failed="subagent_failed")

# Pinned Codex 0.174.0: core/src/tools/code_mode/output.rs and
# core/src/tools/context.rs. Require the actual headers, not loose substrings.
CODE_HEADER = re.compile(r"\A(Script (?:completed|failed|terminated|running with cell ID [^\r\n]{1,128}))\r?\nWall time [^\r\n]{1,200} seconds(?: \([^\r\n]{1,200}\))?\r?\nOutput:\r?\n?")
SHELL_HEADER = re.compile(r"\A(?:Chunk ID: [^\r\n]{1,128}\r?\n)?Wall time: [^\r\n]{1,40} seconds\r?\n((?:[^\r\n]{1,200}\r?\n){0,3})Output:\r?\n?")
RUNNING = re.compile(r"(?m)^Process running with session ID [0-9]+\r?$")
EXIT = re.compile(r"(?m)^Process exited with code (-?[0-9]{1,12})\r?$")
TRUNCATED = re.compile(r"\A(?:Warning: truncated output \(original token count: [0-9]+\)|Output (?:was )?truncated\b)", re.I)
HOST_ERROR = re.compile(r"\A(?:Error:\s*|Script error:\s*)?(?:failed to parse (?:function |tool )?arguments|invalid (?:tool |function )?(?:arguments|params|parameters)|unknown tool\b|tool (?:is )?(?:unavailable|not found)|permission denied\b|access (?:is )?denied\b|PermissionError\b|sandbox denied\b|approval (?:was )?denied\b|SyntaxError\b|ReferenceError\b|TypeError\b|invalid patch\b|apply_patch (?:failed|verification failed)|--codex-run-as-apply-patch|subagent failed\b|agent not found\b)", re.I)
SHELL = {"shell", "shell_command", "exec_command", "local_shell", "write_stdin"}
AGENTS = {"spawn_agent", "wait_agent", "resume_agent", "send_input", "send_message",
          "list_agents", "close_agent", "followup_task", "interrupt_agent"}
CODE = {"exec", "wait"}
KNOWN = SHELL | AGENTS | CODE | {"apply_patch", "tool_search"}


def bounded(text):
    if not isinstance(text, str):
        return ""
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT // 2] + "\n" + text[-MAX_TEXT // 2:]


def parts_of(content):
    if isinstance(content, str):
        return [bounded(content)]
    if not isinstance(content, list):
        return []
    parts, remaining = [], MAX_TEXT
    for part in content[:16]:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        value = part.get("text")
        if isinstance(value, str) and remaining > 0:
            value = bounded(value)[:remaining]
            parts.append(value)
            remaining -= len(value)
    return parts


def object_of(text):
    if len(text) > MAX_TEXT or not text.lstrip().startswith("{"):
        return None
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def failure(text, name=None, code=None):
    if isinstance(code, str) and code.lower() in CODES:
        return CODES[code.lower()]
    for kind, pattern in PATTERNS:
        if pattern.search(text):
            return kind
    if name == "apply_patch":
        return "patch_failure"
    if name in AGENTS:
        return "subagent_failed"
    return "unknown_failure"


def failed(state):
    return (state.get("success") is False
            or state.get("status") in ("failed", "error", "cancelled", "incomplete")
            or (type(state.get("exit_code")) is int and state["exit_code"] != 0))


def structured(value, name, explicit_failure=False):
    if not isinstance(value, dict):
        return None
    # Actual nested UnifiedExecCodeModeResult schema.
    if (name in SHELL | CODE and type(value.get("wall_time_seconds")) in (int, float)
            and isinstance(value.get("output"), str)):
        if type(value.get("session_id")) is int and value.get("exit_code") is None:
            return "process_running"
        if type(value.get("exit_code")) is int and value["exit_code"] != 0:
            return failure(bounded(value["output"]), "exec_command")
        if TRUNCATED.match(value["output"][:256]):
            return "output_limit"
        return None
    if name in AGENTS | CODE:
        status = value.get("status")
        # WaitAgentResult.status maps agent IDs to AgentStatus values.
        if isinstance(status, dict) and type(value.get("timed_out")) is bool:
            if any((isinstance(v, dict) and "errored" in v) or
                   (isinstance(v, str) and v in ("errored", "failed", "not_found"))
                   for v in list(status.values())[:MAX_RESULTS]):
                return "subagent_failed"
        if name in AGENTS and isinstance(status, dict) and "errored" in status:
            return "subagent_failed"
    error = value.get("error")
    if explicit_failure or value.get("isError") is True or failed(value):
        code = error.get("code") if isinstance(error, dict) else value.get("code")
        if type(code) is int and code == -32602:
            return "invalid_arguments"
        msg = error.get("message") if isinstance(error, dict) else error
        # JSON serialization may contain arbitrary client data; it is used only
        # for classification and is never returned or logged.
        detail = bounded(msg) if isinstance(msg, str) else bounded(json.dumps(value, ensure_ascii=False))
        return failure(detail, name, code)
    return None


def classify_result(message, name):
    """Return a stable category or None; never return raw result values."""
    parts = parts_of(message.get("content"))
    text = bounded("\n".join(parts))
    state = message.get("_qe_codex_result_state") or {}
    is_failed = failed(state)
    explicit_success = state.get("success") is True or state.get("exit_code") == 0
    if not is_failed and state.get("status") in ("queued", "in_progress"):
        if name in SHELL and RUNNING.search(text):
            return "process_running"
        if name in CODE and CODE_HEADER.match(text) and text.startswith("Script running with cell ID "):
            return "cell_running"
        return "operation_running"
    if name in CODE:
        header = CODE_HEADER.match(text)
        if header:
            status = header[1]
            payload = text[header.end():].lstrip("\n")
            if status.startswith("Script running with cell ID "):
                return "cell_running"
            if status == "Script failed":
                # The pinned client appends a separate Script error text part.
                error = re.split(r"(?m)^Script error:\r?$", payload, maxsplit=1)
                return failure(error[-1], name)
            if status == "Script terminated":
                return "unknown_failure"
            # A completed cell can print an unsuccessful nested tool result.
            for part in [payload, *parts[1:]]:
                category = structured(object_of(part.strip()), name)
                if category:
                    return category
            if TRUNCATED.match(payload):
                return "output_limit"
            return failure(payload, name) if is_failed else None
    if name in SHELL:
        header = SHELL_HEADER.match(text)
        if header:
            fields, payload = header[1], text[header.end():]
            if RUNNING.search(fields) and not EXIT.search(fields):
                return "process_running"
            exit_match = EXIT.search(fields)
            if is_failed or (exit_match and int(exit_match[1]) != 0):
                return failure(payload, name)
            return "output_limit" if TRUNCATED.match(payload) else None
    category = structured(object_of(text.strip()), name, is_failed)
    if category:
        return category
    if is_failed:
        return failure(text, name)
    if explicit_success:
        return None
    # Client RespondToModel errors may have no explicit failure metadata.
    # Match the actual host envelope, not a successful shell/JS stdout excerpt.
    if name in SHELL | CODE and POLICY_HOST_ERROR.match(text) and re.search(POLICY_MARKER, text, re.I):
        return "policy_rejection"
    if name in KNOWN and HOST_ERROR.match(text):
        return failure(text, name)
    return None


def recovery_guidance(messages, registry, *, categories=None):
    """Append ephemeral advice; optionally collect sanitized categories for telemetry."""
    if os.getenv("QE_CODEX_ERROR_RECOVERY", "1") == "0":
        return None
    recent = messages[-MAX_HISTORY:]
    calls = {}
    for message in recent:
        for call in message.get("tool_calls") or []:
            alias = call.get("function", {}).get("name")
            if isinstance(alias, str):
                identity = registry.identities.get(alias)
                calls[call.get("id")] = identity[2] if identity else alias
    results, seen = [], set()
    for message in reversed(recent):
        role = message.get("role")
        if role in ("developer", "system"):
            continue
        if role != "tool":
            break
        cid = message.get("tool_call_id")
        if not isinstance(cid, str) or cid in seen:
            continue
        seen.add(cid)
        if cid in calls:
            results.append((message, calls[cid]))
        if len(results) >= MAX_RESULTS:
            break
    notes = []
    for message, name in reversed(results):
        category = classify_result(message, name)
        if category is None:
            continue
        if categories is not None:
            categories.add(category)
        position = message.get("_qe_codex_result_position")
        label = ("Parallel result " + str(position) + ": "
                 if type(position) is int and 1 <= position <= 1000 else "")
        note = label + category + " — " + ACTIONS[category]
        if note not in notes:
            notes.append(note)
    if not notes:
        return None
    return ("QEngine recovery guidance (advisory; the original client results remain authoritative):\n"
            + "\n".join(notes)
            + "\nUse only currently available tools within the requested tool choice and permissions. "
              "Do not retry an unchanged failure; if no authorized recovery remains, report the actual blocker.")


def validation_recovery(reason):
    """Validation failed before dispatch; there were no host effects."""
    category = failure(bounded(reason))
    if category == "unknown_failure":
        category = "invalid_arguments"
    if category == "patch_failure":
        return "Correct the literal patch input using the declared file-editing operation; no prior host edit was dispatched."
    if category == "invalid_javascript":
        return "Correct the JavaScript input and its declared envelope; no prior host script was dispatched."
    return ACTIONS[category]
