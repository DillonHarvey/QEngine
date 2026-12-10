"""Request-local Codex repetition evidence. Never execute or rewrite tools."""
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import os
import re

from codex_guard import repeated_progress_count
from codex_commentary import is_generic
from codex_error_recovery import ACTIONS, CODE_HEADER, TRUNCATED, classify_result

MAX_MESSAGES = 256
MAX_BATCHES = 48
MAX_CALLS = 8
MAX_BATCH_CHARS = 128 * 1024
MAX_TOTAL_CHARS = 2 * 1024 * 1024
_THRESHOLDS = (3, 6, 12, 24, 48)
_SUPPRESSED_CAPTION = object()  # internal server-history evidence, never rendered
KINDS = ("command", "read", "test", "failed_edit", "failed_agent",
         "resolved_investigation", "commentary", "reasoning")
_GUIDANCE = {
    "command": "The same command or tool strategy returned unchanged evidence. Reuse that result; change the strategy only to answer a specific remaining uncertainty.",
    "read": "The same read or investigation returned unchanged content. Use the evidence already obtained instead of rereading it; refresh only if it may have changed.",
    "test": "The same test returned unchanged evidence without an observed intervening change. If it passed, use that verification. If it failed, diagnose or make a targeted change before rerunning. Repeated sampling for a flaky test is legitimate.",
    "failed_edit": "Several edit attempts against the same target failed with the same result or cause. Check actual file state and the host error before another edit; correct the cause or use a supported alternative. Never assume a failed patch was atomic.",
    "failed_agent": "Agent operations repeatedly failed with the same cause. Address the shared blocker or revise the delegation strategy before spawning or resending more work.",
    "resolved_investigation": "A matching plan step was marked complete and the investigation still returns the same evidence. Reuse verification unless new evidence reopens that step.",
    "commentary": "Avoid repeating generic progress narration; keep updates concise and describe only new evidence or the next concrete action.",
    "reasoning": "Recent reasoning revisits the same evidence and action. Focus on the remaining uncertainty and choose a materially different action only if needed.",
}


@dataclass(frozen=True)
class Report:
    findings: tuple = ()
    polling: bool = False

    @property
    def note(self):
        if not self.findings:
            return None
        clauses = ["%s (%d matching turns)" % (_GUIDANCE[kind], count)
                   for kind, count in self.findings]
        escalation = (" Prior guidance has not resolved the repetition. Identify the remaining "
                      "uncertainty and choose a different authorized strategy or report the specific blocker."
                      if any(count >= 6 and kind not in ("commentary", "reasoning")
                             for kind, count in self.findings) else "")
        if any(kind == "commentary" and count >= 6 for kind, count in self.findings):
            escalation += (" Repeated low-information narration persists. When the next "
                           "action is clear, emit the valid tool call directly without a preamble. "
                           "Keep substantive updates and meaningful blockers.")
        return ("QEngine workflow guidance: " + " ".join(clauses) + escalation
                + " Continue necessary polling, debugging, requested repeated tests, "
                  "or verification if justified. Do not terminate useful work or claim "
                  "completion without evidence. Respect client approval and permission boundaries. "
                  "Follow the user's requirements and repository instructions.")


def enabled():
    return os.environ.get("QE_CODEX_REPETITION_GUIDANCE", "1") != "0"


def _digest(value):
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _text(value, cap=MAX_BATCH_CHARS):
    if isinstance(value, str):
        return value if len(value) <= cap else None
    if isinstance(value, list) and len(value) <= 128:
        parts, remaining = [], cap
        for part in value:
            if (not isinstance(part, dict) or part.get("type") not in ("text", "output_text", "input_text")
                    or not isinstance(part.get("text"), str) or len(part["text"]) > remaining):
                return None
            parts.append(part["text"])
            remaining -= len(part["text"])
        return "\n".join(parts) if remaining >= len(parts) else None
    return None


def _arguments(raw):
    if not isinstance(raw, str) or len(raw) > MAX_BATCH_CHARS:
        return None
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except (ValueError, RecursionError):
        return None


# A deliberately small literal subset of native JS wrappers, never executed.
_JS_CALL = re.compile(r"\A\s*text\(\s*await\s+tools\.([A-Za-z_]\w*)\s*\(([\s\S]*)\)\s*\)\s*;?\s*\Z")
_JS_ASSIGN = re.compile(
    r"\A\s*(?:const|let)\s+([A-Za-z_]\w*)\s*=\s*await\s+tools\.([A-Za-z_]\w*)\s*"
    r"\(([\s\S]*)\)\s*;\s*text\(\s*\1(?:\.output)?\s*\)\s*;?\s*\Z")
_JS_KEYS = re.compile(r'"(?:\\.|[^"\\])*"|([A-Za-z_]\w*)(?=\s*:)')
_SIMPLE_TOOLS = frozenset(("exec_command", "apply_patch", "spawn_agent", "send_input",
                           "resume_agent", "close_agent", "wait_agent", "update_plan",
                           "read_file", "write_stdin", "wait"))


def _unwrap(source):
    if not isinstance(source, str) or len(source) > MAX_BATCH_CHARS:
        return None
    match = _JS_CALL.fullmatch(source)
    if match:
        name, literal = match.groups()
    else:
        match = _JS_ASSIGN.fullmatch(source)
        if not match:
            return None
        _, name, literal = match.groups()
    if name not in _SIMPLE_TOOLS and not (name.startswith("mcp__") and len(name) <= 128):
        return None
    # Quote bare keys outside double-quoted strings. Expressions and multiple
    # calls remain opaque. Do not interpret arbitrary JS or rewrite input.
    literal = _JS_KEYS.sub(lambda m: '"' + m[1] + '"' if m[1] else m[0], literal)
    try:
        value = json.loads(literal)
    except (ValueError, RecursionError):
        return None
    if name == "apply_patch" and isinstance(value, str):
        return name, {"input": value}
    return (name, value) if isinstance(value, dict) else None


_SHELL = frozenset(("shell", "bash", "exec_command", "shell_command", "run_command", "terminal"))
_READ = frozenset(("read_file", "read_text_file", "list_files", "list_directory", "search_files", "grep"))
_EDIT = frozenset(("apply_patch", "edit_file", "write_file", "replace_file", "delete_file", "create_file"))
_AGENT = frozenset(("spawn_agent", "send_input", "resume_agent", "close_agent", "wait_agent", "get_agent_status"))
_WAIT = frozenset(("wait", "poll", "poll_status", "wait_for_job", "wait_agent", "get_agent_status",
                   "get_process_status", "list_agents", "list_processes", "get_job_status", "check_status"))
_PATH = r'(?:\"[^\"\r\n]+\"|[A-Za-z0-9_./\\:\-]+)'
_CAT = re.compile(r"cat\s+(?:--\s+)?(" + _PATH + r")\Z")
_GET_CONTENT = re.compile(r"Get-Content\s+(?:-LiteralPath\s+)?(" + _PATH + r")(?:\s+-Raw)?\Z", re.I)
_TEST = re.compile(r"(?:pytest|python(?:3)?\s+-m\s+(?:pytest|unittest)|"
                   r"python(?:3)?\s+tests[/\\]test_[\w.-]+\.py|ctest|cargo\s+test|"
                   r"(?:npm|pnpm|yarn)\s+test|go\s+test|dotnet\s+test)(?:\s+.*)?\Z")
_INSPECT = re.compile(r"(?:rg|grep|Select-String|ls|dir|Get-ChildItem|git\s+(?:status|diff|log|show|ls-files))"
                      r"(?:\s+.*)?\Z", re.I)
_POLL_COMMAND = re.compile(r"(?:sleep|Start-Sleep|watch|Get-Process|ps|"
                           r"tail\s+-f|gh\s+run\s+(?:watch|view)|"
                           r"Get-Job|Wait-Job|Get-Service)(?:\s+.*)?\Z", re.I)
_PATCH_PATH = re.compile(r"(?m)^\*\*\* (?:Add File|Update File|Delete File|Move to): ([^\r\n]+)")
_UNSAFE_SHELL = re.compile(r"[;&|<>\r\n$\x60]")


@dataclass(frozen=True)
class Operation:
    kind: str
    key: str
    target: str = ""
    name: str = ""
    shell: bool = False
    steps: tuple = ()
    code_mode: bool = False


def _operation(call, identities):
    f = call.get("function") or {}
    name, raw = f.get("name"), f.get("arguments")
    args = _arguments(raw)
    if not isinstance(name, str) or args is None:
        return None
    identity = identities.get(name)
    if isinstance(identity, (tuple, list)) and len(identity) == 3:
        name = identity[-1]
    domain = _json(identity) if identity else name
    if name == "exec" and set(args) == {"input"}:
        nested = _unwrap(args["input"])
        if nested:
            name, args = nested
            domain = "host:" + name
    if name in _SHELL:
        args = {k: v for k, v in args.items() if k != "description"}
    try:
        exact = _digest(domain + ":" + _json(args))
    except (ValueError, RecursionError):
        return None
    if name in _AGENT:
        return Operation("agent", exact, name=name)
    if name in _WAIT or (name == "write_stdin" and args.get("chars") == ""):
        return Operation("poll", exact, name=name)
    if name == "update_plan":
        plan = args.get("plan")
        if isinstance(plan, list) and len(plan) <= 64 and all(
                isinstance(p, dict) and isinstance(p.get("step"), str)
                and len(p["step"]) <= 512 and p.get("status") in ("pending", "in_progress", "completed")
                for p in plan):
            return Operation("plan", exact, name=name,
                             steps=tuple(p["step"] for p in plan if p["status"] == "completed"))
    if name in _EDIT:
        patch = args.get("input", args.get("patch"))
        paths = _PATCH_PATH.findall(patch) if isinstance(patch, str) else []
        if not paths:
            path = args.get("path", args.get("file_path"))
            paths = [path] if isinstance(path, str) else []
        scope = {k: args[k] for k in ("workdir", "cwd", "directory") if k in args}
        target = _digest(_json([domain, scope, sorted(set(paths))])) if paths else exact
        return Operation("edit", exact, target, name)
    if name in _READ:
        return Operation("read", exact, name=name)
    if name in _SHELL:
        cmd = args.get("cmd", args.get("command"))
        if isinstance(cmd, str) and len(cmd) <= 8192 and not _UNSAFE_SHELL.search(cmd):
            cmd = cmd.strip()
            scope = {k: v for k, v in args.items() if k not in ("cmd", "command")}
            match = _CAT.fullmatch(cmd) or _GET_CONTENT.fullmatch(cmd)
            if match:
                path = match[1].strip('"')
                if re.fullmatch(r"[A-Za-z0-9_./\\:\-]+", path) and not path.startswith("-"):
                    return Operation("read", _digest(_json(["read", domain, scope, path])), name=name, shell=True)
            if _POLL_COMMAND.fullmatch(cmd):
                return Operation("poll", exact, name=name, shell=True)
            if _TEST.fullmatch(cmd):
                normalized = " ".join(cmd.split()) if not any(q in cmd for q in ("'", '"')) else cmd
                return Operation("test", _digest(_json(["test", domain, scope, normalized])), name=name, shell=True)
            if _INSPECT.fullmatch(cmd):
                return Operation("read", exact, name=name, shell=True)
        return Operation("command", exact, name=name, shell=True)
    return Operation("command", exact, name=name)


_SHELL_HEADER = re.compile(
    r"\A(?:Chunk ID: [A-Za-z0-9_-]+\r?\n)?Wall time: [0-9.]+ seconds?\r?\n"
    r"Process exited with code (-?\d+)\r?\n"
    r"(?:Original token count: \d+\r?\n)?(?:Final output|Output):\r?\n")
_RUNNING = re.compile(r"\A(?:Chunk ID: [A-Za-z0-9_-]+\r?\n)?(?:Wall time: [0-9.]+ seconds?\r?\n)?"
                      r"Process running with session ID \d+(?:\r?\n|\Z)")
_TIME_LINES = (
    (re.compile(r"(?m)^(=+ [^\r\n=]+ in )\d+(?:\.\d+)?s( =+)$"), r"\g<1><elapsed>s\2"),
    (re.compile(r"(?m)^(Ran \d+ tests? in )\d+(?:\.\d+)?s$"), r"\g<1><elapsed>s"),
    (re.compile(r"(?m)^(Total Test time \(real\)\s*=\s*)\d+(?:\.\d+)? sec$"), r"\g<1><elapsed> sec"),
    (re.compile(r"(?m)^(test result: [^\r\n]+; finished in )\d+(?:\.\d+)?s$"), r"\g<1><elapsed>s"),
)
_CAUSES = (
    ("permission", r"permission denied|access (?:is )?denied|os error 5\b|PermissionError\b|WinError 5\b"),
    ("sandbox", r"sandbox (?:denied|violation|restriction)|restricted token"),
    ("patch_context", r"failed to find expected lines|patch does not apply|hunk .*failed|context mismatch"),
    ("invalid_patch", r"invalid patch|patch failed|failed to apply patch"),
    ("file_write", r"failed to write file|file write failed|cannot write file"),
    ("tool_unavailable", r"unknown tool|tool not found|not a function|tool (?:is )?not available"),
    ("environment", r"environment (?:not found|unavailable)|no environment"),
    ("transient", r"rate limit(?:ed| exceeded)?|temporarily unavailable|timed out|timeout|connection reset|"
                  r"service unavailable|\bHTTP (?:429|502|503|504)\b"),
)
_CAUSES = tuple((kind, re.compile(pattern, re.I)) for kind, pattern in _CAUSES)
_INFRA = frozenset(("permission", "sandbox", "tool_unavailable", "environment"))
_PENDING = frozenset(("queued", "in_progress", "pending", "running", "cancelled", "canceled"))


@dataclass(frozen=True)
class Outcome:
    key: str
    failed: bool
    succeeded: bool
    cause: str
    pending: bool


def _outcome(op, message, raw):
    state = message.get("_qe_codex_result_state") or {}
    status, success, exit_code = state.get("status"), state.get("success"), state.get("exit_code")
    pending = status in _PENDING
    payload = raw
    # Only strip recognized host metadata, not arbitrary output or file text.
    header_failed = False
    if op.code_mode:
        header = CODE_HEADER.match(raw)
        if header:
            marker = header[1]
            pending |= marker.startswith("Script running with cell ID ") or marker == "Script terminated"
            header_failed = marker == "Script failed"
            # Codex separates its envelope from text with a blank line.
            # Remove that separator only; nested JSON parsing handles its own whitespace.
            payload = raw[header.end():]
            if payload.startswith("\r\n"):
                payload = payload[2:]
            elif payload.startswith("\n"):
                payload = payload[1:]
    if op.shell:
        raw = payload
        match = _SHELL_HEADER.match(raw)
        if match:
            payload = raw[match.end():]
            if exit_code is None:
                exit_code = int(match[1])
        elif _RUNNING.match(raw):
            pending = True
        elif raw.lstrip().startswith("{"):
            obj = _arguments(raw.strip())
            if (obj and isinstance(obj.get("output"), str)
                    and set(obj) <= {"output", "exit_code", "status", "success", "session_id",
                                     "chunk_id", "wall_time", "wall_time_seconds", "original_token_count", "process_id"}
                    and (type(obj.get("exit_code")) is int or obj.get("session_id") is not None)
                    and any(k in obj for k in ("chunk_id", "wall_time", "wall_time_seconds", "session_id", "process_id"))):
                payload = obj["output"]
                if exit_code is None:
                    exit_code = obj.get("exit_code")
                if success is None:
                    success = obj.get("success")
                if status is None and isinstance(obj.get("status"), str):
                    status = obj["status"]
                pending |= status in _PENDING or (exit_code is None and obj.get("session_id") is not None)
    pending |= bool(TRUNCATED.match(payload[:256]))
    failed = header_failed or status in ("failed", "error", "errored") or success is False or (
        type(exit_code) is int and exit_code != 0)
    succeeded = success is True or type(exit_code) is int and exit_code == 0 or status == "completed"
    if op.kind in ("edit", "agent", "plan") and not pending and (op.code_mode or not succeeded):
        raw = payload
        obj = _arguments(raw.strip()) if raw.lstrip().startswith("{") else None
        if obj and (obj.get("success") is False or obj.get("status") in ("failed", "error", "errored")
                    or isinstance(obj.get("error"), (str, dict)) or obj.get("isError") is True):
            failed = True
        if op.kind == "agent" and obj and isinstance(obj.get("status"), dict):
            statuses = list(obj["status"].values())
            if statuses and all((isinstance(v, dict) and any(k in v for k in ("errored", "failed")))
                                or (isinstance(v, str) and v in ("errored", "failed", "not_found"))
                                for v in statuses):
                failed = True
            else:
                pending = True
        if re.match(r"\s*(?:Error:|Failed to |Patch failed|Invalid patch|PermissionError|Access is denied)", raw, re.I):
            failed = True
        if op.kind == "plan" and raw.strip().lower() in ("plan updated", "plan updated."):
            succeeded = True
    cause = next((kind for kind, pattern in _CAUSES if pattern.search(payload[:16384])), "") if failed else ""
    if op.kind == "test":
        for pattern, replacement in _TIME_LINES:
            payload = pattern.sub(replacement, payload)
    return Outcome(_digest(_json([payload, status, success, exit_code, failed])), failed,
                   succeeded and not failed, cause, pending or cause == "transient")


_WORD = re.compile(r"[a-z0-9_./\\:-]+", re.I)
_FILLER = frozenset(("i", "we", "the", "a", "an", "to", "of", "this", "that", "it", "is", "am", "are",
                    "and", "then", "let", "me", "will", "need", "should", "now", "next", "going", "for"))
_SYNONYMS = {"checking": "check", "checked": "check", "inspect": "check", "inspecting": "check",
             "review": "check", "reviewing": "check", "examine": "check", "examining": "check",
             "investigating": "investigate", "investigation": "investigate", "explore": "investigate",
             "verify": "verify", "verifying": "verify", "confirm": "verify", "confirming": "verify",
             "details": "detail", "issues": "issue", "problems": "issue", "problem": "issue"}


def _signature(value, cap=2000, *, commentary=False):
    if commentary and (value is _SUPPRESSED_CAPTION or is_generic(value)):
        return Counter({"__generic_progress__": 1})
    raw = _text(value, cap)
    if not raw or any(x in raw for x in (chr(96), "<tool_call>", "<function=", "*** Begin Patch")):
        return None
    words = [w.strip(".,:") for w in _WORD.findall(raw.lower())]
    words = [_SYNONYMS.get(w, w) for w in words if w and w not in _FILLER]
    return Counter(words) if len(words) >= 4 else None


def _similar(a, b, threshold=.80):
    if not a or not b:
        return False
    if a == b:
        return True
    overlap = a & b
    if len(overlap) < 4:
        return False
    def important(c):
        return {w for w in c if any(ch.isdigit() for ch in w) or w in ("not", "never", "no")}
    if important(a) != important(b):
        return False
    return 2 * sum(overlap.values()) >= threshold * (sum(a.values()) + sum(b.values()))


def _batches(messages):
    """Collect only correlated batches; ambiguous/partial results are barriers."""
    batches, active, preceding = [], None, None

    def flush():
        nonlocal active
        if active is not None:
            batches.append(active)
        active = None

    for m in messages[-MAX_MESSAGES:]:
        role = m.get("role")
        if role == "user":
            batches, active, preceding = [], None, None
        elif role == "assistant":
            flush()
            calls = m.get("tool_calls") or []
            if calls:
                caption = None if m.get("phase") in ("final_answer", "partial_answer") else (
                    _SUPPRESSED_CAPTION if m.get("_qe_codex_generic_commentary") is True
                    else (m.get("content") or preceding))
                active = [calls, {}, caption, m.get("reasoning_content"), False]
                preceding = None
            else:
                if m.get("phase") == "final_answer":
                    batches = []
                preceding = m.get("content") if m.get("phase") in (None, "commentary") else None
        elif role == "tool":
            preceding = None
            if active is None:
                batches.append(None)
                continue
            cid = m.get("tool_call_id")
            if not isinstance(cid, str) or cid not in {c.get("id") for c in active[0][:MAX_CALLS]}:
                active[4] = True
                continue
            previous = active[1].get(cid)
            if previous and (previous.get("_qe_codex_result_state") or {}).get("status") not in ("queued", "in_progress"):
                active[4] = True
            active[1][cid] = m
        elif role in ("system", "developer"):
            flush()
            batches, preceding = [], None
    flush()
    return batches[-MAX_BATCHES:]


def _observed(batch, identities):
    if not batch:
        return None
    calls, results, caption, reasoning, ambiguous = batch
    if ambiguous or not 1 <= len(calls) <= MAX_CALLS or len(results) != len(calls):
        return None
    observations, size = [], 0
    for c in calls:
        raw_args = (c.get("function") or {}).get("arguments")
        msg = results.get(c.get("id"))
        raw = _text(msg.get("content")) if msg else None
        if raw is None or not isinstance(raw_args, str):
            return None
        size += len(raw) + len(raw_args)
        if size > MAX_BATCH_CHARS:
            return None
        op = _operation(c, identities)
        if op is None:
            return None
        name = c["function"]["name"]
        identity = identities.get(name)
        op = replace(op, code_mode=(identity[-1] if identity else name) == "exec")
        observations.append((op, _outcome(op, msg, raw)))
    return observations, _signature(caption, commentary=True), _signature(reasoning, 4000), size


def repetition_report(messages, identities=None):
    """Evaluate latest completed batch using bounded history, not global state."""
    if not enabled() or not messages or messages[-1].get("role") != "tool":
        return Report()
    identities = identities or {}
    observed, budget = [], MAX_TOTAL_CHARS
    for batch in reversed(_batches(messages)):
        entry = _observed(batch, identities)
        if entry:
            budget -= entry[3]
            if budget < 0:
                break
        observed.append(entry)
    seen, failures, completed, prose = {}, {}, (), []
    command_seen = {}
    findings, polling = {}, False
    commentary_on = os.environ.get("QE_CODEX_PROGRESS_GUIDANCE", "1") != "0"

    def record(kind, count):
        # At a saturated rolling window, avoid adding the same note on every
        # subsequent turn. Use history length for deterministic backoff.
        if count in _THRESHOLDS and (count < MAX_BATCHES or len(messages) % MAX_BATCHES < 2):
            findings[kind] = max(count, findings.get(kind, 0))

    for entry in reversed(observed):
        findings, polling = {}, False
        if entry is None:
            seen.clear()
            failures.clear()
            completed, prose = (), []
            command_seen = {}
            continue
        ops, caption, reasoning, _ = entry
        def waiting(op, out):
            return out.pending or op.kind == "poll" or (
                op.kind == "agent" and op.name in _WAIT and not out.failed)
        polling = any(waiting(op, out) for op, out in ops)
        if polling:
            seen.clear()
            failures.clear()
            completed, prose = (), []
            command_seen = {}
            continue
        # Unknown side effects invalidate stale read/test evidence. A failed
        # edit may be partial, so keep its failure evidence separately.
        changed = any(op.kind not in ("read", "test", "plan") and
                      not (op.kind in ("edit", "agent") and out.failed) for op, out in ops)
        edit_attempt = any(op.kind == "edit" for op, _ in ops)
        new_evidence = any(op.kind in ("read", "test") and op.key in seen
                           and seen[op.key][0] != out.key for op, out in ops)
        if changed or edit_attempt or new_evidence:
            seen.clear()
        if changed or new_evidence:
            failures.clear()
            completed = ()
        generic = all(op.kind == "command" for op, _ in ops)
        command_count = 0
        if generic:
            key = tuple(op.key for op, _ in ops)
            result = tuple(out.key for _, out in ops)
            previous, n = command_seen.get(key, (None, 0))
            command_count = n + 1 if previous == result else 1
            command_seen[key] = (result, command_count)
            record("command", command_count)
        else:
            command_seen.clear()
        stale = command_count >= 2
        unique = set()
        for op, out in ops:
            if op.kind == "plan":
                if out.succeeded:
                    completed = tuple(_signature(s) for s in op.steps)
                else:
                    completed = ()
            if op.kind in ("read", "test") and not changed and not edit_attempt:
                if op.key in unique:
                    continue
                unique.add(op.key)
                previous, n = seen.get(op.key, (None, 0))
                n = n + 1 if previous == out.key else 1
                seen[op.key] = (out.key, n)
                stale |= n >= 2
                record(op.kind, n)
                if n >= 2 and any(_similar(caption, s, .72) for s in completed):
                    record("resolved_investigation", n)
            if op.kind in ("edit", "agent") and out.failed and not changed:
                kind = "failed_edit" if op.kind == "edit" else "failed_agent"
                target = op.target if op.kind == "edit" else (
                    "agent_infrastructure" if out.cause in _INFRA else op.key)
                key = (kind, target, out.cause or out.key)
                if key in unique:
                    continue
                unique.add(key)
                failures[key] = failures.get(key, 0) + 1
                stale |= failures[key] >= 2
                record(kind, failures[key])
        if commentary_on:
            if caption:
                record("commentary", 1 + sum(_similar(caption, c) for c, _ in prose[-15:]))
            if stale and reasoning:
                record("reasoning", 1 + sum(_similar(reasoning, r) for _, r in prose[-15:]))
            if (changed or new_evidence) and not stale:
                prose = [(c, None) for c, _ in prose]
            prose.append((caption, reasoning))
            prose = prose[-16:]
    if observed and observed[0] is not None and not polling and commentary_on and "commentary" not in findings:
        # Keep the old exact-preamble behavior for short legacy commentary.
        count = repeated_progress_count(messages)
        if count:
            findings["commentary"] = count
    return Report(tuple((kind, findings[kind]) for kind in KINDS if kind in findings), polling)

# Host rejections are independent of wire/schema validity: an MCP tool can
# reject a perfectly valid custom JS call. Inspect only complete correlated
# history, never run JS, and never persist raw argument/result text.
HOST_FAILURES = frozenset(("host_rejection", "invalid_arguments", "invalid_javascript",
                           "patch_failure", "tool_unavailable", "permission_denied",
                           "policy_rejection"))
HOST_ADVISE_AT = 3
HOST_EXACT_BLOCK_AT = 6
HOST_MCP_BLOCK_AT = 12


def _host_action(call, identities):
    op = _operation(call, identities)
    if op is None or op.kind in ("poll", "test") or op.name in _WAIT:
        return None
    outer = call["function"]["name"]
    identity = identities.get(outer)
    outer = identity[-1] if isinstance(identity, (list, tuple)) and len(identity) == 3 else outer
    if outer in _WAIT:
        return None
    if outer == "exec":
        args = _arguments(call["function"].get("arguments"))
        nested = _unwrap(args.get("input")) if args else None
        if nested is None:
            # Opaque code can contain multiple operations. Only an exact repeat
            # is identifiable; never block the entire JavaScript host.
            return op.key, op.key, outer, False
        name = nested[0]
        family = _digest("literal-host:" + name)
        return op.key, family, outer, name.startswith("mcp__")
    # Include namespace/identity so distinct tools with similar names don't
    # share a rejection streak.
    family = _digest(_json(identity if identity else outer))
    return op.key, family, outer, outer.startswith("mcp__")


@dataclass(frozen=True)
class HostRejectionReport:
    count: int = 0
    category: str = ""
    family: str = ""
    blocked_keys: frozenset = frozenset()
    block_family: bool = False

    @property
    def note(self):
        if self.count < HOST_ADVISE_AT:
            return None
        note = ("QEngine host-rejection recovery: several consecutive attempts at the same "
                "tool failed with " + self.category + ". " + ACTIONS[self.category]
                + " Preserve confirmed progress. Use a materially different authorized "
                  "recovery or report the specific blocker; never claim the task is complete.")
        if self.blocked_keys:
            note += " Repeated unchanged rejected actions will not be dispatched again in this response."
        if self.block_family:
            note += (" This literal MCP tool has repeatedly rejected changed attempts too. "
                     "Use a different authorized recovery or report the blocker instead of guessing more arguments.")
        return note

    def blocks(self, calls, identities):
        if not self.blocked_keys and not self.block_family:
            return False
        for call in calls:
            action = _host_action(call, identities)
            if action is not None and (action[0] in self.blocked_keys
                    or (self.block_family and action[1] == self.family)):
                return True
        return False


def host_rejection_report(messages, identities=None):
    """Bound one stalled strategy without inventing progress or host failures.

    Only consecutive, complete single-call batches in the current task count.
    Any success, pending result, transient/unknown failure, different tool/cause,
    ambiguous result, or new task breaks the evidence. Hard escalation across
    changing arguments is restricted to literal MCP application rejections.
    """
    if (os.environ.get("QE_CODEX_HOST_REJECTION_GUARD", "1") == "0"
            or not messages or messages[-1].get("role") != "tool"):
        return HostRejectionReport()
    identities = identities or {}
    keys = Counter()
    seen_ids = set()
    category = family = rejection_signature = ""
    mcp = False
    count = 0
    budget = MAX_TOTAL_CHARS
    for batch in reversed(_batches(messages)):
        if not batch:
            break
        calls, results, _, _, ambiguous = batch
        if ambiguous or len(calls) != 1 or len(results) != 1:
            break
        call = calls[0]
        cid = call.get("id")
        if not isinstance(cid, str) or not cid or cid not in results:
            break
        if cid in seen_ids:
            # A replayed ID is not a new execution.
            return HostRejectionReport()
        seen_ids.add(cid)
        msg = results[cid]
        raw = _text(msg.get("content"))
        args = (call.get("function") or {}).get("arguments")
        if raw is None or not isinstance(args, str) or len(raw) + len(args) > MAX_BATCH_CHARS:
            break
        budget -= len(raw) + len(args)
        if budget < 0:
            break
        action = _host_action(call, identities)
        if action is None:
            break
        key, group, outer, literal_mcp = action
        cause = classify_result(msg, outer)
        if cause not in HOST_FAILURES:
            break
        header = CODE_HEADER.match(raw) if outer == "exec" else None
        if outer == "exec" and group == key:
            # An opaque script may print arbitrary JSON from a file. Require
            # a definite failed cell or explicit client failure before gating.
            state = msg.get("_qe_codex_result_state") or {}
            explicit = (state.get("success") is False or state.get("status") == "failed"
                        or (type(state.get("exit_code")) is int and state["exit_code"] != 0))
            if not explicit and not (header and header[1] == "Script failed"):
                break
        signature = ""
        if cause == "host_rejection":
            # A changed rejection can be useful new evidence. Strip only the
            # recognized host timing envelope; don't group different errors.
            detail = raw[header.end():] if header else raw
            signature = _digest(detail.strip())
        if count and (group != family or cause != category or signature != rejection_signature):
            break
        category, family, mcp = cause, group, literal_mcp
        rejection_signature = signature
        count += 1
        keys[key] += 1
    return HostRejectionReport(count, category, family,
        frozenset(key for key, n in keys.items() if n >= HOST_EXACT_BLOCK_AT),
        mcp and category == "host_rejection" and count >= HOST_MCP_BLOCK_AT)
