"""Bounded, receipt-free evidence from disposable CLI benchmark failures."""
from collections import Counter
import json

REASONS = frozenset(("accepted", "invalid_step_type", "out_of_order_step", "invalid_receipt", "exhausted"))
EVENTS = frozenset(("thread.started", "turn.started", "turn.completed", "turn.failed",
                    "item.started", "item.updated", "item.completed", "error"))
ITEMS = frozenset(("agent_message", "reasoning", "command_execution", "file_change",
                   "mcp_tool_call", "collab_tool_call", "web_search", "todo_list", "error"))
USAGE = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
         "output_tokens", "reasoning_output_tokens")
EVIDENCE_LIMIT = 32


def rejection_reason(step, receipt, completed, receipts):
    if completed >= len(receipts) - 1:
        return "exhausted"
    if type(step) is not int:
        return "invalid_step_type"
    if step != completed + 1:
        return "out_of_order_step"
    if receipt != receipts[completed]:
        return "invalid_receipt"
    return "accepted"


def _step(value):
    return value if type(value) is int and -2147483648 <= value <= 2147483647 else None


def summarize_audit(rows, turns):
    reasons = Counter()
    accepted = set()
    first_bad = last_bad = None
    head, tail = [], []
    start = next((r.get("time_ns") for r in rows if type(r.get("time_ns")) is int), None)
    for index, r in enumerate(rows):
        ok = r.get("accepted") is True
        reason = r.get("reason")
        reason = "accepted" if ok else reason if isinstance(reason, str) and reason in REASONS - {"accepted"} else "unclassified_rejection"
        reasons[reason] += 1
        step = _step(r.get("step"))
        stamp = r.get("time_ns")
        row = {"attempt": index + 1, "step": step, "expected_step": _step(r.get("expected_step")),
               "accepted": ok, "reason": reason}
        if start is not None and type(stamp) is int:
            row["elapsed_ms"] = round(max(0, stamp - start) / 1e6, 3)
        if ok and step is not None and 1 <= step <= turns:
            accepted.add(step)
        if not ok:
            if first_bad is None:
                first_bad = row
            last_bad = row
        if len(head) < EVIDENCE_LIMIT:
            head.append(row)
        tail.append(row)
        if len(tail) > EVIDENCE_LIMIT:
            del tail[0]
    return {"attempted_calls": len(rows), "accepted_calls": reasons["accepted"],
            "rejected_calls": len(rows) - reasons["accepted"], "reasons": dict(reasons),
            "distinct_accepted_steps": len(accepted), "missing_step_count": max(0, turns - len(accepted)),
            "first_rejection": first_bad, "last_rejection": last_bad,
            "first_attempts": head, "last_attempts": tail,
            "attempt_trace_truncated": len(rows) > EVIDENCE_LIMIT * 2}


def read_partial_audit(path):
    rows, malformed = [], 0
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError
                    rows.append(value)
                except (ValueError, RecursionError):
                    malformed += 1
    except (OSError, UnicodeError):
        malformed += 1
    return rows, malformed


def partial_events(stdout):
    events, malformed = [], 0
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    for line in (stdout or "").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError
            events.append(value)
        except (ValueError, RecursionError):
            malformed += 1
    return events, malformed


def summarize_events(events):
    counts, items = Counter(), Counter()
    usage = {}
    for event in events:
        kind = event.get("type")
        kind = kind if isinstance(kind, str) and kind in EVENTS else "other"
        counts[kind] += 1
        item = event.get("item")
        if kind == "item.completed" and isinstance(item, dict):
            name = item.get("type")
            items[name if isinstance(name, str) and name in ITEMS else "other"] += 1
        if kind in ("turn.completed", "turn.failed") and isinstance(event.get("usage"), dict):
            usage = {key: event["usage"][key] for key in USAGE
                     if type(event["usage"].get(key)) is int and event["usage"][key] >= 0}
    return {"event_counts": dict(counts), "completed_item_counts": dict(items), "usage": usage,
            "usage_available": bool(usage)}
