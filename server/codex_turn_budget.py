"""Bounded cumulative observations for explicitly correlated Codex client turns.

Only the existing BudgetLedger lock owns this object. No raw identities, text,
arguments or client state are retained. These are observations, not quotas.
"""
from collections import OrderedDict
import re
import time

TURN_LIMIT = 512
REPORT_LIMIT = 128
RETENTION_SECONDS = 3600
_HASH = re.compile(r"[0-9a-f]{64}\Z")
COUNTS = ("responses_started", "responses_finished", "active_requests", "attempts",
          "generated_tokens", "retry_generated_tokens", "partial_generated_tokens",
          "unknown_usage_attempts", "published_tool_calls", "failed_responses",
          "incomplete_responses", "cancelled_responses")


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _hashed(value):
    return isinstance(value, str) and bool(_HASH.fullmatch(value))


def turn_key(row):
    turn = row.get("turn_hash")
    if not _hashed(turn):
        return None
    for kind in ("thread", "session"):
        owner = row.get(kind + "_hash")
        if _hashed(owner):
            return kind, owner, turn
    return None


def _empty(key):
    return dict(zip(("owner_kind", "owner_hash", "turn_hash"), key),
                **dict.fromkeys(COUNTS, 0), last_update_ns=0)


def _add(row, request, active=False):
    row["responses_started"] += 1
    row["active_requests"] += int(active)
    row["responses_finished"] += int(not active)
    for index, attempt in enumerate(request.get("attempts", ())):
        row["attempts"] += 1
        tokens = _count(attempt.get("generated_tokens"))
        if tokens is None:
            # A cancelled/active attempt may have only a scheduler sample.
            # Keep it as an explicit lower bound, never as final exact usage.
            tokens = _count(attempt.get("native_generated_so_far")) or 0
            row["unknown_usage_attempts"] += 1
            row["partial_generated_tokens"] += tokens
        row["generated_tokens"] += tokens
        if index:
            row["retry_generated_tokens"] += tokens
    if not active:
        status = request.get("response_status")
        if status in ("failed", "incomplete", "cancelled"):
            row[status + "_responses"] += 1
        if status == "completed" and request.get("transport_delivered") is True:
            row["published_tool_calls"] += _count(request.get("complete_tool_calls")) or 0
    row["last_update_ns"] = max(row["last_update_ns"],
        _count(request.get("ended_ns")) or _count(request.get("started_ns")) or 0)


def _report(row, workers=1):
    return dict(row, workers_reporting=workers,
                usage_complete=not row["active_requests"] and not row["unknown_usage_attempts"])


class TurnUsageLedger:
    def __init__(self, *, limit=TURN_LIMIT, clock=time.monotonic):
        self.limit = limit
        self.clock = clock
        self.finished = OrderedDict()
        self.unattributed = 0

    def _prune(self, now):
        while self.finished:
            stamp, _ = next(iter(self.finished.values()))
            if now - stamp <= RETENTION_SECONDS and len(self.finished) <= self.limit:
                break
            self.finished.popitem(last=False)

    def record(self, request):
        now = self.clock()
        self._prune(now)
        key = turn_key(request)
        if key is None:
            self.unattributed += 1
            return
        _, row = self.finished.pop(key, (now, _empty(key)))
        _add(row, request)
        self.finished[key] = now, row
        self._prune(now)

    def snapshot(self, active):
        self._prune(self.clock())
        rows = {key: row.copy() for key, (_, row) in self.finished.items()}
        missing = 0
        for request in active:
            key = turn_key(request)
            if key is None:
                missing += 1
                continue
            _add(rows.setdefault(key, _empty(key)), request, active=True)
        recent = sorted(rows.values(), key=lambda r: r["last_update_ns"])[-REPORT_LIMIT:]
        return {"recent_turn_budgets": [_report(row) for row in recent],
                "turn_budget_unattributed_responses": self.unattributed,
                "turn_budget_unattributed_active_requests": missing,
                "turn_budget_reporting_workers": 1,
                "turn_budget_retention_seconds": RETENTION_SECONDS}


def merge_turn_budgets(snapshots):
    """Merge observations only for equal hashed identities on reporting workers."""
    turns = {}
    reporting = [s for s in snapshots if "recent_turn_budgets" in s]
    for snapshot in reporting:
        for row in snapshot["recent_turn_budgets"]:
            key = (row["owner_kind"], row["owner_hash"], row["turn_hash"])
            total, workers = turns.get(key, (_empty(key), 0))
            for name in COUNTS:
                total[name] += row[name]
            total["last_update_ns"] = max(total["last_update_ns"], row["last_update_ns"])
            turns[key] = total, workers + 1
    recent = sorted(turns.values(), key=lambda entry: entry[0]["last_update_ns"])[-REPORT_LIMIT:]
    return {"recent_turn_budgets": [_report(row, workers) for row, workers in recent],
            "turn_budget_unattributed_responses": sum(s.get("turn_budget_unattributed_responses", 0) for s in reporting),
            "turn_budget_unattributed_active_requests": sum(s.get("turn_budget_unattributed_active_requests", 0) for s in reporting),
            "turn_budget_reporting_workers": len(reporting),
            "turn_budget_retention_seconds": RETENTION_SECONDS}
