"""Pure CPU checks for cumulative turn observations and benchmark failure evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from codex_turn_budget import TurnUsageLedger, merge_turn_budgets, RETENTION_SECONDS
from codex_benchmark_evidence import rejection_reason, summarize_audit, partial_events, summarize_events, read_partial_audit


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def request(thread="a", turn="turn", tokens=10, **kw):
    row = dict(thread_hash=h(thread), turn_hash=h(turn), session_hash=h("session"),
               started_ns=1, ended_ns=2, response_status="completed", transport_delivered=True,
               complete_tool_calls=1, attempts=[{"generated_tokens": tokens}])
    row.update(kw)
    return row


class TurnBudgetTests(unittest.TestCase):
    def test_retries_active_usage_and_isolation(self):
        ledger = TurnUsageLedger()
        ledger.record(request(attempts=[{"generated_tokens": 10}, {"generated_tokens": 4}]))
        ledger.record(request(tokens=7))
        ledger.record(request(thread="b", tokens=99))
        active = request(attempts=[{"generated_tokens": None, "native_generated_so_far": 3}])
        rows = ledger.snapshot([active])["recent_turn_budgets"]
        row = next(r for r in rows if r["owner_hash"] == h("a"))
        self.assertEqual((row["generated_tokens"], row["retry_generated_tokens"], row["partial_generated_tokens"]), (24, 4, 3))
        self.assertEqual((row["responses_finished"], row["active_requests"], row["published_tool_calls"]), (2, 1, 2))
        self.assertFalse(row["usage_complete"])
        self.assertEqual(ledger.snapshot([])["recent_turn_budgets"][0]["generated_tokens"], 21)
        active.update(attempts=[{"generated_tokens": 5}])
        ledger.record(active)
        row = next(r for r in ledger.snapshot([])["recent_turn_budgets"] if r["owner_hash"] == h("a"))
        self.assertEqual(row["generated_tokens"], 26)
        self.assertTrue(row["usage_complete"])

    def test_missing_identity_and_cancelled_partial(self):
        ledger = TurnUsageLedger()
        ledger.record(request(turn_hash=None))
        ledger.record(request(thread_hash="raw private identity", session_hash=None))
        ledger.record(request(response_status="cancelled", transport_delivered=False,
                              attempts=[{"generated_tokens": None, "native_generated_so_far": 9}]))
        snapshot = ledger.snapshot([request(turn_hash=None)])
        self.assertEqual(snapshot["turn_budget_unattributed_responses"], 2)
        self.assertEqual(snapshot["turn_budget_unattributed_active_requests"], 1)
        self.assertNotIn("raw private identity", json.dumps(snapshot))
        row = snapshot["recent_turn_budgets"][0]
        self.assertEqual((row["generated_tokens"], row["cancelled_responses"], row["published_tool_calls"]), (9, 1, 0))
        self.assertFalse(row["usage_complete"])

    def test_retention_and_replica_merge(self):
        now = [0]
        left = TurnUsageLedger(limit=2, clock=lambda: now[0])
        for turn in ("old", "current", "another"):
            left.record(request(turn=turn))
        self.assertEqual(len(left.snapshot([])["recent_turn_budgets"]), 2)
        right = TurnUsageLedger()
        right.record(request(turn="current", tokens=12))
        merged = merge_turn_budgets([left.snapshot([]), right.snapshot([]), {}])
        row = next(r for r in merged["recent_turn_budgets"] if r["turn_hash"] == h("current"))
        self.assertEqual((row["generated_tokens"], row["workers_reporting"]), (22, 2))
        self.assertEqual(merged["turn_budget_reporting_workers"], 2)
        now[0] = RETENTION_SECONDS + 1
        self.assertFalse(left.snapshot([])["recent_turn_budgets"])


class BenchmarkEvidenceTests(unittest.TestCase):
    def test_failure_reasons_and_bounded_receipt_free_audit(self):
        receipts = ["private-one", "private-two", "private-final"]
        self.assertEqual(rejection_reason(1, receipts[0], 0, receipts), "accepted")
        self.assertEqual(rejection_reason(1, receipts[0], 1, receipts), "out_of_order_step")
        self.assertEqual(rejection_reason(2, receipts[0], 1, receipts), "invalid_receipt")
        self.assertEqual(rejection_reason(True, receipts[0], 0, receipts), "invalid_step_type")
        self.assertEqual(rejection_reason(3, receipts[2], 2, receipts), "exhausted")
        rows = [{"step": 1, "accepted": True, "reason": "accepted", "time_ns": 0, "receipt": receipts[0]}]
        rows += [{"step": 2, "accepted": False, "expected_step": 2, "reason": "invalid_receipt", "time_ns": i} for i in range(100)]
        result = summarize_audit(rows, 2)
        self.assertEqual((result["accepted_calls"], result["rejected_calls"], result["missing_step_count"]), (1, 100, 1))
        self.assertTrue(result["attempt_trace_truncated"])
        self.assertEqual(result["first_rejection"]["attempt"], 2)
        self.assertEqual(result["last_rejection"]["attempt"], 101)
        self.assertNotIn("private-one", json.dumps(result))

    def test_partial_events_and_audit_do_not_drop_valid_evidence(self):
        events, bad = partial_events(b'{"type":"item.completed","item":{"type":"agent_message","text":"private"}}\ninvalid\n{"type":"turn.completed","usage":{"output_tokens":123,"secret":"private"}}\n')
        self.assertEqual(bad, 1)
        result = summarize_events(events)
        self.assertEqual(result["usage"], {"output_tokens": 123})
        self.assertEqual(result["completed_item_counts"], {"agent_message": 1})
        self.assertNotIn("private", json.dumps(result))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            path.write_text('{"step":1,"accepted":true}\nbroken\n', encoding="utf-8")
            rows, malformed = read_partial_audit(path)
            self.assertEqual((len(rows), malformed), (1, 1))


if __name__ == "__main__":
    unittest.main()
