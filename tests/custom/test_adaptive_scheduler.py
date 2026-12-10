"""Independent CPU tests for the adaptive policy, no model/GPU required."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "server"))
from scheduling_policy import SchedulingPolicy


class PolicyTests(unittest.TestCase):
    def test_legacy_and_unknown_cost(self):
        p = SchedulingPolicy("legacy", seats=8)
        p.record_start(8192, 0.1)
        p.record_prefill(1000, 0.2)
        self.assertEqual(p.cost(100, 8192, 2, 50), 0)
        self.assertTrue(p.allows(8, 0, 30))
        self.assertEqual(p.prefill_budget(4096, 512, True, True, False), 4096)
        self.assertEqual(p.decode_share(0.5, 0.1, 1, 9, True), 0.5)
        a = SchedulingPolicy("adaptive")
        self.assertEqual(a.cost(100, 8192, 2, 50), 0)

    def test_measured_start_cost_and_aging(self):
        p = SchedulingPolicy("adaptive")
        p.record_prefill(1000, 0.2)
        p.record_start(8192, 0.2)
        self.assertAlmostEqual(p.cost(100, 8192, 0, 50), 1100)
        self.assertEqual(p.cost(100, 1, 0, 50), 100)
        self.assertLess(p.cost(100, 8192, 30, 50), 100)
        self.assertEqual(p.cost(100, 8192, -10, 50), 1100)

    def test_capacity_and_aged_bypass(self):
        p = SchedulingPolicy("adaptive", seats=8)
        p.update_capacity(0, 8, 3, 0, 0)
        p.update_capacity(0.5, 8, 3, 1, 1)
        self.assertEqual(p.limit, 7)
        self.assertFalse(p.allows(7, 0, 30))
        self.assertTrue(p.allows(7, 30, 30))
        self.assertTrue(p.allows(6, 0, 30))
        p.update_capacity(3, 7, 3, 1, 1)
        self.assertEqual(p.limit, 7)
        p.update_capacity(3, 7, 3, 1, 0)
        self.assertEqual(p.limit, 8)
        p.update_capacity(5, 8, 3, None, None)
        self.assertEqual(p.limit, 8)

    def test_chunk_and_share_bounds(self):
        p = SchedulingPolicy("adaptive")
        for _ in range(8):
            p.record_prefill(4096, 0.4)
        self.assertEqual(p.prefill_budget(4096, 512, True, True, False), 2048)
        for busy, auto, bound in [(False, True, False), (True, False, False), (True, True, True)]:
            self.assertEqual(p.prefill_budget(4096, 512, busy, auto, bound), 4096)
        self.assertEqual(p.prefill_budget(512, 512, True, True, False), 512)
        self.assertAlmostEqual(p.decode_share(0.5, 0.1, 1, 9, True), 0.1)
        self.assertEqual(p.decode_share(0.5, 0.1, 1, 9, False), 0.5)
        self.assertEqual(p.decode_share(0.5, 0.1, 9, 1, True), 0.5)
        for i in range(10):
            p.record_decode(1, 1, 0.01, i * 0.4)
        self.assertEqual(p.decode_share(0.5, 0.1, 1, 9, True), 0.5)

    def test_bounded_numeric_telemetry(self):
        p = SchedulingPolicy()
        for i in range(1000):
            p.record_prefill(10, 0.1)
            p.record_decode(2, 3, 0.01, i * 0.01)
        p.record_prefill(None, 0.1)
        p.record_prefill(10000, float("nan"))
        p.record_decode(2, 0, 0.01, 11)
        p.publish(12, 2, 1, 3, 0)
        snap = p.snapshot()
        self.assertEqual(snap["prefill_rows"], 10000)
        self.assertEqual(snap["prefill_calls"], 1001)
        self.assertEqual(snap["decode_tokens"], 3000)
        self.assertEqual(snap["zero_yield_calls"], 1)
        self.assertEqual(snap["last_decode_slots"], 2)
        self.assertEqual(len(p.prefill), 256)
        self.assertEqual(len(p.gaps), 256)
        snap["decode_tokens"] = -1
        self.assertEqual(p.snapshot()["decode_tokens"], 3000)
        p.publish(13, 0, 0, 0, 0)
        self.assertIsNone(p.last_yield)

    def test_disabled_telemetry_and_invalid_mode(self):
        p = SchedulingPolicy("legacy", False)
        p.record_prefill(10, 0.1)
        p.publish(1, 0, 0, 0, 0)
        self.assertEqual(p.snapshot(), {"policy": "legacy", "telemetry": False})
        self.assertEqual(len(p.prefill), 0)
        with self.assertRaises(ValueError):
            SchedulingPolicy("invalid")


if __name__ == "__main__":
    unittest.main()
