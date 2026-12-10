"""CPU fixtures for request-to-slot KV placement; no GPU is required."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.metrics import Metrics


class RequestKVPlacement(unittest.TestCase):
    def setUp(self):
        self.metrics = Metrics.__new__(Metrics)
        self.metrics.lock = threading.Lock()
        self.metrics.jobs = {i: {"state": state, "slot": i} for i, state in
                             enumerate(("decode", "decode", "prefill", "decode", "queued", "decode"))}
        self.info = {
            "kv_tiers": {"vram_tokens": 1000, "ram_tokens": 2000},
            "slots": [
                {"off": 0, "pos": 500, "cap": 600, "active": True},
                {"off": 800, "pos": 500, "cap": 600, "active": True},
                {"off": 1500, "pos": 200, "cap": 300, "active": True},
                {"off": 2000, "pos": 200, "cap": 300, "active": True, "paused": True},
            ],
        }

    def placement(self, i):
        job = self.metrics.jobs[i]
        return job.get("kv_vram_tokens"), job.get("kv_ram_tokens")

    def test_live_tiers_and_ownership(self):
        self.metrics.engine_snapshot(self.info, {i: i for i in range(5)})
        self.assertEqual(self.placement(0), (500, 0))
        self.assertEqual(self.placement(1), (200, 300))
        self.assertEqual(self.placement(2), (0, 200))
        for i in (3, 4, 5):
            self.assertEqual(self.placement(i), (None, None))
        self.assertEqual(self.metrics.jobs[4]["slot"], -1)
        # Park the old owner and reassign its slot to a resumed request.
        self.metrics.engine_snapshot(self.info, {5: 0, 1: 1, 2: 2})
        self.assertEqual(self.placement(0), (None, None))
        self.assertEqual(self.metrics.jobs[0]["slot"], -1)
        self.assertEqual(self.placement(5), (500, 0))
        self.assertEqual(self.metrics.jobs[5]["slot"], 0)

    def test_ram_only_vram_only_and_unknown(self):
        self.info["kv_tiers"]["vram_tokens"] = 0
        self.metrics.engine_snapshot(self.info, {0: 0})
        self.assertEqual(self.placement(0), (0, 500))
        self.info["kv_tiers"]["vram_tokens"] = 3000
        self.metrics.engine_snapshot(self.info, {0: 0})
        self.assertEqual(self.placement(0), (500, 0))
        self.metrics.engine_snapshot({"slots": self.info["slots"]}, {0: 0})
        self.assertEqual(self.placement(0), (None, None))

    def test_empty_or_inactive_slot(self):
        for change in ({"pos": 0}, {"active": False}, {"pos": 601}):
            with self.subTest(change=change):
                info = dict(self.info, slots=[dict(self.info["slots"][0], **change)])
                self.metrics.engine_snapshot(info, {0: 0})
                self.assertEqual(self.placement(0), (None, None))


if __name__ == "__main__":
    unittest.main()
