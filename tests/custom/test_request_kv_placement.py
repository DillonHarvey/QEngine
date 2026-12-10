"""CPU fixtures for request-to-slot KV placement; no GPU is required."""
import collections
import sys
import threading
import time
import unittest
from types import SimpleNamespace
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

    def test_completed_placement_survives_park_and_slot_reuse(self):
        job = SimpleNamespace(slot=1)
        now = time.time()
        self.metrics.jobs[id(job)] = {"state": "decode", "slot": 1, "t_q": now,
                                     "t_d": now, "label": "Agent", "prompt": 500,
                                     "cached": 0, "gen": 1,
                                     "queue_wait_ms": 7.5, "engine_first_ready_ms": 123.4,
                                     "max_yield_gap_ms": 45.6, "_q_mono": 1.0, "_last_yield_mono": 2.0}
        self.metrics.ended = collections.deque()
        self.metrics.last_done = collections.deque(maxlen=12)
        self.metrics.engine_snapshot(self.info, {id(job): 1})
        self.metrics.engine_snapshot(self.info, {0: 1})  # slot now belongs to another request
        view = self.metrics._job_view(self.metrics.jobs[id(job)], now)
        self.assertNotIn("kv_ram_tokens", view)
        self.assertNotIn("_last_kv_placement", view)
        self.metrics.finished(job)
        ended = self.metrics.ended[-1][1]
        recent = self.metrics.last_done[-1]
        for record in (ended, recent):
            self.assertEqual((record["kv_vram_tokens"], record["kv_ram_tokens"]), (200, 300))
            self.assertNotIn("_last_kv_placement", record)
            self.assertEqual(record["queue_wait_ms"], 7.5)
            self.assertEqual(record["engine_first_ready_ms"], 123.4)
            self.assertEqual(record["max_yield_gap_ms"], 45.6)
            self.assertNotIn("_q_mono", record)
            self.assertNotIn("_last_yield_mono", record)
        self.metrics.engine_snapshot(self.info, {0: 0})
        self.assertEqual(recent["kv_ram_tokens"], 300)
        self.assertEqual(ended["kv_vram_tokens"], 200)

    def test_short_request_captures_final_placement_without_periodic_sample(self):
        job = SimpleNamespace(slot=2)
        now = time.time()
        self.metrics.jobs[id(job)] = {"state": "decode", "slot": 2, "t_q": now,
                                     "t_d": now, "label": "Short", "prompt": 200,
                                     "cached": 0, "gen": 1}
        self.metrics.ended = collections.deque()
        self.metrics.last_done = collections.deque(maxlen=12)
        engine = SimpleNamespace(pool_info=lambda convs: self.info)
        self.metrics.capture_kv_placement(job, engine)
        self.metrics.finished(job)
        for record in (self.metrics.ended[-1][1], self.metrics.last_done[-1]):
            self.assertEqual((record["kv_vram_tokens"], record["kv_ram_tokens"]), (0, 200))

    def test_reasoning_effort_survives_request_lifecycle(self):
        m = self.metrics
        m.jobs.clear()
        m.session = dict(requests=0, images=0, image_tokens=0, errors=0,
                         prompt_tokens=0, cached_tokens=0, prefill_tokens=0,
                         prefill_s=0, cache_src={})
        m.records = dict(longest_context=0)
        m.srec = dict(longest_context=0)
        m.hist = []
        m.cur = m._bucket(int(time.time()))
        m.ended = collections.deque()
        m.last_done = collections.deque(maxlen=12)
        for effort in ("none", "low", "medium", "high", "xhigh", "max", "guard", None):
            with self.subTest(effort=effort):
                job = SimpleNamespace(ids=[1, 2], p={"reasoning_effort": effort}, reused=0, slot=0, src="")
                m.queued(job, "Agent")
                j = m.jobs[id(job)]
                self.assertEqual(m._job_view(j, time.time())["reasoning_effort"], effort)
                m.prefill_start(job)
                self.assertEqual(m._job_view(j, time.time())["reasoning_effort"], effort)
                m.prefill_done(job)
                self.assertEqual(m._job_view(j, time.time())["reasoning_effort"], effort)
                job.p["reasoning_effort"] = "changed"
                m.finished(job)
                self.assertEqual(m.ended[-1][1]["reasoning_effort"], effort)
                self.assertEqual(m.last_done[-1]["reasoning_effort"], effort)

    def test_empty_or_inactive_slot(self):
        for change in ({"pos": 0}, {"active": False}, {"pos": 601}):
            with self.subTest(change=change):
                info = dict(self.info, slots=[dict(self.info["slots"][0], **change)])
                self.metrics.engine_snapshot(info, {0: 0})
                self.assertEqual(self.placement(0), (None, None))


if __name__ == "__main__":
    unittest.main()
