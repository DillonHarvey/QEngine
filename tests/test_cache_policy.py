"""Smart SQLite eviction, admission, durable heat, and unchanged LRU fallback."""
import concurrent.futures
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import cache_policy as policy
from content_cache import CONTENT_NS, ContentCache
from shared_token_cache import SharedTokenCache, TOOL_NS, sha


class CachePolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, smart=True, budget=1500):
        s = SharedTokenCache(self.root, "model", 1000, db_limit=2 << 20,
                             payload_limit=budget, smart=smart)
        self.addCleanup(s.close)
        return s

    @staticmethod
    def keys(s):
        return set(s.db.execute("SELECT ns,key FROM entries").fetchall())

    @staticmethod
    def heat(s, ns, key):
        row = s.db.execute("SELECT heat FROM entry_heat WHERE ns=? AND key=?", (ns,key)).fetchone()
        return row[0] if row else 0

    def test_hot_ram_segment_survives_and_cold_admission_is_atomic(self):
        s = self.make(budget=1200)
        ids = [5] * 80  # each entry costs 576 bytes
        self.assertTrue(s.put_segment("hot", ids))
        self.assertTrue(s.put_segment("cold", ids))
        for _ in range(12):
            s.note_segment_ram_hit("hot")
        # Required space can be recovered by the cold segment, not the hot one.
        self.assertTrue(s.put_segment("replacement", ids))
        self.assertEqual(s.get_segment("hot"), ids)
        self.assertIsNone(s.get_segment("cold"))
        self.assertEqual(s.get_segment("replacement"), ids)
        self.assertEqual(s.stats()["policy_evictions"], 1)
        before = self.keys(s)
        self.assertFalse(s.put_segment("huge one-off", [1] * 220))
        self.assertEqual(self.keys(s), before)
        self.assertGreaterEqual(s.stats()["policy_admission_skips"], 1)
        self.assertLessEqual(s.stats()["logical_bytes"], 1200)

    def test_probation_promotes_reused_new_segment(self):
        s = self.make(budget=700)
        ids = [5]*80
        self.assertTrue(s.put_segment("original", ids))
        for _ in range(3): s.note_segment_ram_hit("original")
        self.assertFalse(s.put_segment("new", ids))
        self.assertEqual(s.stats()["probation_entries"], 1)
        for _ in range(8): s.note_segment_ram_hit("new", ids)
        self.assertEqual(s.get_segment("new"), ids)
        self.assertIsNone(s.get_segment("original"))
        self.assertEqual(s.stats()["policy_promotions"], 1)
        self.assertEqual(s.stats()["probation_entries"], 0)
        self.assertGreater(self.heat(s, s.ns, sha(b"new")), 3)

    def test_tool_and_content_priorities_and_no_probe_inflation(self):
        s = self.make(budget=1400)
        cache = ContentCache(s)
        ref = cache.register("global instructions")['id']
        tools = [{"type":"function","function":{"name":"read","description":"shared tool"}}]
        tool_id = s.register_tools(tools)
        for _ in range(20):
            cache.info(ref)
            cache.register("global instructions")
            s.register_tools(tools)
        s.flush_policy()
        self.assertEqual(self.heat(s, CONTENT_NS, ref[4:]), 0)
        self.assertEqual(self.heat(s, TOOL_NS, tool_id[7:]), 0)
        for _ in range(8):
            cache.get(ref)
            s.get_tools(tool_id)
        s.flush_policy()
        self.assertGreater(self.heat(s, CONTENT_NS, ref[4:]), 7)
        self.assertGreater(self.heat(s, TOOL_NS, tool_id[7:]), 7)
        before = self.keys(s)
        self.assertFalse(s.put_segment("one-off", [1] * 180))
        self.assertEqual(self.keys(s), before)
        # Explicit registrations aren't denied by speculative admission rules.
        self.assertIsInstance(cache.register("new content " * 80)['id'], str)
        self.assertLessEqual(s.stats()["logical_bytes"], 1400)
        self.assertIn("content", s.stats()["classes"])

    def test_persistent_heat_migration_and_legacy_compatibility(self):
        old = self.make(smart=False, budget=3000)
        old.put_segment("legacy", [1]*50)
        s = self.make(budget=3000)
        self.assertEqual(s.get_segment("legacy"), [1]*50)
        for _ in range(10):
            s.note_segment_ram_hit("legacy")
        s.flush_policy()
        self.assertGreater(self.heat(s, "model", sha(b"legacy")), 10)
        # A reopened smart connection recovers persisted reuse metadata.
        b = self.make(budget=3000)
        self.assertGreater(self.heat(b, "model", sha(b"legacy")), 10)
        # Simulate an older six-column writer and removal: trigger deletes heat.
        with old.db:
            old.db.execute("DELETE FROM entries WHERE ns=? AND key=?", ("model",sha(b"legacy")))
        self.assertEqual(self.heat(b, "model", sha(b"legacy")), 0)
        self.assertTrue(old.put_segment("old format", [2]*50))
        self.assertEqual(b.get_segment("old format"), [2]*50)

    def test_decay_and_cost_and_clock_rollback(self):
        n = 20*policy.HOUR_NS
        self.assertEqual(policy.decay(16, n-policy.HOUR_NS, n), 8)
        self.assertEqual(policy.decay(16, n+policy.HOUR_NS, n), 16)
        self.assertEqual(policy.decay(1000, n, n), 32)
        self.assertEqual(policy.decay(float('nan'), n, n), 0)
        self.assertLess(policy.retention("model", 4096, n-10*policy.HOUR_NS, 32, n-10*policy.HOUR_NS,n),
                        policy.retention("model", 4096,n,0,n,n))
        self.assertGreater(policy.retention(TOOL_NS,4096,n,0,n,n),policy.retention("model",4096,n,0,n,n))
        self.assertLess(policy.retention("model", 4096*16,n,0,n,n),policy.retention("model",4096,n,0,n,n))

    def test_bounded_buffer_cross_connection_and_missing_keys(self):
        a,b = self.make(budget=3000),self.make(budget=3000)
        self.assertTrue(a.put_segment("shared", [1]*50))
        def use(i):
            s = a if i%2 else b
            s.note_segment_ram_hit("shared")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(use, range(60)))
        a.flush_policy(); b.flush_policy()
        self.assertLessEqual(self.heat(a,"model",sha(b"shared")),32)
        self.assertGreater(self.heat(a,"model",sha(b"shared")),30)
        for i in range(600):
            a.note_segment_ram_hit(str(i))
        self.assertLessEqual(a.stats()["pending_heat_keys"],policy.MAX_PENDING)
        a.flush_policy()
        self.assertEqual(a.db.execute("SELECT COUNT(*) FROM entry_heat").fetchone()[0],1)
        self.assertLessEqual(a.stats()["logical_bytes"],3000)

    def test_generated_hits_and_tombstone_not_overwritten(self):
        s = self.make(budget=3000)
        self.assertTrue(s.put_generated("turn", [1,2,3]))
        s.note_generated_disk_lookup(tokens=3,key="turn")
        s.note_generated_ram_hit(3,"turn")
        s.flush_policy()
        self.assertGreater(self.heat(s,s.generated_ns,"turn"),1)
        self.assertFalse(s.put_generated("turn",[3,2,1]))
        self.assertIsNone(s.get_generated("turn"))
        self.assertFalse(s.put_generated("turn",[1,2,3]))

    def test_old_entries_are_not_permanently_pinned(self):
        s = self.make(budget=1200)
        ids=[1]*80
        s.put_segment("old-hot",ids)
        for _ in range(30): s.note_segment_ram_hit("old-hot")
        s.flush_policy()
        ancient=time.time_ns()-100*policy.HOUR_NS
        with s.db:
            s.db.execute("UPDATE entries SET accessed=?",(ancient,))
            s.db.execute("UPDATE entry_heat SET at=?",(ancient,))
        s.put_segment("current",ids)
        self.assertTrue(s.put_segment("new",ids))
        self.assertIsNone(s.get_segment("old-hot"))
        self.assertEqual(s.get_segment("current"),ids)


if __name__ == '__main__':
    unittest.main()
