"""CPU regression tests of bounded startup warming and normal lookup safety."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"server"))
from shared_token_cache import SharedTokenCache, pack_ids
from content_cache import ContentCache, CONTENT_NS, ContentError
from cache_prewarm import MAX_BYTES


class PrewarmTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def store(self, ns="model", smart=True, budget=2<<20):
        s=SharedTokenCache(self.root, ns, 1000, db_limit=4<<20, payload_limit=budget, smart=smart)
        self.addCleanup(s.close)
        return s

    def test_startup_and_actual_lookup_no_payload_read(self):
        a=self.store(); ids=[1,2,3]*100
        a.put_segment("shared",ids)
        ref=ContentCache(a).register("project instructions")["id"]
        tool=a.register_tools([{"type":"function","function":{"name":"read"}}])
        a.put_generated("generated-key",[4,5,6])
        other=self.store("other");other.put_segment("unrelated",[7])
        b=self.store(); st=b.prewarm()
        self.assertEqual(st['loaded'],4)
        self.assertEqual(st['lookup_hits'],0)
        self.assertEqual(b.stats()['pending_heat_keys'],0)
        sql=[];b.db.set_trace_callback(sql.append)
        self.assertEqual(b.get_segment("shared"),ids)
        self.assertEqual(ContentCache(b).get(ref)[0],"project instructions")
        self.assertEqual(b.get_tools(tool)[0]['function']['name'],"read")
        self.assertEqual(b.get_generated("generated-key"),[4,5,6])
        b.db.set_trace_callback(None)
        self.assertFalse(any("SELECT payload,digest,accessed" in x for x in sql),sql)
        self.assertEqual(b.stats()['prewarm']['lookup_hits'],4)
        self.assertIsNone(b.get_segment("unrelated"))

    def test_hot_selection_and_bounds(self):
        a=self.store();a.put_segment("hot",[1]*100);a.put_segment("cold",[2]*100)
        for _ in range(20): a.note_segment_ram_hit("hot")
        a.flush_policy()
        st=a.prewarm(max_bytes=700,max_entries=1)
        self.assertEqual(st['entries'],1);self.assertLessEqual(st['resident_bytes'],700)
        a.get_segment("cold");self.assertEqual(a.stats()['prewarm']['lookup_hits'],0)
        a.get_segment("hot");self.assertEqual(a.stats()['prewarm']['lookup_hits'],1)
        self.assertEqual(a.prewarm(max_ms=0)['entries'],0)
        self.assertEqual(a.prewarm(max_bytes=0)['entries'],0)
        self.assertEqual(a.prewarm(max_entries=0)['entries'],0)
        self.assertEqual(a.prewarm(max_bytes=MAX_BYTES*2)['limit_bytes'],MAX_BYTES)

    def test_eviction_and_tombstone_invalidate_same_connection(self):
        a=self.store(smart=False,budget=1200);a.put_generated("turn",[1,2]);a.put_segment("old",[2]*150)
        self.assertEqual(a.prewarm()['entries'],2)
        self.assertFalse(a.put_generated("turn",[3,4]));self.assertIsNone(a.get_generated("turn"))
        self.assertTrue(a.put_segment("new",[3]*200));self.assertIsNone(a.get_segment("old"))
        self.assertGreaterEqual(a.stats()['prewarm']['invalidations'],2)

    def test_external_connection_invalidation(self):
        a=self.store();a.put_generated("turn",[1,2]);ref=ContentCache(a).register("text")['id']
        b=self.store();self.assertEqual(b.prewarm()['entries'],2)
        self.assertFalse(a.put_generated("turn",[5,6]));self.assertIsNone(b.get_generated("turn"))
        self.assertEqual(b.stats()['prewarm']['entries'],0)
        b.prewarm();self.assertEqual(b.stats()['prewarm']['entries'],1)
        with a.db:
            a.db.execute("DELETE FROM entries WHERE ns=? AND key=?",(CONTENT_NS,ref[4:]))
        with self.assertRaises(ContentError): ContentCache(b).get(ref)

    def test_corrupt_and_invalid_records_not_warmed(self):
        a=self.store();a.put_segment("bad checksum",[1]);a.put_segment("out of vocab",[1000]);a.put_generated("ambiguous",[1]);a.put_generated("ambiguous",[2]);ref=ContentCache(a).register("source")['id']
        with a.db:
            a.db.execute("UPDATE entries SET digest='bad' WHERE ns=? AND key=?",(a.ns,hashlib.sha256(b'bad checksum').hexdigest()))
            a.db.execute("UPDATE entries SET payload=?,digest=? WHERE ns=? AND key=?",(b'wrong',hashlib.sha256(b'wrong').hexdigest(),CONTENT_NS,ref[4:]))
        st=a.prewarm();self.assertEqual(st['entries'],0);self.assertEqual(st['rejected'],4)

    def test_legacy_no_heat_side_effects(self):
        a=self.store(smart=False);a.put_segment("legacy",[1]*100)
        before=a.db.execute("SELECT accessed FROM entries").fetchone()[0]
        self.assertEqual(a.prewarm()['loaded'],1)
        self.assertEqual(a.db.execute("SELECT accessed FROM entries").fetchone()[0],before)
        self.assertEqual(a.stats()['policy'],"lru")


if __name__=='__main__': unittest.main()
