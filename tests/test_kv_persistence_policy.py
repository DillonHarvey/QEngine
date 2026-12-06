import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from kv_persistence import resolve_disk_cache


class DiskCachePolicyTest(unittest.TestCase):
    def test_qwen4_default_stable_and_isolated(self):
        with tempfile.TemporaryDirectory() as d:
            p = SimpleNamespace(q35=True, family="qwen38-flash-next")
            env = {"XDG_CACHE_HOME": d}
            model = os.path.join(d, "model")
            os.mkdir(model)
            alias = os.path.join(d, "alias")
            os.symlink(model, alias)
            a = resolve_disk_cache(None, None, p, model, env)
            self.assertEqual(a, resolve_disk_cache(None, None, p, alias, env))
            self.assertEqual(a[1], 64)
            self.assertEqual(os.path.dirname(a[0]), os.path.join(d, "qengine", "kv-pool"))
            self.assertNotEqual(a[0], resolve_disk_cache(None, None, p, model + "2", env)[0])
            self.assertEqual(resolve_disk_cache(None, 12, p, model, env), (a[0], 12))
            self.assertEqual(resolve_disk_cache("off", None, p, model, env)[0], "")
            self.assertEqual(resolve_disk_cache("", None, p, model, env)[0], "")
            self.assertEqual(resolve_disk_cache("0", None, p, model, env)[0], "")
            self.assertEqual(resolve_disk_cache(d, None, p, model, env), (d, 200))
            self.assertEqual(resolve_disk_cache(d, 7, p, model, env), (d, 7))

    def test_other_models_remain_opt_in(self):
        for family in ("qwen38-flash-next", "qwen38-27b", "gptoss", "dsv4"):
            p = SimpleNamespace(q35=False, family=family)
            self.assertEqual(resolve_disk_cache(None, None, p, "model", {}), ("", 200))
        p = SimpleNamespace(q35=False, family="qwen38-flash-next")
        self.assertTrue(resolve_disk_cache("auto", None, p, "model", {})[0])


if __name__ == "__main__":
    unittest.main()
