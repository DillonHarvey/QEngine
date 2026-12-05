"""CPU tests for the explicit Qwen4 serving selection (no checkpoint or CUDA required)."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import q35_dflash_serving as df


class ServingConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.draft = root / "drafter"
        self.draft.mkdir()
        self.weights = self.draft / "model.safetensors"
        self.weights.touch()
        self.target = root / "target"
        self.target.mkdir()
        self.args = SimpleNamespace(profile=SimpleNamespace(q35=True), model=str(self.target),
                                    devices="0,1", replicas="0", mtp_k=2, temperature=None,
                                    disk_cache="", disk_eager=False, bg_archive=4)
        self.env = {"QE_DRAFTER": "dflash2", "QE_DFLASH": str(self.draft)}
        self.checked = []

    def validate(self, path):
        self.checked.append(path)
        return {"tensors": 81}

    def prepare(self):
        return df.prepare(self.args, self.env, self.validate)

    def test_default_dflash2(self):
        lines = self.prepare()
        self.assertTrue(self.args.q35_dflash)
        self.assertEqual(self.args.mtp_k, 0)
        self.assertEqual(self.args.temperature, 0.0)
        self.assertEqual(self.env["QE_DF_K"], "7")
        self.assertEqual(self.env["QE_DFLASH"], str(self.weights))
        self.assertEqual(self.checked, [self.draft])
        self.assertTrue(any("TP2" in line for line in lines))

    def test_explicit_file_and_int8(self):
        self.env.update(QE_DFLASH=str(self.weights), QE_DF_PRECISION="int8", QE_DF_HEAD="reuse", QE_DF_K="4")
        self.prepare()
        self.assertEqual((self.env["QE_DF_PRECISION"], self.env["QE_DF_HEAD"], self.env["QE_DF_K"]), ("int8", "reuse", "4"))

    def test_restrictions(self):
        self.env.update(FLASH_PAR="auto", FLASH_MAX_SEQS="16", FLASH_GRAPH="1", FLASH_KV_ARCHIVE_GB="48",
                        FLASH_DISK_CACHE="/cache", FLASH_ATTN_CHUNK="0", FLASH_DETERMINISTIC="0",
                        FLASH_MOE_DN_FX="0", FLASH_ATTN_DEC="0")
        self.args.disk_cache = "/cache"
        self.args.disk_eager = True
        self.prepare()
        self.assertEqual((self.env["FLASH_PAR"], self.env["FLASH_MAX_SEQS"], self.env["FLASH_GRAPH"]), ("tp", "1", "0"))
        self.assertEqual(self.env["FLASH_KV_ARCHIVE_GB"], "0")
        self.assertEqual(self.env["FLASH_PREFIX_GB"], "0")
        for key in ("FLASH_ATTN_CHUNK", "FLASH_DETERMINISTIC", "FLASH_MOE_DN_FX", "FLASH_ATTN_DEC"):
            self.assertEqual(self.env[key], "1")
        self.assertNotIn("FLASH_DISK_CACHE", self.env)
        self.assertEqual(self.args.disk_cache, "")
        self.assertFalse(self.args.disk_eager)
        self.assertEqual(self.args.bg_archive, 0)

    def test_opt_in_cache_budget_and_restrictions(self):
        self.env["QE_DF_CACHE"] = "1"
        self.args.disk_cache = str(Path(self.tmp.name) / "cache")
        lines = self.prepare()
        self.assertEqual(self.args.disk_cache_gb, 63.5)
        self.assertEqual(self.args.q35_cache_total_gb, 64)
        self.assertEqual(Path(self.args.disk_cache), Path(self.args.q35_cache_root) / "kv")
        self.assertEqual(self.args.bg_archive, 4)
        self.assertEqual(self.args.persist_idle, 15)
        self.assertEqual(self.env["FLASH_KV_ARCHIVE_GB"], "56.0")
        self.assertEqual(self.env["FLASH_PREFIX_GB"], "8.0")
        self.assertEqual(self.env["FLASH_PFB"], "0")
        self.assertEqual(self.env["FLASH_MAX_SEQS"], "1")
        self.assertTrue(any("EXPERIMENTAL shared cache" in line for line in lines))

    def test_cache_override_and_invalid_budget(self):
        self.env.update(QE_DF_CACHE="1", FLASH_KV_ARCHIVE_GB="12", FLASH_PREFIX_GB="2")
        self.args.given = {"disk_cache_gb": 4, "persist_idle": 3}
        self.args.disk_cache_gb = 4
        self.args.persist_idle = 3
        self.args.disk_eager = True
        self.prepare()
        self.assertEqual(self.args.disk_cache_gb, 3.5)
        self.assertEqual(self.args.persist_idle, 3)
        self.assertTrue(self.args.disk_eager)
        for value in (0, float("nan"), float("inf")):
            self.args.disk_cache_gb = value
            with self.assertRaisesRegex(ValueError, "disk-cache-gb"):
                self.prepare()
        self.args.disk_cache_gb = 4
        self.env["FLASH_KV_ARCHIVE_GB"] = "64"
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.prepare()

    def test_explicit_temperature_preserved(self):
        self.args.temperature = 0.7
        self.prepare()
        self.assertEqual(self.args.temperature, 0.7)

    def test_mtp_unchanged(self):
        self.env = {"QE_DRAFTER": "mtp", "FLASH_MAX_SEQS": "16", "FLASH_ATTN_CHUNK": "0"}
        self.assertEqual(self.prepare(), [])
        self.assertFalse(self.args.q35_dflash)
        self.assertEqual(self.args.mtp_k, 2)
        self.assertEqual(self.env["FLASH_MAX_SEQS"], "16")
        self.assertEqual(self.env["FLASH_ATTN_CHUNK"], "0")
        self.assertEqual(self.checked, [])

    def test_other_model_unchanged(self):
        self.args.profile.q35 = False
        before = dict(self.env)
        self.assertEqual(self.prepare(), [])
        self.assertEqual(self.env, before)
        self.assertEqual(self.checked, [])

    def test_none(self):
        self.env = {"QE_DRAFTER": "none"}
        self.prepare()
        self.assertEqual(self.args.mtp_k, 0)
        self.assertFalse(self.args.q35_dflash)

    def test_invalid_mode(self):
        self.env["QE_DRAFTER"] = "unknown"
        with self.assertRaisesRegex(ValueError, "QE_DRAFTER"):
            self.prepare()

    def test_invalid_settings(self):
        for key, value in [("QE_DF_K", "0"), ("QE_DF_K", "8"), ("QE_DF_K", "x"),
                           ("QE_DF_PRECISION", "int4"), ("QE_DF_HEAD", "wrong")]:
            with self.subTest(key=key, value=value):
                self.env[key] = value
                with self.assertRaisesRegex(ValueError, key):
                    self.prepare()
                self.env.pop(key)
        self.assertEqual(self.checked, [])

    def test_invalid_devices_and_replicas(self):
        for devices in ("0,0", "0,1,2", "0,00", "", "a"):
            with self.subTest(devices=devices):
                self.args.devices = devices
                with self.assertRaisesRegex(ValueError, "GPU IDs"):
                    self.prepare()
        self.args.devices = "0,1"
        self.args.replicas = "auto"
        with self.assertRaisesRegex(ValueError, "replicas"):
            self.prepare()

    def test_missing_checkpoint(self):
        self.env.pop("QE_DFLASH")
        with self.assertRaisesRegex(ValueError, "QE_DFLASH"):
            self.prepare()
        self.env["QE_DFLASH"] = str(self.draft / "missing.safetensors")
        with self.assertRaisesRegex(ValueError, "not found"):
            self.prepare()

    def test_drafter_in_target_directory(self):
        self.args.model = str(self.draft)
        with self.assertRaisesRegex(ValueError, "separate directory"):
            self.prepare()

    def test_failed_preflight_does_not_apply_settings(self):
        before = dict(self.env)
        def invalid(_path):
            raise ValueError("bad checkpoint")
        with self.assertRaisesRegex(ValueError, "bad checkpoint"):
            df.prepare(self.args, self.env, invalid)
        self.assertEqual(self.env, before)
        self.assertFalse(self.args.q35_dflash)
        self.assertEqual(self.args.mtp_k, 2)


if __name__ == "__main__":
    unittest.main()
