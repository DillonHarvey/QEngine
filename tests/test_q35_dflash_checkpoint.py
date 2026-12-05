"""CPU-only tests. Sparse fixtures validate metadata without 790 MB of writes."""
import copy
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_q35_dflash as df


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = df.config_fields()
        self.config["dflash_config"] = df.draft_fields()
        rope = {"rope_theta": 10000000, "partial_rotary_factor": 1.0,
                "rope_type": "default", "use_fope": False}
        self.config["rope_scaling"] = dict(rope)
        self.config["rope_parameters"] = dict(rope)
        self.header = {}
        end = 0
        for name, shape in df.expected_shapes().items():
            size = math.prod(shape) * 2
            self.header[name] = {"dtype": "BF16", "shape": list(shape),
                                 "data_offsets": [end, end + size]}
            end += size
        self.data_bytes = end

    def write(self, truncate=0):
        (self.root / "config.json").write_text(json.dumps(self.config))
        header = json.dumps(self.header).encode()
        with (self.root / "model.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
            f.truncate(8 + len(header) + self.data_bytes - truncate)

    def reject(self, reason):
        self.write()
        with self.assertRaisesRegex(df.CheckpointError, reason):
            df.check_checkpoint(self.root)

    def test_valid(self):
        self.write()
        result = df.check_checkpoint(self.root)
        self.assertEqual(result["tensors"], 81)
        self.assertEqual(result["parameters"], 395_158_784)
        self.assertEqual(result["weight_bytes"], 790_317_568)
        self.assertEqual(result["kv_bytes_per_token"], 5120)
        self.assertEqual(result["ring_bytes"], 2112 * 5124)

    def test_wrong_config(self):
        for key, value in [("is_causal", False), ("num_key_value_heads", 8),
                           ("rope_theta", 10000), ("hidden_size", 5120),
                           ("attention_bias", 0)]:
            with self.subTest(key=key):
                old = self.config[key]
                self.config[key] = value
                self.reject(key)
                self.config[key] = old

    def test_wrong_mask(self):
        self.config["dflash_config"]["mask_token_id"] = 248070
        self.reject("mask_token_id")

    def test_wrong_taps(self):
        self.config["dflash_config"]["target_layer_ids"] = [5, 19, 33, 47, 61]
        self.reject("target_layer_ids")

    def test_wrong_shape(self):
        self.header["fc.weight"]["shape"] = [2048, 5120]
        self.reject("fc.weight: expected shape")

    def test_wrong_dtype(self):
        self.header["fc.weight"]["dtype"] = "F16"
        self.reject("expected BF16")

    def test_missing_tensor(self):
        del self.header["norm.weight"]
        self.reject("tensor names differ")

    def test_extra_tensor(self):
        self.header["extra.weight"] = copy.deepcopy(self.header["norm.weight"])
        self.reject("tensor names differ")

    def test_overlap(self):
        self.header["norm.weight"]["data_offsets"] = self.header["hidden_norm.weight"]["data_offsets"][:]
        self.reject("overlap or leave a hole")

    def test_truncated(self):
        self.write(truncate=1)
        with self.assertRaisesRegex(df.CheckpointError, "invalid byte range"):
            df.check_checkpoint(self.root)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(df.CheckpointError, "duplicate JSON key"):
            df.parse_json('{"x": 1, "x": 2}')

    def test_invalid_digest(self):
        self.write()
        with self.assertRaisesRegex(df.CheckpointError, "64 hexadecimal"):
            df.check_checkpoint(self.root, "invalid")


if __name__ == "__main__":
    unittest.main()
