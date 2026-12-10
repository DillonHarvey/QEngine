"""CPU-only contract tests for the independent hardware comparison."""
import unittest
from live_gpu_telemetry import bus_id, compare, FIELDS


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.bus = "00000000:01:00.0"
        self.key = bus_id(self.bus)
        self.row = dict(zip(FIELDS, (self.bus, "NVIDIA GeForce RTX 3090", "3", "16", "4", "16")))
        self.gpu = {"pcie_bus_id": "0000:01:00.0", "gpu_name": self.row["name"],
                    "gpu_display_name": "Test RTX 3090", "gpu_name_source": "Board part number",
                    "pcie_gen": 3, "pcie_width": 16, "pcie_gen_max": 4, "pcie_width_max": 16,
                    "mem_temp": 80, "mem_temp_source": "NVML"}

    def test_exact_match(self):
        rows = {self.key: self.row}
        result = compare([self.gpu], rows, rows, {self.key: 82}, {self.key: "Test RTX 3090"})
        self.assertTrue(all(c["status"] == "PASS" for c in result))

    def test_missing_reference_not_a_pass(self):
        rows = {self.key: self.row}
        result = compare([self.gpu], rows, rows, {}, {})
        skips = {c["field"] for c in result if c["status"] == "SKIP"}
        self.assertEqual(skips, {"retail board SKU", "memory temperature"})

    def test_wrong_bus_and_impossible_width_fail(self):
        rows = {self.key: self.row}
        invalid = dict(self.gpu, pcie_width=32, gpu_name="Wrong")
        checks = compare([invalid], rows, rows, {}, {})
        self.assertIn("pcie_width bound", {c["field"] for c in checks if c["status"] == "FAIL"})
        self.assertIn("NVML name", {c["field"] for c in checks if c["status"] == "FAIL"})
        self.assertTrue(any(c["status"] == "FAIL" for c in compare([dict(self.gpu, pcie_bus_id="bad")], rows, rows, {}, {})))


if __name__ == "__main__":
    unittest.main()
