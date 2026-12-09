"""CPU-only coverage for optional GPU telemetry."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import gpu_telemetry as gt


class FakeNVML:
    NVML_FI_DEV_MEMORY_TEMP = 82

    def nvmlDeviceGetPciInfo(self, h):
        return SimpleNamespace(busId=b"00000000:05:00.0", domain=0, bus=5)

    def nvmlDeviceGetCurrPcieLinkGeneration(self, h):
        return 4

    def nvmlDeviceGetCurrPcieLinkWidth(self, h):
        return 4

    def nvmlDeviceGetMaxPcieLinkGeneration(self, h):
        return 4

    def nvmlDeviceGetMaxPcieLinkWidth(self, h):
        return 16

    def nvmlDeviceGetFieldValues(self, h, fields):
        assert fields == [82]
        return [SimpleNamespace(nvmlReturn=0, valueType=1,
                                value=SimpleNamespace(uiVal=92))]


class GpuTelemetryTests(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(gt.gpu_details(FakeNVML(), 0), {
            "pcie_bus_id": "00000000:05:00.0", "pcie_gen": 4, "pcie_width": 4,
            "pcie_gen_max": 4, "pcie_width_max": 16, "mem_temp": 92,
            "mem_temp_source": "NVML",
            "gpu_name": None, "gpu_display_name": None, "gpu_name_source": None,
            "gpu_board_vendor": None, "gpu_board_label": None,
            "gpu_part_number": None, "gpu_pci_id": None,
        })

    def test_missing_optional_metrics(self):
        with patch.object(gt, "_windows_memory_temp", return_value=None):
            data = gt.gpu_details(object(), 0)
        self.assertTrue(all(value is None for value in data.values()))
        json.dumps(data, allow_nan=False)

    def test_failed_temperature_preserves_link(self):
        nv = FakeNVML()
        nv.nvmlDeviceGetFieldValues = lambda *a: [
            SimpleNamespace(nvmlReturn=3, valueType=1, value=SimpleNamespace(uiVal=92))]
        nv.nvmlDeviceGetCurrPcieLinkWidth = lambda h: 0
        with patch.object(gt, "_windows_memory_temp", return_value=None):
            data = gt.gpu_details(nv, 0)
        self.assertIsNone(data["mem_temp"])
        self.assertIsNone(data["pcie_width"])
        self.assertEqual(data["pcie_gen"], 4)
        self.assertEqual(data["pcie_width_max"], 16)

    def test_type_aware_temperature(self):
        nv = FakeNVML()
        for value, expected in [(86.5, 86.5), (float("nan"), None), (0, None)]:
            nv.nvmlDeviceGetFieldValues = lambda *a: [
                SimpleNamespace(nvmlReturn=0, valueType=0, value=SimpleNamespace(dVal=value))]
            self.assertEqual(gt._nvml_memory_temp(nv, 0), expected)

    def test_windows_fallback_only_on_missing_nvml(self):
        nv = FakeNVML()
        with patch.object(gt, "_windows_memory_temp", return_value=90) as fallback:
            self.assertEqual(gt.gpu_details(nv, 0)["mem_temp"], 92)
            fallback.assert_not_called()
            nv.nvmlDeviceGetFieldValues = lambda *a: []
            result = gt.gpu_details(nv, 0)
            self.assertEqual(result["mem_temp"], 90)
            self.assertEqual(result["mem_temp_source"], "NVAPI")

    def test_windows_cache_and_disable(self):
        nv = FakeNVML()
        nv.nvmlDeviceGetName = lambda h: "NVIDIA GeForce RTX 3090"
        pci = nv.nvmlDeviceGetPciInfo(0)
        key = ("00000000:05:00.0", "NVIDIA GeForce RTX 3090")
        with patch.object(gt.sys, "platform", "win32"), patch.dict(os.environ, {"QENGINE_NVAPI_MEM_TEMP": "1"}), patch.object(gt, "_FALLBACK", {key: (105, 93, 100)}), patch.object(gt.time, "monotonic", return_value=101):
            self.assertEqual(gt._windows_memory_temp(nv, 0, pci, key[0]), 93)
            with patch.dict(os.environ, {"QENGINE_NVAPI_MEM_TEMP": "0"}):
                self.assertIsNone(gt._windows_memory_temp(nv, 0, pci, key[0]))
        with patch.object(gt.sys, "platform", "win32"), patch.dict(os.environ, {"QENGINE_NVAPI_MEM_TEMP": "1"}), patch.object(gt, "_FALLBACK", {key: (float("inf"), 93, 100)}), patch.object(gt.time, "monotonic", return_value=111):
            self.assertIsNone(gt._windows_memory_temp(nv, 0, pci, key[0]))


if __name__ == "__main__":
    unittest.main()
