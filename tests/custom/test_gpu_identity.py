"""CPU-only GPU identity regression tests; no NVIDIA driver required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
import gpu_identity as gi


def pci(device=0x2f04, vendor=0x1458, subsystem=0x1234):
    return SimpleNamespace(pciDeviceId=(device << 16) | 0x10de,
                           pciSubSystemId=(subsystem << 16) | vendor,
                           busId=b"00000000:05:00.0")


def nv(name=b"NVIDIA GeForce RTX 5070", part=None):
    return SimpleNamespace(nvmlDeviceGetName=lambda h: name,
                           nvmlDeviceGetBoardPartNumber=lambda h: part)


class GpuIdentityTests(unittest.TestCase):
    def setUp(self):
        for name, value in [("_database", {}), ("_local_names", {})]:
            p = patch.object(gi, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_vendor_and_chip_not_guessed_variant(self):
        d = gi.gpu_identity(nv(), 0, pci())
        self.assertEqual(d["gpu_display_name"], "Gigabyte GeForce RTX 5070")
        self.assertEqual(d["gpu_pci_id"], "10de:2f04:1458:1234")
        self.assertEqual(d["gpu_name_source"], "PCI vendor + NVML")

    def test_exact_manufacturer_part_number(self):
        d = gi.gpu_identity(nv(part="GV-N5070AORUS M-12GD"), 0, pci())
        self.assertEqual(d["gpu_display_name"], "Gigabyte AORUS GeForce RTX 5070 MASTER 12G")
        self.assertEqual(d["gpu_name_source"], "Board part number")
        d = gi.gpu_identity(nv("NVIDIA GeForce RTX 5070 Ti", "GV-N507TAORUS M-16GD"), 0, pci(device=0x2c05))
        self.assertEqual(d["gpu_display_name"], "Gigabyte AORUS GeForce RTX 5070 Ti MASTER 16G")
        d = gi.gpu_identity(nv(part="GV-N507TAORUS M-16GD"), 0, pci())
        self.assertEqual(d["gpu_display_name"], "Gigabyte GeForce RTX 5070")

    def test_exact_subsystem_and_no_cross_gpu_name(self):
        gi._database.return_value = {"subsystems": {"10de:2204:1462:3881": "MSI RTX 3090 VENTUS 3X OC"}}
        model = nv("NVIDIA GeForce RTX 3090")
        d = gi.gpu_identity(model, 0, pci(0x2204, 0x1462, 0x3881))
        self.assertEqual(d["gpu_display_name"], "MSI RTX 3090 VENTUS 3X OC")
        self.assertEqual(d["gpu_name_source"], "PCI subsystem database")
        d = gi.gpu_identity(model, 1, pci(0x2204, 0x1462, 0x3882))
        self.assertEqual(d["gpu_display_name"], "MSI GeForce RTX 3090")

    def test_shipped_database_identifies_both_3090_boards(self):
        import json
        gi._database.return_value = json.loads((Path(gi.__file__).parent / "gpu_pci_ids.json").read_text(encoding="utf-8"))
        model = nv("NVIDIA GeForce RTX 3090")
        for index in (0, 1):
            d = gi.gpu_identity(model, index, pci(0x2204, 0x1458, 0x4039))
            self.assertEqual(d["gpu_display_name"], "Gigabyte AORUS GeForce RTX 3090 XTREME WATERFORCE 24G")
            self.assertEqual(d["gpu_name_source"], "PCI subsystem database")
            d = gi.gpu_identity(model, 1 - index, pci(0x2204, 0x1462, 0x3881))
            self.assertEqual(d["gpu_display_name"], "MSI RTX 3090 VENTUS 3X OC")
        d = gi.gpu_identity(model, 0, pci(0x2204, 0x1458, 0x4038))
        self.assertEqual(d["gpu_display_name"], "Gigabyte GeForce RTX 3090")

    def test_system_label_does_not_replace_gpu_name(self):
        gi._database.return_value = {"subsystems": {"10de:2f04:1458:1234": "Desktop Gaming PC"}}
        d = gi.gpu_identity(nv(), 0, pci())
        self.assertEqual(d["gpu_display_name"], "Gigabyte GeForce RTX 5070")
        self.assertEqual(d["gpu_board_label"], "Desktop Gaming PC")

    def test_override_can_distinguish_same_ids_by_bus(self):
        gi._local_names.return_value = {"10de:2f04:1458:1234": "Board A", "00000000:05:00.0/10de:2f04:1458:1234": "Board B"}
        self.assertEqual(gi.gpu_identity(nv(), 0, pci())["gpu_display_name"], "Board B")
        other = pci()
        other.busId = b"00000000:01:00.0"
        self.assertEqual(gi.gpu_identity(nv(), 1, other)["gpu_display_name"], "Board A")

    def test_database_cache_reloads_changed_file(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gpu_pci_ids.json"
            path.write_text('{"subsystems": {}}', encoding="utf-8")
            first = gi._read_names(path, gi._file_version(path))
            self.assertEqual(first, {"subsystems": {}})
            path.write_text('{"subsystems": {"10de:2204:1458:4039": "WATERFORCE"}}', encoding="utf-8")
            self.assertEqual(gi._read_names(path, gi._file_version(path))["subsystems"]["10de:2204:1458:4039"], "WATERFORCE")

    def test_missing_or_invalid_ids(self):
        self.assertTrue(all(x is None for x in gi.gpu_identity(object(), 0, None).values()))
        self.assertEqual(gi.gpu_identity(nv(), 0, None)["gpu_display_name"], "NVIDIA GeForce RTX 5070")
        invalid = pci(subsystem=0xffff)
        self.assertIsNone(gi.gpu_identity(nv(), 0, invalid)["gpu_pci_id"])


if __name__ == "__main__":
    unittest.main()
