"""Offline GPU identification from NVML and complete PCI subsystem IDs."""
from functools import lru_cache
import json
import os
from pathlib import Path
import re

_ROOT = Path(__file__).resolve().parent
_ALIASES = {
    "10de": "NVIDIA", "1043": "ASUS", "1458": "Gigabyte", "1462": "MSI",
    "3842": "EVGA", "19da": "ZOTAC", "1569": "Palit", "196e": "PNY",
    "1b4c": "GALAX", "7377": "Colorful", "1028": "Dell", "103c": "HP",
    "17aa": "Lenovo", "1025": "Acer", "1558": "Clevo", "10b0": "CardExpert",
}
# Manufacturer-published model codes; only match an exact code from the board,
# not just the chipset or subvendor. Some drivers return an NVIDIA-only P/N.
_PART_NAMES = {
    ("1458", "gv-n5070aorusm-12gd"): ("RTX 5070", "Gigabyte AORUS GeForce RTX 5070 MASTER 12G"),
    ("1458", "gv-n507taorusm-16gd"): ("RTX 5070 Ti", "Gigabyte AORUS GeForce RTX 5070 Ti MASTER 16G"),
}
_MODEL = re.compile(r"\b(?:RTX|GTX|GTS|GT|MX)\s*\d{3,4}(?:\s*(?:Ti|SUPER))?\b", re.I)


def _clean(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())[:256]
    return value if value and value.lower() not in {"n/a", "unknown", "not supported", "[n/a]"} else None


def _query(nv, method, handle):
    try:
        return _clean(getattr(nv, method)(handle))
    except Exception:
        return None


def _pci_pair(value):
    if type(value) is not int or not 0 < value <= 0xffffffff:
        return None
    vendor, device = value & 0xffff, value >> 16
    if vendor in (0, 0xffff) or device in (0, 0xffff):
        return None
    return f"{vendor:04x}", f"{device:04x}"


def _file_version(path):
    try:
        s = path.stat()
        return (s.st_mtime_ns, s.st_ctime_ns, s.st_size, s.st_ino)
    except OSError:
        return None


@lru_cache(maxsize=4)
def _read_names(path, version):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _database():
    path = _ROOT / "gpu_pci_ids.json"
    return _read_names(path, _file_version(path))


def _local_names():
    path = Path(os.environ.get("QENGINE_GPU_NAMES_FILE") or str(_ROOT / "gpu_names.local.json"))
    return {k.lower(): v for k, v in _read_names(path, _file_version(path)).items()}


def _model(name):
    match = _MODEL.search(name or "")
    return re.sub(r"\s+", "", match.group(0)).lower() if match else None


def _board_title(vendor, name):
    if not name:
        return None
    if not vendor or vendor.lower() in name.lower():
        return name
    if vendor != "NVIDIA" and name.lower().startswith("nvidia "):
        name = name[7:]
    return f"{vendor} {name}"


def gpu_identity(nv, handle, pci):
    """A name and its provenance, never an inferred retail variant."""
    name = _query(nv, "nvmlDeviceGetName", handle)
    part = _query(nv, "nvmlDeviceGetBoardPartNumber", handle)
    device = _pci_pair(getattr(pci, "pciDeviceId", None))
    subsystem = _pci_pair(getattr(pci, "pciSubSystemId", None))
    hardware_id = ":".join((*device, *subsystem)) if device and subsystem else None
    subvendor = subsystem[0] if subsystem else None
    db = _database()
    vendors = db.get("vendors", {})
    vendor = (_ALIASES.get(subvendor) or _clean(vendors.get(subvendor))) if subvendor else None
    subsystems = db.get("subsystems", {})
    label = _clean(subsystems.get(hardware_id)) if hardware_id else None
    display = _board_title(vendor, name)
    source = ("PCI vendor + NVML" if vendor and display != name else "NVML") if display else None
    # PCI labels can be system names, not GPU SKUs. Only promote labels that
    # actually contain the same GPU model; keep all other labels as metadata.
    if label and _model(name) and _model(label) == _model(name):
        # Prefer informative board labels over generic silicon/device names.
        if re.search(r"\b(?:AORUS|MASTER|VENTUS|GAMING|STRIX|TUF|TRIO|XC3|FTW3|FOUNDERS|TWIN EDGE|AMP|SUPRIM|EAGLE|WINDFORCE|TURBO|DUAL|JETSTREAM|PHANTOM|HOF|OC)\b", label, re.I):
            display, source = _board_title(vendor, label), "PCI subsystem database"
    sku = _PART_NAMES.get((subvendor, re.sub(r"\s+", "", part or "").lower()))
    if sku and _model(sku[0]) == _model(name):
        display, source = sku[1], "Board part number"
    if hardware_id:
        local = _local_names()
        bus = (_clean(getattr(pci, "busId", None)) or "").lower()
        override = _clean(local.get(f"{bus}/{hardware_id}")) or _clean(local.get(hardware_id))
        if override:
            display, source = override, "Local override"
    return {"gpu_name": name, "gpu_display_name": display, "gpu_name_source": source,
            "gpu_board_vendor": vendor, "gpu_board_label": label,
            "gpu_part_number": part, "gpu_pci_id": hardware_id}
