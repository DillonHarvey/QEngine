"""Optional GPU-card telemetry. No CUDA work or dependency on inference state."""
import math
import os
import re
import subprocess
import sys
import threading
import time

try:
    from .gpu_identity import gpu_identity
except ImportError:
    from gpu_identity import gpu_identity

# Optional fields must never abort the existing GPU poll.
def _query(nv, name, handle):
    try:
        return getattr(nv, name)(handle)
    except Exception:
        return None


def _positive_int(value):
    return value if type(value) is int and 0 < value < 65536 else None


def _text(value):
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    return value if isinstance(value, str) and value else None


def _valid_temp(value):
    return value if type(value) in (int, float) and math.isfinite(value) and 0 < value < 150 else None


def _nvml_memory_temp(nv, handle):
    try:
        field = nv.nvmlDeviceGetFieldValues(
            handle, [getattr(nv, "NVML_FI_DEV_MEMORY_TEMP", 82)]
        )[0]
        if field.nvmlReturn != 0:
            return None
        # Respect the union's actual value type; a failed field can contain garbage.
        for name, default, member in (
            ("NVML_VALUE_TYPE_DOUBLE", 0, "dVal"),
            ("NVML_VALUE_TYPE_UNSIGNED_INT", 1, "uiVal"),
            ("NVML_VALUE_TYPE_UNSIGNED_LONG", 2, "ulVal"),
            ("NVML_VALUE_TYPE_UNSIGNED_LONG_LONG", 3, "ullVal"),
            ("NVML_VALUE_TYPE_SIGNED_LONG_LONG", 4, "sllVal"),
            ("NVML_VALUE_TYPE_SIGNED_INT", 5, "siVal"),
        ):
            if field.valueType == getattr(nv, name, default):
                return _valid_temp(getattr(field.value, member))
    except Exception:
        pass
    return None


# GeForce RTX 3090/3090 Ti on Windows may not expose memory temperature via NVML.
# Use the driver DLL's read-only NVAPI thermal sensor interface in an isolated
# process. It is undocumented, so restrict it to the known Ampere models,
# require an unambiguous bus match, and treat all failures as unavailable.
# ABI reference: LibreHardwareMonitor/LibreHardwareMonitorLib/Interop/NvApi.cs
# and Hardware/Gpu/NvidiaGpu.cs (thermal sensors v2, Ampere memory channel 9).
_AMPERE = re.compile(r"(?:NVIDIA )?GeForce RTX 3090(?: Ti)?", re.I)
_FALLBACK_LOCK = threading.Lock()
_FALLBACK = {}  # (PCI bus ID, model): (next attempt, value, sample time)


def _nvapi_probe(bus, model):
    import ctypes as c

    if sys.platform != "win32" or not _AMPERE.fullmatch(model):
        return None
    dll = c.CDLL("nvapi64.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    query = dll.nvapi_QueryInterface
    query.argtypes = [c.c_uint32]
    query.restype = c.c_void_p

    def bind(code, *args):
        address = query(code)
        if not address:
            raise RuntimeError("NVAPI interface unavailable")
        return c.CFUNCTYPE(c.c_int, *args)(address)

    handle = c.c_void_p
    uint = c.c_uint32
    if bind(0x0150E828)() != 0:
        return None
    enumerate_gpus = bind(0xE5AC921F, c.POINTER(handle), c.POINTER(c.c_int))
    get_bus = bind(0x1BE0B8E5, handle, c.POINTER(uint))
    get_name = bind(0xCEEE8E9F, handle, c.POINTER(c.c_char))
    handles, count = (handle * 64)(), c.c_int()
    if enumerate_gpus(handles, c.byref(count)) != 0 or not 0 < count.value <= 64:
        return None
    matches = []
    for h in handles[:count.value]:
        actual_bus = uint()
        if not h or get_bus(h, c.byref(actual_bus)) != 0:
            return None  # Cannot prove uniqueness.
        if actual_bus.value == bus:
            matches.append(h)
    if len(matches) != 1:
        return None
    h = matches[0]
    name = c.create_string_buffer(64)
    if get_name(h, name) != 0:
        return None
    normalize = lambda s: s.lower().removeprefix("nvidia ")
    if normalize(name.value.decode("ascii")) != normalize(model):
        return None

    class Sensors(c.Structure):
        _fields_ = [("version", uint), ("mask", uint),
                    ("reserved", c.c_int32 * 8), ("temperatures", c.c_int32 * 32)]

    get_sensors = bind(0x65FE3AAD, handle, c.POINTER(Sensors))
    sensors = Sensors()
    sensors.version = c.sizeof(Sensors) | (2 << 16)
    sensors.mask = (1 << 10) - 1
    if get_sensors(h, c.byref(sensors)) != 0:
        return None
    return _valid_temp(sensors.temperatures[9] / 256.0)


def _refresh_fallback(key, bus, model):
    value = None
    try:
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--nvapi-memory", str(bus), model],
            capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        value = _valid_temp(float(result.stdout.strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    finally:
        now = time.monotonic()
        with _FALLBACK_LOCK:
            _FALLBACK[key] = (now + (5 if value is not None else 30), value, now)


def _windows_memory_temp(nv, handle, pci, bus_id):
    if (sys.platform != "win32" or os.environ.get("QENGINE_NVAPI_MEM_TEMP") == "0"
            or not bus_id or pci is None or getattr(pci, "domain", None) != 0):
        return None
    bus = getattr(pci, "bus", None)
    model = _text(_query(nv, "nvmlDeviceGetName", handle))
    if type(bus) is not int or not 0 <= bus <= 255 or not model or not _AMPERE.fullmatch(model):
        return None
    key = (bus_id, model)
    now = time.monotonic()
    with _FALLBACK_LOCK:
        due, value, sampled = _FALLBACK.get(key, (0, None, 0))
        if now >= due:
            # Reserve before starting; at most one bounded child per GPU at once.
            _FALLBACK[key] = (float("inf"), value, sampled)
            try:
                threading.Thread(target=_refresh_fallback, args=(key, bus, model),
                                 daemon=True, name="gpu-memory-temp").start()
            except RuntimeError:
                _FALLBACK[key] = (now + 30, None, now)
                return None
        return value if now - sampled <= 10 else None


def gpu_details(nv, handle):
    """Return JSON-safe optional fields independently of one another."""
    pci = _query(nv, "nvmlDeviceGetPciInfo", handle)
    bus_id = _text(getattr(pci, "busId", None))
    memory_temp = _nvml_memory_temp(nv, handle)
    source = "NVML" if memory_temp is not None else None
    if memory_temp is None:
        memory_temp = _windows_memory_temp(nv, handle, pci, bus_id)
        if memory_temp is not None:
            source = "NVAPI"
    return {
        **gpu_identity(nv, handle, pci),
        "pcie_bus_id": bus_id,
        "pcie_gen": _positive_int(_query(nv, "nvmlDeviceGetCurrPcieLinkGeneration", handle)),
        "pcie_width": _positive_int(_query(nv, "nvmlDeviceGetCurrPcieLinkWidth", handle)),
        "pcie_gen_max": _positive_int(_query(nv, "nvmlDeviceGetMaxPcieLinkGeneration", handle)),
        "pcie_width_max": _positive_int(_query(nv, "nvmlDeviceGetMaxPcieLinkWidth", handle)),
        "mem_temp": memory_temp,
        "mem_temp_source": source,
    }


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--nvapi-memory":
        sys.exit(2)
    try:
        value = _nvapi_probe(int(sys.argv[2]), sys.argv[3])
    except Exception:
        value = None
    if value is None:
        sys.exit(1)
    print(value)
