"""Read-only physical GPU telemetry cross-check against nvidia-smi and /api/stats."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlparse
from urllib.request import urlopen


FIELDS = ("pci.bus_id", "name", "pcie.link.gen.current", "pcie.link.width.current",
          "pcie.link.gen.max", "pcie.link.width.max")


def bus_id(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"([0-9a-f]+):([0-9a-f]+):([0-9a-f]+)\.([0-9a-f]+)", value.strip(), re.I)
    return tuple(int(x, 16) for x in match.groups()) if match else None


def integer(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def query(fields):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        timeout=15, encoding="utf-8", errors="replace")
    rows = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != len(fields):
            raise ValueError("Unexpected nvidia-smi CSV shape")
        key = bus_id(row[0])
        if key is None or key in rows:
            raise ValueError("Invalid or duplicate physical PCI bus ID")
        rows[key] = dict(zip(fields, (x.strip() for x in row)))
    return rows


def snapshot(dashboard):
    parsed = urlparse(dashboard)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Use a loopback dashboard URL")
    with urlopen(dashboard.rstrip("/") + "/api/stats", timeout=10) as response:
        data = json.loads(response.read(4_000_001))
    return data["gpus"]


def compare(gpus, first, second, temperatures, expected_boards):
    results = []
    def record(bus, field, status, detail=""):
        results.append({"bus": bus, "field": field, "status": status, "detail": detail})
    seen = set()
    for gpu in gpus:
        bus = gpu.get("pcie_bus_id")
        key = bus_id(bus)
        if key is None or key in seen or key not in first or key not in second:
            record(bus, "physical identity", "FAIL", "Missing, duplicate or unmatched PCI bus ID")
            continue
        seen.add(key)
        name = gpu.get("gpu_name")
        record(bus, "NVML name", "PASS" if name == first[key]["name"] else "FAIL",
               f"server={name!r}, driver={first[key]['name']!r}")
        display, source = gpu.get("gpu_display_name"), gpu.get("gpu_name_source")
        if not display or not source:
            record(bus, "board name", "FAIL", "Missing display name or provenance")
        elif key in expected_boards:
            record(bus, "board name", "PASS" if display == expected_boards[key] else "FAIL",
                   f"server={display!r}, expected={expected_boards[key]!r}, source={source!r}")
        else:
            record(bus, "retail board SKU", "SKIP", f"{display!r} ({source}); provide an independently verified --expect-board")
        for field, smi in (("pcie_gen", FIELDS[2]), ("pcie_width", FIELDS[3]),
                           ("pcie_gen_max", FIELDS[4]), ("pcie_width_max", FIELDS[5])):
            actual = gpu.get(field)
            values = [integer(first[key][smi]), integer(second[key][smi])]
            known = {v for v in values if v is not None and v > 0}
            if actual is None and not known:
                record(bus, field, "SKIP", "Driver and server do not expose this metric")
            elif type(actual) is not int or actual <= 0:
                record(bus, field, "FAIL", f"Invalid or missing server value: {actual!r}")
            elif field.endswith("_max") and known and actual not in known:
                record(bus, field, "FAIL", f"server={actual}, driver={values}")
            elif actual in known:
                record(bus, field, "PASS", f"server={actual}, driver={values}")
            else:
                # PCIe can change between asynchronous samples; avoid a false hardware failure.
                record(bus, field, "SKIP", f"Not independently matched: server={actual}, driver={values}")
        for current, maximum in (("pcie_gen", "pcie_gen_max"), ("pcie_width", "pcie_width_max")):
            a, b = gpu.get(current), gpu.get(maximum)
            if type(a) is int and type(b) is int and a > b:
                record(bus, current + " bound", "FAIL", f"{a} > {b}")
        temp, source = gpu.get("mem_temp"), gpu.get("mem_temp_source")
        reference = temperatures.get(key)
        if temp is None:
            record(bus, "memory temperature", "FAIL" if reference is not None else "SKIP",
                   "Driver reports a value but server does not" if reference is not None else "Unavailable")
            if source is not None:
                record(bus, "memory temperature source", "FAIL", "Source must be absent for an absent temperature")
        elif type(temp) not in (int, float) or not 0 < temp < 150 or source not in ("NVML", "NVAPI"):
            record(bus, "memory temperature", "FAIL", f"Invalid value or provenance: {temp!r}, {source!r}")
        elif reference is None:
            record(bus, "memory temperature", "SKIP", f"Server={temp} C ({source}); no independent driver temperature")
        else:
            record(bus, "memory temperature", "PASS" if abs(temp - reference) <= 10 else "SKIP",
                   f"Server={temp} C ({source}), driver={reference} C; samples are asynchronous")
    if not seen:
        record(None, "GPU coverage", "FAIL", "No independently matched GPU")
    for key in expected_boards.keys() - seen:
        record(str(key), "board name", "FAIL", "Expected board not reported by server")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard", default="http://127.0.0.1:9393")
    p.add_argument("--expect-board", action="append", default=[], metavar="PCI_BUS_ID=DISPLAY_NAME")
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    expected = {}
    for item in args.expect_board:
        bus, sep, name = item.partition("=")
        key = bus_id(bus)
        if not sep or not key or not name or key in expected:
            p.error("Invalid or duplicate --expect-board")
        expected[key] = name
    try:
        before = query(FIELDS)
        gpus = snapshot(args.dashboard)
        after = query(FIELDS)
        try:
            temperatures = {key: integer(row["temperature.memory"])
                            for key, row in query(("pci.bus_id", "temperature.memory")).items()}
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            temperatures = {}
        checks = compare(gpus, before, after, temperatures, expected)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print("BLOCKED: " + str(exc), file=sys.stderr)
        return 1
    for check in checks:
        print(f"{check['status']}: {check['bus']} {check['field']}: {check['detail']}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"checks": checks, "passed": all(c["status"] == "PASS" for c in checks)}, indent=2) + "\n",
                           encoding="utf-8")
    if any(c["status"] == "FAIL" for c in checks):
        return 1
    # Explicit partial/skip lines are interpreted by the suite runner.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
