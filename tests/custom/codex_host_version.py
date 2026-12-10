"""Exact version gates for real-client custom acceptance tests."""
import re
import subprocess

BASELINE_VERSION = "0.174.0"
# Automatically select only versions with recorded real-client smoke evidence.
# Native patch acceptance is a separate gate, not implied by this list.
SMOKE_VERSIONS = ("0.174.0", "0.175.0")


class HostVersionBlocked(RuntimeError):
    """A prerequisite failed before the real-client fixture started."""


def require_host_version(executable, expected=BASELINE_VERSION):
    if not executable:
        raise HostVersionBlocked("Codex CLI not found")
    try:
        reported = subprocess.check_output(
            [executable, "--version"], text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise HostVersionBlocked("Cannot query Codex version: " + type(exc).__name__) from exc
    version = reported.split()[-1] if reported else ""
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.+-]+)?", version):
        raise HostVersionBlocked("Unrecognized Codex version output")
    print("Codex client version: " + version, flush=True)
    if expected == "auto":
        if version not in SMOKE_VERSIONS:
            raise HostVersionBlocked(
                "Codex " + version + " is not in the automatic smoke-tested list; "
                "select an exact version explicitly to validate it"
            )
    elif version != expected:
        raise HostVersionBlocked(f"Expected Codex {expected}, found {version}")
    return version
