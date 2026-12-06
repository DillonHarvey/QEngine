"""Resolve the server's disk tier without touching the filesystem or GPU."""
import hashlib
import os


def resolve_disk_cache(requested, budget, profile, model, env):
    # Qwen4 uses the Flash engine's existing persistent archive. Keep the
    # older model families opt-in, and distinguish omitted from explicit off.
    auto = requested is None and getattr(profile, "q35", False)
    if requested is not None and requested.lower() == "auto":
        auto = True
    if auto:
        if profile.family not in ("qwen38-27b", "qwen38-flash-next"):
            return "", 200 if budget is None else budget
        home = env.get("XDG_CACHE_HOME", "")
        if not os.path.isabs(home):
            home = os.path.expanduser("~/.cache")
        key = hashlib.sha256(os.fsencode(os.path.realpath(model))).hexdigest()[:24]
        return os.path.join(home, "qengine", "kv-pool", key), 64 if budget is None else budget
    path = requested or ""
    if path.lower() in ("off", "0"):
        path = ""
    return (os.path.abspath(os.path.expanduser(path)) if path else "",
            200 if budget is None else budget)
