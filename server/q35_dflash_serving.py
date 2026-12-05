"""Opt-in Qwen4 DFlash2 serving envelope. No downloads or CUDA initialization."""
import os
import math
from pathlib import Path
import runpy


def _preflight(directory):
    validator = Path(__file__).resolve().parents[1] / "tools" / "check_q35_dflash.py"
    if not validator.is_file():
        raise ValueError("Qwen4 DFlash2 checkpoint validator is missing; rebuild from the feature branch")
    return runpy.run_path(str(validator))["check_checkpoint"](directory)


def prepare(args, env=None, validate=_preflight):
    """Resolve mode, validate the local drafter, then apply the initial serving restrictions.

    Do not alter other model families or ordinary Qwen4 MTP starts. Explicit
    DFlash2 never silently falls back at startup. The native runtime can use
    target-only decoding for an individual unsupported request.
    """
    env = os.environ if env is None else env
    args.q35_dflash = False
    if not getattr(args.profile, "q35", False):
        return []
    mode = (env.get("QE_DRAFTER") or "auto").strip().lower()
    if mode not in ("auto", "mtp", "none", "dflash2"):
        raise ValueError("Qwen4 QE_DRAFTER must be auto, mtp, none or dflash2")
    if mode != "dflash2":
        if env.get("QE_DRAFTER"):
            env["QE_DRAFTER"] = mode
        if mode == "none":
            args.mtp_k = 0
        return []

    devs = [x.strip() for x in str(args.devices or "").split(",")]
    if not 1 <= len(devs) <= 2 or any(not x.isdecimal() for x in devs) or len(set(map(int, devs))) != len(devs):
        raise ValueError("Qwen4 DFlash2 requires one or two distinct GPU IDs")
    replicas = str(getattr(args, "replicas", 0) or "0").strip().lower()
    if replicas not in ("0", "1", "off", "no"):
        raise ValueError("Qwen4 DFlash2 requires --replicas 0 (one TP engine)")
    precision = (env.get("QE_DF_PRECISION") or "bf16").strip().lower()
    head = (env.get("QE_DF_HEAD") or "bf16").strip().lower()
    if precision not in ("bf16", "int8"):
        raise ValueError("QE_DF_PRECISION must be bf16 or int8")
    if head not in ("bf16", "reuse"):
        raise ValueError("QE_DF_HEAD must be bf16 or reuse")
    try:
        depth = int(env.get("QE_DF_K") or "7")
    except ValueError as ex:
        raise ValueError("QE_DF_K must be an integer from 1 to 7") from ex
    if not 1 <= depth <= 7:
        raise ValueError("QE_DF_K must be an integer from 1 to 7")
    raw = (env.get("QE_DFLASH") or "").strip()
    if not raw:
        raise ValueError("QE_DRAFTER=dflash2 requires QE_DFLASH pointing to the local RadixArk drafter directory or model.safetensors")
    path = Path(raw).expanduser().resolve()
    weights = path / "model.safetensors" if path.is_dir() else path
    if weights.name != "model.safetensors" or not weights.is_file():
        raise ValueError(f"Qwen4 DFlash2 weights not found: {weights}")
    if weights.parent == Path(args.model).expanduser().resolve():
        raise ValueError("keep DFlash2 weights in a separate directory from the target checkpoint")
    report = validate(weights.parent)
    cache_mode = (env.get("QE_DF_CACHE") or "0").strip()
    if cache_mode not in ("0", "1"):
        raise ValueError("QE_DF_CACHE must be 0 or 1")
    cached = cache_mode == "1"
    if cached:
        total = float(getattr(args, "disk_cache_gb", 64) if
                      "disk_cache_gb" in getattr(args, "given", {}) else 64)
        if not math.isfinite(total) or total < 1:
            raise ValueError("DFlash2 --disk-cache-gb must be finite and at least 1 GiB")
        root = Path(getattr(args, "disk_cache", "") or
                    "~/.cache/qengine/q35-dflash2-shared").expanduser().resolve()
        archive = float(env.get("FLASH_KV_ARCHIVE_GB") or "56")
        prefix = float(env.get("FLASH_PREFIX_GB") or "8")
        if not math.isfinite(archive) or archive <= 0 or not math.isfinite(prefix) or prefix < 0:
            raise ValueError("DFlash2 cache requires a positive archive and nonnegative prefix budget")
        if archive + prefix > 64:
            raise ValueError("DFlash2 cache host archive + pinned prefix budget exceeds 64 GB")
    settings = {
        "QE_DRAFTER": "dflash2", "QE_DFLASH": str(weights),
        "QE_DF_PRECISION": precision, "QE_DF_HEAD": head, "QE_DF_K": str(depth),
        "FLASH_PAR": "tp", "FLASH_MAX_SEQS": "1", "FLASH_GRAPH": "0",
        "FLASH_KV_ARCHIVE_GB": "0", "FLASH_PREFIX_GB": "0", "FLASH_LOOKUP": "0",
        "FLASH_ATTN_CHUNK": "1", "FLASH_DETERMINISTIC": "1",
        "FLASH_MOE_DN_FX": "1", "FLASH_ATTN_DEC": "1",
        "QE_WARMUP": "0",
    }
    if cached:
        settings.update(QE_DF_CACHE="1", FLASH_KV_ARCHIVE_GB=str(archive),
                        FLASH_PREFIX_GB=str(prefix), FLASH_PFB="0")
        # Keep the budget available without eagerly pinning all 64 GB.
        for name, default in (("FLASH_ARCHIVE_HEADROOM_GB", "1"), ("FLASH_CKPT_KEEP", "6")):
            if not env.get(name):
                settings[name] = default
    lines = [f"[settings] DFlash2 serving overrides {key}={env[key]} -> {value}"
             for key, value in settings.items() if key in env and env[key].strip() and env[key] != value]
    env.update(settings)
    env.pop("FLASH_DISK_CACHE", None)
    if cached:
        args.q35_cache_root = str(root)
        args.q35_cache_total_gb = total
        args.disk_cache = str(root / "kv")
        # Reserve 512 MiB for token/toolset index, journal and overhead.
        args.disk_cache_gb = total - 0.5
        if "persist_idle" not in getattr(args, "given", {}):
            args.persist_idle = 15
        lines.append(f"[settings] EXPERIMENTAL shared cache: {root}; "
                     f"{total:g} GiB managed disk ({args.disk_cache_gb:g} GiB target KV), "
                     f"{archive + prefix:g} GB requested host archive + prefixes; rebuild draft tail")
    else:
        if getattr(args, "disk_cache", ""):
            lines.append("[settings] DFlash2 serving: disk conversation cache disabled; QE_DF_CACHE=1 is experimental")
        args.disk_cache = ""
        args.disk_eager = False
        args.bg_archive = 0
    # The existing Python grammar/planner uses mtp_k as the legacy draft
    # count. Keep it zero: DFlash2 depth is independently bounded natively.
    args.mtp_k = 0
    if getattr(args, "temperature", None) is None:
        args.temperature = 0.0
        lines.append("[settings] DFlash2 serving defaults to greedy; explicit sampled requests use target-only decoding")
    elif args.temperature > 0:
        lines.append("[settings] positive default temperature: DFlash2 will be used only for eligible greedy requests")
    args.q35_dflash = True
    lines.append(f"[settings] Qwen4 DFlash2 experimental serving: TP{len(devs)}, depth={depth}, "
                 f"precision={precision}, head={head}, validated {report['tensors']} BF16 tensors; " +
                 ("one slot, bounded target-prefix replay, deterministic target reductions, no CUDA graphs"
                  if cached else "one slot, fresh prompts, deterministic target reductions, no CUDA graphs, no conversation archive"))
    return lines
