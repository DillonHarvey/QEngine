"""GPU restart regression: python tests/test_q35_persistent_kv.py --model /path/to/Qwen4 --devices 0,1.

Uses a temporary cache and a private port. No existing prompt cache is deleted.
Verifies default persistence without --disk-cache, graceful shutdown, first-request
reuse and independent pinned-prefix restoration. Requires the Qwen4 native build.
"""
import argparse
import contextlib
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

import requests

ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def server(args, work, run):
    env = dict(os.environ, XDG_CACHE_HOME=str(work), QE_WARMUP="0",
               FLASH_DISK_MIN_TOKENS="512", FLASH_CKPT_MIN="512")
    cmd = [sys.executable, str(ROOT / "server/app.py"), "--model", str(Path(args.model).resolve()),
           "--devices", args.devices, "--max-ctx", "32K", "--host", "127.0.0.1",
           "--port", str(args.port), "--metrics-port", "0", "--log-file", "0",
           "--stats-file", str(work / "stats.json"), "--persist-idle", "0",
           "--disk-cache-gb", "8"]
    base = f"http://127.0.0.1:{args.port}"
    log = work / f"server-{run}.log"
    with log.open("w") as out:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if p.poll() is not None:
                    raise RuntimeError(f"server exited: {p.returncode}")
                try:
                    response = requests.get(base + "/v1/models", timeout=2)
                    response.raise_for_status()
                    name = response.json()["data"][0]["id"]
                    break
                except (requests.RequestException, KeyError, IndexError, ValueError):
                    time.sleep(1)
            else:
                raise RuntimeError("server startup timed out")
            yield base, name
            p.send_signal(signal.SIGTERM)
            if p.wait(timeout=900) != 0:
                raise RuntimeError(f"graceful shutdown failed: {p.returncode}")
        except BaseException:
            if p.poll() is None:
                p.kill()
                p.wait()
            print(log.read_text(errors="replace")[-16000:], file=sys.stderr)
            raise


def ask(base, name, system, user):
    start = time.monotonic()
    response = requests.post(base + "/v1/chat/completions", timeout=300, json={
        "model": name, "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}],
        "temperature": 0, "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False}})
    response.raise_for_status()
    usage = response.json()["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"prompt={usage['prompt_tokens']} cached={cached} request_s={time.monotonic()-start:.2f}", flush=True)
    return usage["prompt_tokens"], cached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--devices", default="0,1")
    ap.add_argument("--port", type=int, default=18091)
    args = ap.parse_args()
    import json
    cfg = json.loads((Path(args.model) / "config.json").read_text())
    assert cfg.get("model_type", "").startswith("qwen4_moe"), "requires Qwen4-35B-A3B"
    rng = random.Random(6741)
    words = "state buffer engine token cache archive layer memory kernel vector stream index prefix region checkpoint".split()
    system = "Read the following reference. Answer in one word. " + " ".join(rng.choice(words) for _ in range(4200))
    question = "Answer yes."
    with tempfile.TemporaryDirectory(prefix="q35-kv-restart-") as tmp:
        work = Path(tmp)
        with server(args, work, 1) as (base, name):
            n, cold = ask(base, name, system, question)
            assert n > 2048 and cold == 0, (n, cold)
        cache = work / "qengine" / "kv-pool"
        assert list(cache.rglob("*.qfk")), "no persistent files after graceful shutdown"
        with server(args, work, 2) as (base, name):
            n2, warm = ask(base, name, system, question)
            assert n2 == n and warm >= n // 2, (n2, warm)
        # Keep ONLY independently saved system/tool prefixes in this test's
        # temporary cache. A different user turn must still reuse the prefix.
        assert list(cache.rglob("pin_*.qfk")), "no independently saved pinned prefix"
        for file in cache.rglob("*.qfk"):
            if not file.name.startswith("pin_"):
                file.unlink()
        with server(args, work, 3) as (base, name):
            n3, reused = ask(base, name, system, "Answer no.")
            assert reused >= n3 // 2, (n3, reused)
    print("PASS: persistent KV and independent prefix restored after restart")


if __name__ == "__main__":
    main()
