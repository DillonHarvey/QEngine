"""[qwen4-replica] Replica-per-card server mode (plan W6).

A model that fits one card (Qwen4-35B-A3B) runs as N independent one-card engines: N worker processes (server/app.py
each, one card, its own scheduler / step thread / KV pool / RAM archive / prefix cache, serving on a Unix socket) behind
this router, which owns the public port and has no engine.

Why worker processes and not N engines in one process: the engine library keeps process-wide state (pinned-memory
records, the driver gate, the host-RAM plan, lookup switches) and was built and tested as one engine per process; a
worker has exactly the tested one-card path. The only host memory worth sharing is the n-gram table (20.8 GB): the router
copies the n-gram file into a memfd (no name in /dev/shm: nothing is left behind if the router is killed, no collision
between servers or containers, not bounded by the /dev/shm size), space reserved up front with posix_fallocate (no
SIGBUS later; on failure every worker pins its own copy), filled while the workers load and then sealed against
growing; every worker maps and registers the same pages (FLASH_NGRAM_FD, flash.cu pin_host_memfd). Review M10-M12.

Routing (one decision per request, the event loop's thread, no locks):
- a request's prefix is a hash chain over its messages (tools + system first); every replica that served a request
  holds the chain's hashes (LRU, QE_REPLICA_KEYS entries);
- the longest held prefix per replica, in characters; if the best is at least QE_REPLICA_STICKY_CHARS (4,000, about
  1K tokens) the request goes to the least loaded replica among those within 90 % of the best (sticky: the prompt
  cache and the RAM archive of that conversation live there); identical complete prefixes are sticky even below
  the threshold; shared instructions/tools are recorded separately from the first message;
- otherwise to the least loaded replica (requests in flight), ties to the one that took fewer new conversations;
- imbalance: when the sticky choice has QE_REPLICA_IMB (2) more requests in flight than the least loaded replica and
  re-reading the prefix there costs at most QE_REPLICA_MIGRATE_S (1.5 s at QE_REPLICA_PREFILL_TPS 7,000 tok/s, about
  3.5 characters per token), the request moves (the other replica prefills it; the archives are per process, so a move
  is a re-prefill, not a copy).
"""
import asyncio
import collections
import ctypes
import sys
IS_WIN = sys.platform == "win32"  # [win] workers on localhost TCP ports, no memfd / fcntl / prctl
if not IS_WIN:
    import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid

import httpx
import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from qe_env import env_float, env_int, env_str

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
STICKY_CHARS = env_int("QE_REPLICA_STICKY_CHARS", 4000)
IMB = env_int("QE_REPLICA_IMB", 2)
MIGRATE_S = env_float("QE_REPLICA_MIGRATE_S", 1.5)
PREFILL_TPS = env_float("QE_REPLICA_PREFILL_TPS", 7000.0)
CHARS_PER_TOK = 3.5
KEYS = env_int("QE_REPLICA_KEYS", 200000)
LOG_ROUTES = env_int("QE_REPLICA_LOG", 0)
# flags of the router's command line that each worker gets its own value of (name -> takes a value)
OWN = {"--replicas": True, "--devices": True, "--port": True, "--host": True, "--metrics-port": True,
       "--log-file": True, "--stats-file": True, "--disk-cache": True, "--uds": True}
HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}


from cache_routing import prefix_chain, cached_match


def worker_argv(argv, i, sock, args, n):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        k = a.split("=", 1)[0]
        if k in OWN:
            skip = OWN[k] and "=" not in a
            continue
        out.append(a)
    out += ["--replicas", "0", "--devices", "0", "--uds", sock, "--host", "127.0.0.1", "--port", "0",
            "--metrics-port", str(args.metrics_port + i if args.metrics_port else 0)]
    out += ["--log-file", "0"]  # (review L16: every worker line is in the router's log already, prefixed [r<i>])
    st = os.path.expanduser(args.stats_file)
    out += ["--stats-file", (st[:-5] if st.endswith(".json") else st) + f".r{i}.json"]
    if args.disk_cache:
        out += ["--disk-cache", os.path.join(args.disk_cache, f"r{i}")]
    return out


# (Linux ABI values: some Python builds lack os.memfd_create and the fcntl seal names)
MFD_CLOEXEC, MFD_ALLOW_SEALING = 1, 2
F_ADD_SEALS, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1033, 1, 2, 4


def _memfd_create(name):
    f = getattr(os, "memfd_create", None)
    if f is not None:
        return f(name.decode(), MFD_CLOEXEC | MFD_ALLOW_SEALING)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(ctypes.c_char_p(name), ctypes.c_uint(MFD_CLOEXEC | MFD_ALLOW_SEALING))
    if fd < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))
    return fd


def _exiting(pid):
    """The process has started to exit (PF_EXITING in /proc/<pid>/stat), e.g. after a SIGKILL."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            st = f.read()
        return (int(st[st.rindex(")") + 2:].split()[6]) & 0x4) != 0 or st[st.rindex(")") + 2] in "ZX"
    except (OSError, ValueError, IndexError):
        return False


def ngram_memfd(model):
    """(fd, path, size) of a memfd for a byte copy of the model's INT8 n-gram file, its pages reserved now
    (posix_fallocate); None when there is no such file or no room (then each worker pins its own copy, as before)."""
    if IS_WIN:  # [win] no memfd: each worker pins its own copy (2 x 20.8 GB is fine on a large host)
        return None
    path = os.path.join(model, "ngram_int8.safetensors")
    try:
        size = os.stat(path).st_size
    except OSError:
        return None
    try:
        fd = _memfd_create(b"qe-ngram")
    except OSError as ex:
        print(f"[replica] n-gram table not shared (memfd: {ex}): each replica pins its own copy", flush=True)
        return None
    try:
        os.posix_fallocate(fd, 0, size)
    except OSError as ex:
        os.close(fd)
        print(f"[replica] n-gram table not shared: no room for {size / 1e9:.1f} GB of shared memory ({ex}); each replica "
              f"pins its own copy", flush=True)
        return None
    return fd, path, size


def fill_memfd(fd, path, size, threads=16):
    """Copy the file into the memfd (parallel preads into a shared mapping), then seal it: F_SEAL_GROW tells the
    workers it is complete. A failure leaves size 0 (sealed too): the workers see the mismatch and pin their own copy."""
    import mmap
    t0 = time.time()
    ok = False
    try:
        src = os.open(path, os.O_RDONLY)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        mv = memoryview(mm)
        blk = 64 << 20
        err = []

        def part(t):
            try:
                for o in range(t * blk, size, threads * blk):
                    want, got = min(blk, size - o), 0
                    while got < want:
                        k = os.preadv(src, [mv[o + got:o + want]], o + got)
                        if k <= 0:
                            raise OSError(f"short read at {o + got}")
                        got += k
            except Exception as ex:  # noqa
                err.append(ex)

        th = [threading.Thread(target=part, args=(t,)) for t in range(threads)]
        for x in th:
            x.start()
        for x in th:
            x.join()
        mv.release()
        mm.close()
        try:
            os.posix_fadvise(src, 0, size, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        os.close(src)
        if err:
            raise err[0]
        ok = True
    except Exception as ex:  # noqa
        print(f"[replica] n-gram table copy failed ({ex}): each replica pins its own copy", flush=True)
        os.ftruncate(fd, 0)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL)
    if ok:
        print(f"[replica] n-gram table copied to shared memory: {size / 1e9:.1f} GB in {time.time() - t0:.1f} s", flush=True)


class Router:
    def __init__(self, args, n):
        self.args, self.n = args, n
        vis = [v for v in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if v.strip()]
        devs = [int(d) for d in args.devices.split(",")[:n]]
        if vis and any(d >= len(vis) for d in devs):  # (review L12: an index past the visible list was taken as a
            sys.exit(f"--replicas: --devices {args.devices} names a card that CUDA_VISIBLE_DEVICES={','.join(vis)} "
                     "does not have")                # physical id, so two replicas could share a card)
        self.cards = [vis[d] if d < len(vis) else str(d) for d in devs]
        if len(set(self.cards)) < n:
            sys.exit(f"--replicas {n}: two replicas would share a card ({', '.join(self.cards)})")
        # (review L16: a private directory; an existing one must be ours and not open to others)
        if IS_WIN:  # [win] each worker serves on a free localhost TCP port ("tcp:<port>" in --uds)
            import socket
            self.rundir = None
            self.socks = []
            for _ in range(n):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as so:
                    so.bind(("127.0.0.1", 0))
                    self.socks.append(f"tcp:{so.getsockname()[1]}")
        else:
            self.rundir = os.path.join(env_str("XDG_RUNTIME_DIR") or "/tmp", f"qengine-replicas-{os.getpid()}")
            os.makedirs(self.rundir, mode=0o700, exist_ok=True)
            st = os.lstat(self.rundir)
            if st.st_uid != os.getuid() or (st.st_mode & 0o077) or not os.path.isdir(self.rundir) or os.path.islink(self.rundir):
                sys.exit(f"--replicas: {self.rundir} exists and is not a private directory of this user")
            self.socks = [os.path.join(self.rundir, f"r{i}.sock") for i in range(n)]
        self.ngfd = None
        self.procs = [None] * n
        self.up = [False] * n
        self.ready = False
        self.load = [0] * n          # requests in flight per replica
        self.newconv = [0] * n       # requests that started a conversation there
        self.served = [0] * n
        self.moves = 0
        self.sticky = 0
        self.keys = collections.OrderedDict()  # chain hash -> {replica: time}
        self.clients = [None] * n
        self.exit_code = 0
        self.misses = [0] * n        # failed /health probes in a row (review M13)
        self.backoff = [2.0] * n
        self.restarts = [0] * n
        self.signaled = set()
        self.up_since = [0.0] * n

    # ---- workers
    def spawn(self):
        ng = ngram_memfd(self.args.model)
        if ng is not None:
            self.ngfd = ng[0]
            threading.Thread(target=fill_memfd, args=ng, daemon=True).start()
        for i in range(self.n):
            self.spawn_one(i)
        threading.Thread(target=self._watch, daemon=True).start()

    def spawn_one(self, i):
        env = dict(getattr(self.args, "env0", None) or os.environ)  # (as started: parse_args set its own variables)
        env.pop("QE_DEVICES", None)
        env.update(CUDA_VISIBLE_DEVICES=self.cards[i], QE_REPLICAS="0", QE_REPLICA_ID=str(i),
                   QE_RUNSH_DEVICES="given", QE_REPLICA_PARENT=str(os.getpid()))
        if self.args.disk_cache:
            env["QE_REPLICA_COMPACTION_DIR"] = os.path.abspath(
                os.path.join(self.args.disk_cache, "codex-compaction"))
        else:
            env.pop("QE_REPLICA_COMPACTION_DIR", None)
        env.pop("FLASH_NGRAM_FD", None)
        if self.ngfd is not None:
            env["FLASH_NGRAM_FD"] = str(self.ngfd)
        # review M14: each worker plans 1/N of the host (reserve and the shared table once) and 1/N of the default archive /
        # prefix budgets; a user's FLASH_KV_ARCHIVE_GB / FLASH_PREFIX_GB is per replica (issue #72; flash_capi.cpp QE_REPLICA_SHARE)
        env["QE_REPLICA_SHARE"] = str(self.n)
        if env_str("QE_SCHED_TRACE"):
            env["QE_SCHED_TRACE"] = env_str("QE_SCHED_TRACE") + f".r{i}"
        try:
            if not IS_WIN:
                os.unlink(self.socks[i])
        except OSError:
            pass
        cmd = [sys.executable, os.path.join(ROOT, "server", "app.py")] + worker_argv(sys.argv[1:], i, self.socks[i], self.args, self.n)
        kw = {} if IS_WIN else {"pass_fds": (self.ngfd,) if self.ngfd is not None else ()}  # [win] (no pass_fds)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ROOT, **kw)
        self.misses[i] = 0
        self.procs[i] = p
        threading.Thread(target=self._pipe, args=(i, p), daemon=True).start()
        print(f"[replica] r{i}: GPU {self.cards[i]}, pid {p.pid}, socket {self.socks[i]}", flush=True)

    def _pipe(self, i, p):
        tag = f"[r{i}] ".encode()
        out = sys.stdout.buffer
        for line in iter(p.stdout.readline, b""):
            try:
                out.write(tag + line)
                out.flush()
            except Exception:
                pass

    def _watch(self):
        """Exited workers: during the first start the server stops (as a single server whose load fails); later the
        replica is taken out of the routing and restarted after a back-off (2 s, doubling to 60 s; reset after 10
        minutes up). Review M15."""
        due = [None] * self.n
        while not self.stopping:
            now = time.time()
            for i, p in enumerate(self.procs):
                if self.stopping:  # (shutdown: stop_workers collects the exit codes)
                    return
                if p is not None and self.up[i] and p.poll() is None and _exiting(p.pid):
                    # a killed worker with 20 GB pinned and a CUDA context takes seconds to exit, its socket still
                    # accepting: out of the routing now, restarted once it is gone (drill_2)
                    self.up[i] = False
                    print(f"[replica] r{i} (pid {p.pid}) is exiting: out of the routing", flush=True)
                if p is not None and p.poll() is not None:
                    rc = p.returncode
                    rc = 128 - rc if rc < 0 else rc
                    self.up[i] = False
                    self.procs[i] = None
                    print(f"[replica] r{i} (GPU {self.cards[i]}, pid {p.pid}) exited with {rc}"
                          + ("" if self.ready else " during start-up"), flush=True)
                    if not self.ready:
                        self.exit_code = rc or 1
                        print("[replica] a replica failed to start: stopping the server", flush=True)
                        self.stopping = True
                        if self.server is not None:
                            self.server.should_exit = True
                        return
                    if now - self.up_since[i] > 600:
                        self.backoff[i] = 2.0
                    due[i] = now + self.backoff[i]
                    print(f"[replica] r{i}: restart in {self.backoff[i]:.0f} s; serving on {sum(self.up)} of {self.n} "
                          f"replicas meanwhile", flush=True)
                    self.backoff[i] = min(60.0, self.backoff[i] * 2)
                if self.procs[i] is None and due[i] is not None and now >= due[i]:
                    due[i] = None
                    self.restarts[i] += 1
                    self.spawn_one(i)
            time.sleep(0.5)

    def kill_hung(self, i, why):
        p = self.procs[i]
        self.up[i] = False
        if p is not None and p.poll() is None:
            print(f"[replica] r{i} (pid {p.pid}) {why}: SIGKILL, restart follows", flush=True)
            try:
                p.kill()
            except OSError:
                pass

    stopping = False
    server = None

    def signal_workers(self):
        # once per process: after its server loop a worker takes a second SIGTERM as "exit now" (it would cut its
        # disk-cache save)
        for p in self.procs:
            if p is not None and p.poll() is None and p.pid not in self.signaled:
                self.signaled.add(p.pid)
                try:
                    if IS_WIN:  # [win] no SIGTERM delivery: TerminateProcess (the worker holds no state worth saving)
                        p.terminate()
                    else:
                        p.send_signal(signal.SIGTERM)
                except OSError:
                    pass

    def stop_workers(self, wait_s=120.0):
        self.stopping = True
        live = [(i, p) for i, p in enumerate(self.procs) if p is not None and p.poll() is None]
        self.signal_workers()  # (the ones not signalled yet)
        t0 = time.time()
        for i, p in live:
            try:
                p.wait(max(1.0, wait_s - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                print(f"[replica] r{i} pid {p.pid} still running after {wait_s:.0f} s: SIGKILL", flush=True)
                p.kill()
                p.wait()
            print(f"[replica] r{i} stopped (exit {p.returncode})", flush=True)
            if p.returncode:
                rc = p.returncode
                self.exit_code = self.exit_code or (128 - rc if rc < 0 else rc)
        for s in ([] if IS_WIN else self.socks):
            try:
                os.unlink(s)
            except OSError:
                pass
        try:
            if self.rundir:
                os.rmdir(self.rundir)
        except OSError:
            pass

    async def supervise(self):
        """Readiness and liveness of the workers: a worker is up once its /health answers; an up worker that misses
        QE_REPLICA_PROBE_MISSES (3) probes in a row (QE_REPLICA_PROBE_S 5 s apart, 5 s timeout each) is hung beyond
        its own hang monitor (its HTTP loop is stuck): out of the routing, SIGKILL, restarted (review M13)."""
        t0 = time.time()
        for i in range(self.n):
            tcp = self.socks[i].startswith("tcp:")  # [win] localhost TCP
            self.clients[i] = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport() if tcp else httpx.AsyncHTTPTransport(uds=self.socks[i]),
                                                base_url=f"http://127.0.0.1:{self.socks[i][4:]}" if tcp else "http://replica",
                                                timeout=httpx.Timeout(None, connect=30.0),
                                                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64))
        probe_s, max_miss = env_float("QE_REPLICA_PROBE_S", 5.0), env_int("QE_REPLICA_PROBE_MISSES", 3)
        last = [0.0] * self.n

        async def probe(i):
            try:
                r = await self.clients[i].get("/health", timeout=probe_s)
                return r.status_code == 200
            except Exception:
                return False

        while not self.stopping:
            now = time.time()
            for i in range(self.n):
                p = self.procs[i]
                if p is None or p.poll() is not None:
                    continue
                if not self.up[i]:
                    if await probe(i):
                        self.up[i], self.misses[i], self.up_since[i] = True, 0, time.time()
                        print(f"[replica] r{i} ready after {time.time() - t0:.0f} s"
                              + (f" (restart {self.restarts[i]})" if self.restarts[i] else ""), flush=True)
                elif now - last[i] >= probe_s:
                    last[i] = now
                    if await probe(i):
                        self.misses[i] = 0
                    else:
                        self.misses[i] += 1
                        if self.misses[i] >= max_miss:
                            self.kill_hung(i, f"did not answer /health {self.misses[i]} times in a row")
            if not self.ready and all(self.up):
                self.ready = True
                if IS_WIN and self.args.port == 8080:
                    from codex_models import merge_replica_catalogs
                    from codex_profile import install_local_windows_profile
                    try:
                        replies = await asyncio.gather(*(c.get("/v1/codex/models", timeout=10) for c in self.clients))
                        from codex_websocket import websocket_enabled
                        catalog = merge_replica_catalogs([r.raise_for_status().json() for r in replies])
                        catalog["supports_websockets"] = catalog.get("supports_websockets", False) and websocket_enabled()
                        await asyncio.to_thread(install_local_windows_profile, catalog, self.args.host, self.args.port)
                    except (httpx.HTTPError, KeyError, ValueError, TypeError) as ex:
                        print(f"[Codex] Replica catalog refresh failed ({type(ex).__name__})", flush=True)
                print(f"[replica] {self.n} replicas serving (GPUs {', '.join(self.cards)}) after {time.time() - t0:.0f} s; "
                      f"n-gram table {'shared' if self.ngfd is not None else 'per replica'}", flush=True)
            await asyncio.sleep(0.5)

    # ---- routing
    def route(self, chain):
        alive = [r for r in range(self.n) if self.up[r]]
        if not alive:
            return None, "down"
        match, full = cached_match(chain, self.keys, alive)
        best = max(match.values())
        lo = min(self.load[r] for r in alive)
        if full or best >= STICKY_CHARS:
            # Identical short prompts must not round-robin away from a warm worker just
            # because their length is below the heuristic threshold.
            cands = list(full) if full else [r for r in alive if match[r] >= 0.9 * best]
            r = min(cands, key=lambda x: (self.load[x], -match[x], x))
            if not full and self.load[r] - lo >= IMB and best / CHARS_PER_TOK / PREFILL_TPS <= MIGRATE_S:
                r2 = min(alive, key=lambda x: (self.load[x], -match[x], self.newconv[x], x))
                if r2 != r:
                    self.moves += 1
                    return r2, f"move r{r}->r{r2} (in flight {self.load[r]} vs {self.load[r2]}, prefix {best} chars)"
            self.sticky += 1
            return r, f"sticky ({match[r]} chars)"
        r = min(alive, key=lambda x: (self.load[x], self.newconv[x], x))
        self.newconv[r] += 1
        return r, "least loaded"

    def remember(self, chain, r):
        now = time.time()
        for h, _ in chain:
            d = self.keys.get(h)
            if d is None:
                d = self.keys[h] = {}
            else:
                self.keys.move_to_end(h)
            d[r] = now
        while len(self.keys) > KEYS:
            self.keys.popitem(last=False)

    def status(self):
        return {"replicas": self.n, "gpus": self.cards, "up": self.up, "in_flight": self.load, "served": self.served,
                "new_conversations": self.newconv, "sticky": self.sticky, "moves": self.moves, "keys": len(self.keys),
                "restarts": self.restarts}


async def relay_responses(up):
    """Forward complete SSE frames and close published text on a torn worker stream.

    Track only delivered output. Never reconstruct or complete partial calls.
    The worker remains authoritative for successful terminal events.
    """
    seq = -1
    rid = None
    base = None
    frame = []
    messages = {}
    completed = {}

    def encoded(kind, **fields):
        nonlocal seq
        seq += 1
        data = dict(type=kind, sequence_number=seq, **fields)
        return ("event: " + kind + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n").encode()

    try:
        async for line in up.aiter_lines():
            if line:
                frame.append(line)
                continue
            if not frame:
                continue
            data = "\n".join(s[5:].lstrip(" ") for s in frame if s.startswith("data:"))
            terminal = False
            if data:
                event = json.loads(data)
                number = event["sequence_number"]
                kind = event["type"]
                if type(number) is not int or number != seq + 1:
                    raise ValueError("Invalid response event sequence.")
                if kind == "response.created":
                    if rid is not None:
                        raise ValueError("Duplicate response creation.")
                    candidate = event["response"]
                    if not isinstance(candidate.get("id"), str) or not candidate["id"]:
                        raise ValueError("Missing response ID.")
                    rid = candidate["id"]
                    base = dict(candidate)
                elif rid is None:
                    raise ValueError("Response event preceded creation.")
                terminal = kind in ("response.completed", "response.failed", "response.incomplete")
                if terminal and event["response"]["id"] != rid:
                    raise ValueError("Response ID changed.")
                # The worker adapter streams one output_text part per assistant
                # message. Remember its delivered fragments for failure closure.
                i = event.get("output_index")
                if kind == "response.output_item.added":
                    item = event["item"]
                    if type(i) is int and i >= 0 and item.get("type") == "message":
                        messages[i] = {"item": dict(item), "chunks": [], "part": None,
                                       "text_done": False, "part_done": False}
                elif kind == "response.output_item.done":
                    if type(i) is int and i >= 0:
                        completed[i] = event["item"]
                        messages.pop(i, None)
                elif type(i) is int and i in messages:
                    state = messages[i]
                    if (event.get("item_id") == state["item"].get("id")
                            and event.get("content_index") == 0):
                        if kind == "response.content_part.added":
                            part = event["part"]
                            if part.get("type") == "output_text":
                                state["part"] = dict(part)
                        elif kind == "response.output_text.delta" and state["part"] is not None:
                            delta = event["delta"]
                            if not isinstance(delta, str):
                                raise ValueError("Invalid text delta.")
                            state["chunks"].append(delta)
                        elif kind == "response.output_text.done" and state["part"] is not None:
                            state["chunks"] = [event["text"]]
                            state["text_done"] = True
                        elif kind == "response.content_part.done" and state["part"] is not None:
                            state["part"] = dict(event["part"])
                            state["part_done"] = True
                seq = number
            yield ("\n".join(frame) + "\n\n").encode()
            if terminal:
                return
            frame.clear()
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        pass  # The downstream connection is still writable.

    if rid is None:
        rid = "resp_" + uuid.uuid4().hex
        base = {"id": rid, "object": "response", "status": "in_progress", "output": []}
        yield encoded("response.created", response=base)

    # A torn upstream frame is deliberately not forwarded. Close the assistant
    # items the client actually saw, including text emitted before the failure.
    # Unfinished function/custom calls are never turned into item.done events.
    for i, state in sorted(messages.items()):
        item = dict(state["item"], status="incomplete")
        if item.get("phase") == "final_answer":
            item.pop("phase", None)
        part = state["part"]
        if part is not None:
            text = part.get("text", "") if state["part_done"] else "".join(state["chunks"])
            part = dict(part, text=text)
            fields = dict(item_id=item["id"], output_index=i, content_index=0)
            if not state["text_done"]:
                yield encoded("response.output_text.done", **fields, text=text)
            if not state["part_done"]:
                yield encoded("response.content_part.done", **fields, part=part)
            item["content"] = [part]
        yield encoded("response.output_item.done", output_index=i, item=item)
        completed[i] = item

    failure = dict(base, status="failed", output=[completed[i] for i in sorted(completed)],
                   error={"code": "server_error", "message": "The replica generation stream was interrupted."})
    yield encoded("response.failed", response=failure)


def build_router_app(rt: Router):
    import contextlib

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.get_running_loop().create_task(rt.supervise())
        yield
        task.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        if rt.ready and all(rt.up):
            return {"status": "ok", "replicas": sum(rt.up)}
        if rt.ready and any(rt.up):  # (review M15: still serving, but say so)
            return {"status": "degraded", "replicas": sum(rt.up), "of": rt.n, "down": [i for i in range(rt.n) if not rt.up[i]]}
        return JSONResponse({"status": "loading" if not rt.ready else "down"}, status_code=503)

    @app.get("/replicas")
    async def replicas():
        return rt.status()

    async def proxy(req: Request, r, body, path):
        rt.load[r] += 1
        rt.served[r] += 1
        released = False

        def release():
            nonlocal released
            if not released:
                released = True
                rt.load[r] -= 1

        hdr = [(k, v) for k, v in req.headers.items() if k.lower() not in HOP]
        url = path + (("?" + req.url.query) if req.url.query else "")
        send = asyncio.ensure_future(rt.clients[r].send(rt.clients[r].build_request(req.method, url, headers=hdr,
                                                                                     content=body), stream=True))

        async def disconnected():  # (the body is read: the next receive() is the client's disconnect)
            while True:
                m = await req.receive()
                if m.get("type") == "http.disconnect":
                    return

        # review M8: a non-streamed reply sends its headers only at the end; until then the router waits in send(), so
        # the client's disconnect is watched here and closes the upstream request (the worker cancels the slot)
        disc = asyncio.ensure_future(disconnected())
        try:
            await asyncio.wait({send, disc}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not send.done():
                send.cancel()
            disc.cancel()
        if not send.done() or send.cancelled():
            release()
            return Response(status_code=499)
        try:
            up = send.result()
        except Exception as ex:
            release()
            return JSONResponse({"error": {"message": f"replica r{r} unavailable: {ex}", "type": "server_error"}},
                                status_code=502)
        sse = up.headers.get("content-type", "").startswith("text/event-stream")

        codex_stream = sse and path == "/v1/responses"
        async def relay():
            try:
                if codex_stream:
                    async for frame in relay_responses(up):
                        yield frame
                    return
                async for chunk in up.aiter_raw():
                    yield chunk
            except httpx.HTTPError as ex:  # review M15: the worker died mid-reply: an error the client can see
                print(f"[replica] r{r}: reply cut ({ex!r})", flush=True)
                if sse:
                    yield ("data: " + json.dumps({"error": {"message": f"replica r{r} failed mid-reply; retry the request",
                                                            "type": "server_error"}}) + "\n\n").encode()
            finally:
                release()
                await up.aclose()

        rh = {k: v for k, v in up.headers.items() if k.lower() not in HOP and k.lower() not in ("date", "server")}
        if codex_stream:
            rh.pop("content-encoding", None)  # aiter_lines() has already decoded the worker stream
        return StreamingResponse(relay(), status_code=up.status_code, headers=rh, background=BackgroundTask(release))

    async def routed(req: Request, path, parsed=None):
        body = await req.body()
        if not rt.ready:
            return JSONResponse({"error": {"message": "loading", "type": "server_error"}}, status_code=503)
        try:  # (review L16: a body of hundreds of KB is parsed off the event loop, so the streams keep flowing)
            def chain_for_body():
                return prefix_chain(parsed if parsed is not None else json.loads(body))
            chain = chain_for_body() if len(body) < (256 << 10) else await asyncio.to_thread(chain_for_body)
        except Exception:
            chain = []  # (the replica answers the bad request)
        r, why = rt.route(chain)
        if r is None:
            return JSONResponse({"error": {"message": "no replica is serving", "type": "server_error"}}, status_code=503)
        if LOG_ROUTES or why.startswith("move"):
            print(f"[replica] {path} -> r{r}: {why}; in flight {rt.load}", flush=True)
        rt.remember(chain, r)
        return await proxy(req, r, body, path)

    async def response_owner(response_id, req, metadata=None):
        headers = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        probe = {"metadata": {"session_id": metadata["session_id"]}} if isinstance(metadata, dict) and (
            isinstance(metadata.get("session_id"), str)) else {}
        for i in range(rt.n):
            if not rt.up[i]:
                continue
            try:
                check = await rt.clients[i].request("HEAD", "/v1/responses/" + response_id,
                                                    headers=headers, json=probe, timeout=5.0)
                if check.status_code == 200:
                    return i
            except httpx.HTTPError:
                continue
        return None

    from codex_websocket import websocket_enabled
    if websocket_enabled():
        from codex_replica_websocket import relay_socket

        async def choose_ws(body, ws):
            from codex_history import compaction_owner
            if not rt.ready:
                return None, ("Loading", "server_error", 503)
            owners = set()
            items = body.get("input")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("type") in ("compaction", "compaction_summary", "context_compaction"):
                        owner, _ = compaction_owner(item.get("encrypted_content"))
                        if owner is not None:
                            owners.add(owner)
            previous = body.get("previous_response_id")
            if previous is not None:
                if not isinstance(previous, str) or not previous.startswith("resp_") or not previous[5:].isalnum():
                    return None, ("Invalid previous_response_id", "invalid_request_error", 400)
                owner = await response_owner(previous, ws, body.get("metadata"))
                if owner is None:
                    return None, ("Previous response unavailable; replay input", "previous_response_not_found", 400)
                owners.add(owner)
            if len(owners) > 1:
                return None, ("References belong to different replicas; replay input", "previous_response_not_found", 400)
            if owners:
                worker = owners.pop()
                if worker >= rt.n or not rt.up[worker]:
                    return None, ("Owning replica unavailable", "server_error", 503)
                return worker, None
            chain = await asyncio.to_thread(prefix_chain, body)
            worker, _ = rt.route(chain)
            if worker is not None:
                rt.remember(chain, worker)
            return worker, None

        @app.websocket("/v1/responses")
        async def responses_ws(ws: WebSocket):
            await relay_socket(ws, rt, choose_ws)

    @app.post("/v1/responses")
    @app.post("/v1/responses/compact")
    async def responses(req: Request):
        from codex_history import compaction_owner
        path = req.url.path
        body = await req.body()
        try:
            parsed = await asyncio.to_thread(json.loads, body) if len(body) >= (256 << 10) else json.loads(body)
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        owners = set()
        items = parsed.get("input")
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("type") in ("compaction", "compaction_summary", "context_compaction"):
                    worker, _ = compaction_owner(item.get("encrypted_content"))
                    if worker is not None:
                        owners.add(worker)
        previous = parsed.get("previous_response_id")
        if previous is not None:
            if not isinstance(previous, str) or not previous.startswith("resp_") or not previous[5:].isalnum():
                return JSONResponse({"error": {"message": "invalid previous_response_id", "type": "invalid_request_error"}}, status_code=400)
            owner = await response_owner(previous, req, parsed.get("metadata"))
            if owner is None:
                return JSONResponse({"error": {"message": "previous response unavailable; replay input",
                                               "type": "invalid_request_error", "param": "previous_response_id",
                                               "code": "previous_response_not_found"}}, status_code=404)
            owners.add(owner)
        if len(owners) > 1:
            return JSONResponse({"error": {"message": "memory-only references belong to different replicas; replay input",
                                           "type": "invalid_request_error",
                                           "code": "previous_response_not_found"}}, status_code=400)
        if owners:
            owner = owners.pop()
            if owner >= rt.n or not rt.up[owner]:
                return JSONResponse({"error": {"message": "owning replica unavailable", "type": "server_error"}}, status_code=503)
            return await proxy(req, owner, body, path)
        return await routed(req, path, parsed)

    @app.get("/v1/responses/{response_id}")
    async def retrieve_response(req: Request, response_id: str):
        if not response_id.startswith("resp_") or not response_id[5:].isalnum():
            return JSONResponse({"error": {"message": "invalid response ID", "type": "invalid_request_error"}}, status_code=400)
        owner = await response_owner(response_id, req)
        if owner is None:
            return JSONResponse({"error": {"message": "response not found", "type": "invalid_request_error",
                                           "code": "response_not_found"}}, status_code=404)
        return await proxy(req, owner, await req.body(), "/v1/responses/" + response_id)

    @app.get("/v1/codex/summaries/{response_id}")
    async def retrieve_summary(req: Request, response_id: str):
        if not response_id.startswith("resp_") or not response_id[5:].isalnum():
            return JSONResponse({"error": {"message": "invalid response ID", "type": "invalid_request_error"}}, status_code=400)
        owner = await response_owner(response_id, req)
        if owner is None:
            return JSONResponse({"error": {"message": "summary unavailable", "type": "invalid_request_error",
                                           "code": "summary_not_found"}}, status_code=404)
        return await proxy(req, owner, await req.body(), "/v1/codex/summaries/" + response_id)

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        return await routed(req, "/v1/chat/completions")

    @app.post("/v1/messages")
    async def messages(req: Request):
        return await routed(req, "/v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(req: Request):
        body = await req.body()
        alive = [x for x in range(rt.n) if rt.up[x]] or [0]
        return await proxy(req, min(alive, key=lambda x: rt.load[x]), body, "/v1/messages/count_tokens")

    async def read_replicas(path):
        alive = [x for x in range(rt.n) if rt.up[x]]
        if not alive or not rt.ready:
            return []
        async def fetch(i):
            try:
                r = await rt.clients[i].get(path, timeout=10.0)
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, ValueError):
                return None
        return [d for d in await asyncio.gather(*(fetch(i) for i in alive)) if isinstance(d, dict)]

    async def summed(req: Request, path):
        outs = await read_replicas(path)
        if not outs:
            return JSONResponse({"status": "loading"}, status_code=503)
        counters = ("max_num_seqs", "kv_pool_tokens", "kv_pool_max_tokens", "kv_vram_tokens", "kv_ram_tokens", "total_slots")
        def combine(rows):
            tgt = dict(rows[0])
            for key in counters:
                if key in tgt:
                    tgt[key] = sum((o.get(key) or 0) for o in rows)
            for key in ("max_model_len", "max_prompt_tokens"):
                if key in tgt:
                    tgt[key] = min(o[key] for o in rows if key in o)
            tgt["replicas"] = len(rows)
            return tgt
        if path == "/v1/models":
            lookup = [{m["id"]: m for m in o.get("data", [])} for o in outs]
            rows = [combine([m[item["id"]] for m in lookup]) for item in outs[0].get("data", [])
                    if all(item["id"] in m for m in lookup)]
            return {"object": "list", "data": rows}
        result = combine(outs)
        if isinstance(result.get("default_generation_settings"), dict):
            result["default_generation_settings"] = dict(result["default_generation_settings"], n_ctx=result["max_model_len"])
        return result

    @app.get("/v1/codex/diagnostics")
    async def codex_diagnostics():
        from codex_diagnostics import merge_snapshots
        rows = await read_replicas("/v1/codex/diagnostics")
        if not rows:
            return JSONResponse({"status": "loading"}, status_code=503)
        return merge_snapshots(rows, rt.n)

    @app.get("/v1/codex/performance")
    async def codex_performance():
        outs = await read_replicas("/v1/codex/performance")
        workers = [worker for out in outs for worker in out.get("workers", [])]
        if not workers:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"replicas_expected": rt.n, "replicas_reporting": len(workers), "workers": workers}

    @app.get("/v1/codex/models")
    async def codex_models():
        from codex_models import merge_replica_catalogs
        outs = await read_replicas("/v1/codex/models")
        try:
            catalog = merge_replica_catalogs(outs)
            catalog["supports_websockets"] = catalog.get("supports_websockets", False) and websocket_enabled()
            return catalog
        except (ValueError, KeyError, TypeError):
            return JSONResponse({"error": {"message": "No common ready replica model catalog", "type": "server_error"}}, status_code=503)

    @app.get("/v1/models")
    async def models(req: Request):
        if "client_version" in req.query_params:
            return await codex_models()
        return await summed(req, "/v1/models")

    @app.get("/props")
    async def props(req: Request):
        return await summed(req, "/props")

    @app.api_route("/{path:path}", methods=["GET", "POST", "HEAD", "OPTIONS"])
    async def other(req: Request, path: str):  # /v1/models, /props, /v1/steering, ...: the first serving replica
        body = await req.body()
        alive = [x for x in range(rt.n) if rt.up[x]]
        if not alive:
            return JSONResponse({"status": "loading"}, status_code=503)
        return await proxy(req, alive[0], body, "/" + path)

    return app


def _pdeathsig():
    """In a worker: end with SIGTERM when the router dies (no orphaned engine holding a card)."""
    if IS_WIN:  # [win] a thread waits on the router's process handle and ends this worker with it
        par = env_str("QE_REPLICA_PARENT")
        if not par:
            return
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, int(par))  # SYNCHRONIZE
        if not h:
            os._exit(1)
        def wait():
            k32.WaitForSingleObject(ctypes.c_void_p(h), 0xFFFFFFFF)
            os._exit(1)
        threading.Thread(target=wait, daemon=True).start()
        return
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except Exception:
        return
    par = env_str("QE_REPLICA_PARENT")
    if par and os.getppid() != int(par):
        os.kill(os.getpid(), signal.SIGTERM)


def main(args, n):
    rt = Router(args, n)
    print(f"[replica] replica mode: {n} one-card engines on GPUs {', '.join(rt.cards)} behind port {args.port} "
          f"(--replicas 0: tensor parallel over the cards)", flush=True)
    rt.spawn()

    class Server(uvicorn.Server):
        def handle_exit(self, sig, frame):
            # review M9: the workers hear it at once (their stop_requests ends the open replies, then they save and
            # exit); before, uvicorn drained every in-flight generation first and a supervisor's kill could come first
            if not rt.stopping:
                rt.stopping = True
                rt.signal_workers()
            super().handle_exit(sig, frame)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: None)
    try:
        rt.server = Server(uvicorn.Config(build_router_app(rt), host=args.host, port=args.port, log_level="warning"))
        rt.server.run()
    finally:
        rt.stop_workers()
    print(f"[replica] stopped: {json.dumps(rt.status())}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rt.exit_code)
