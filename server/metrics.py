"""Live monitoring of the QEngine server: throughput, prefill, agents and queue, KV pool, GPUs.

Counters are kept since the server start ("session") and across restarts ("global", saved to a
JSON file every 30 s and at shutdown). Everything is served on a separate fixed port (default
127.0.0.1:9393), independent of the API port, so watching never touches the model server:
  /               live dashboard (server/dashboard.html)
  /api/stats      JSON snapshot            /api/stream   the same as server-sent events (2 Hz)
  /metrics        Prometheus text format
The scheduler thread reports events (cheap host-side bookkeeping); a 1 Hz thread polls NVML."""
import collections
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:  # package imports in tests; direct imports in server entrypoints
    from .gpu_telemetry import gpu_details
except ImportError:
    from gpu_telemetry import gpu_details

COUNTERS = ("requests", "errors", "prompt_tokens", "cached_tokens", "prefill_tokens", "prefill_s",
            "gen_tokens", "decode_s", "steps", "seq_steps", "images", "image_tokens", "energy_j",
            "uptime_s")


class Metrics:
    def __init__(self, path, served_name=""):
        self.lock = threading.Lock()
        self.path = path
        self.name = served_name
        self.t0 = time.time()
        self.session = dict.fromkeys(COUNTERS, 0)
        self.session["cache_src"] = {}
        self.base = {k: 0 for k in COUNTERS}  # global totals before this run
        self.base["cache_src"] = {}
        self.base_records = {"peak_tok_s": 0.0, "max_agents": 0, "longest_context": 0}
        self.records = dict(self.base_records)  # all time
        self.srec = dict.fromkeys(self.base_records, 0)  # this session (dashboard reset clears it)
        self.runs = 1
        try:
            g = json.load(open(path))
            for k in COUNTERS:
                self.base[k] = g.get(k, 0)
            self.base["cache_src"] = g.get("cache_src", {})
            self.base_records.update(g.get("records", {}))
            self.records = dict(self.base_records)
            self.runs = g.get("runs", 0) + 1
            self.first_start = g.get("first_start", self.t0)
        except Exception:
            self.first_start = self.t0
        self.decode_ev = collections.deque()  # (t, tokens) of decode steps, last 60 s
        self.hist = collections.deque(maxlen=600)  # 1 s buckets, last 10 min
        self.cur = self._bucket(int(self.t0))
        self.jobs = {}  # id -> live info (queued / prefill / decode)
        self.last_done = collections.deque(maxlen=12)
        self.ended = collections.deque()  # (t, frozen job view) of requests finished in the last 10 s
        self.engine = {}
        self.gpus = []
        self.step_ms = collections.deque(maxlen=200)
        self._energy = {}
        self._busy_since = None
        threading.Thread(target=self._loop, daemon=True).start()

    # ------------------------------------------------------------ events (scheduler thread)
    @staticmethod
    def _bucket(sec):
        return {"t": sec, "dec": 0, "pre": 0, "active": 0, "queued": 0, "power": 0.0}

    def queued(self, job, label, images=0, image_tokens=0):
        with self.lock:
            self.jobs[id(job)] = {"label": label, "state": "queued", "prompt": len(job.ids),
                                  "t_q": time.time(), "gen": 0, "cached": 0, "slot": -1,
                                  "reasoning_effort": getattr(job, "p", {}).get("reasoning_effort"),
                                  "ev": collections.deque()}  # (t, tokens) of its steps, last 10 s
            if getattr(self, "scheduler_telemetry", True):
                self.jobs[id(job)]["_q_mono"] = getattr(job, "t_enq_mono", time.monotonic())
            self.session["requests"] += 1
            self.session["images"] += images
            self.session["image_tokens"] += image_tokens

    def prefill_start(self, job):
        with self.lock:
            j = self.jobs.get(id(job))
            if j:
                j["state"], j["t_p"] = "prefill", time.time()
                if "_q_mono" in j:
                    j["queue_wait_ms"] = max(0.0, (time.monotonic() - j["_q_mono"]) * 1000)

    def requeued(self, job):
        # Native retry is not another logical request. Preserve original age.
        with self.lock:
            j = self.jobs.get(id(job))
            if j is not None:
                j.update(state="queued", slot=-1)
                j.pop("queue_wait_ms", None)

    def prefill_done(self, job):
        now = time.time()
        with self.lock:
            j = self.jobs.get(id(job))
            if not j:
                return
            dt = max(now - j["t_p"], 1e-6)
            rows = getattr(job, "prefill_rows", len(job.ids))
            comp = max(rows - job.reused, 0)
            j.update(state="decode", t_d=now, cached=job.reused, slot=job.slot, src=job.src or
                     ("live" if job.reused else ""), prefill_tok=comp, prefill_tps=comp / dt, prefill_s=dt)
            if "_q_mono" in j and not getattr(job, "p", {}).get("prefill_only"):
                ready = time.monotonic()
                j["engine_first_ready_ms"] = max(0.0, (ready - j["_q_mono"]) * 1000)
                j["_last_yield_mono"] = ready
            s = self.session
            s["prompt_tokens"] += rows
            s["cached_tokens"] += job.reused
            s["prefill_tokens"] += comp
            s["prefill_s"] += dt
            src = j["src"] or "none"
            s["cache_src"][src] = s["cache_src"].get(src, 0) + 1
            self.records["longest_context"] = max(self.records["longest_context"], len(job.ids))
            self.srec["longest_context"] = max(self.srec["longest_context"], len(job.ids))
            # spread the prefilled tokens over the seconds it took (history chart)
            t0, t1 = int(j["t_p"]), int(now)
            n = t1 - t0 + 1
            for b in list(self.hist) + [self.cur]:
                if t0 <= b["t"] <= t1:
                    b["pre"] += comp / n

    def step(self, jobs, counts, dt):
        """One decode step of the given jobs (counts: tokens each got)."""
        now = time.time()
        tot = sum(counts)
        mono = time.monotonic()
        with self.lock:
            self.decode_ev.append((now, tot))
            self.cur["dec"] += tot
            self.step_ms.append(dt * 1000)
            s = self.session
            s["gen_tokens"] += tot
            s["steps"] += 1
            s["seq_steps"] += len(jobs)
            for job, c in zip(jobs, counts):
                j = self.jobs.get(id(job))
                if j:
                    j["gen"] += c
                    if c > 0 and "_last_yield_mono" in j:
                        gap = max(0.0, (mono - j["_last_yield_mono"]) * 1000)
                        j["max_yield_gap_ms"] = max(j.get("max_yield_gap_ms", 0.0), gap)
                        j["_last_yield_mono"] = mono
                    ev = j["ev"]
                    ev.append((now, c))
                    while ev[0][0] < now - 10:
                        ev.popleft()
            self.records["max_agents"] = max(self.records["max_agents"], len(jobs))
            self.srec["max_agents"] = max(self.srec["max_agents"], len(jobs))

    def finished(self, job, error=None):
        with self.lock:
            j = self.jobs.pop(id(job), None)
            placement = dict(j.get("_last_kv_placement", {})) if j else {}
            if j:  # dashboards keep showing it (greyed, stats frozen) for 10 s
                ended = self._job_view(j, time.time())
                ended.update(placement)
                self.ended.append((time.time(), ended))
            if error is not None:
                self.session["errors"] += 1
            if j and j["state"] == "decode":
                timings = {k: j[k] for k in ("queue_wait_ms", "engine_first_ready_ms", "max_yield_gap_ms") if k in j}
                d = time.time() - j["t_d"]
                self.last_done.append({"label": j["label"], "prompt": j["prompt"], "cached": j["cached"],
                                       "gen": j["gen"], "tps": j["gen"] / max(d, 1e-6),
                                       "prefill_tps": j.get("prefill_tps", 0), "t": time.time(),
                                       "error": str(error) if error else "",
                                        "reasoning_effort": j.get("reasoning_effort"), **placement, **timings})

    def reset_session(self):
        """Dashboard "reset": the session's counters move into the global totals (nothing is lost
        there), then the session, its charts and recent requests start over. Records stay."""
        now = time.time()
        with self.lock:
            for k in COUNTERS:
                self.base[k] += (now - self.t0) if k == "uptime_s" else self.session[k]
            for k, v in self.session["cache_src"].items():
                self.base["cache_src"][k] = self.base["cache_src"].get(k, 0) + v
            self.session = dict.fromkeys(COUNTERS, 0)
            self.session["cache_src"] = {}
            self.t0 = now
            self.decode_ev.clear()
            self.hist.clear()
            self.cur = self._bucket(int(now))
            self.last_done.clear()
            self.step_ms.clear()
            self.srec = dict.fromkeys(self.srec, 0)
            for j in self.jobs.values():  # running requests count from now on
                j["gen"] = 0
                j["ev"].clear()
                j["t_d"] = now if j["state"] == "decode" else j.get("t_d")
        self.save()

    @staticmethod
    def _kv_placement(info, index):
        """Occupied live KV rows of an owned slot, not its reservation or archive."""
        slots = info.get("slots") or []
        boundary = (info.get("kv_tiers") or {}).get("vram_tokens")
        if not (isinstance(boundary, int) and boundary >= 0 and 0 <= index < len(slots)):
            return {}
        slot = slots[index]
        off, pos, cap = (slot.get(k) for k in ("off", "pos", "cap"))
        if (not slot.get("active") or slot.get("paused") or
                not all(isinstance(v, int) for v in (off, pos, cap)) or
                off < 0 or not 0 < pos <= cap):
            return {}
        vram = max(0, min(pos, boundary - off))
        return {"kv_vram_tokens": vram, "kv_ram_tokens": pos - vram}

    def capture_kv_placement(self, job, engine):
        """Scheduler only: sample the owned slot before release/park, even for sub-second jobs."""
        try:
            placement = self._kv_placement(engine.pool_info(convs=False), job.slot)
        except Exception:
            return  # monitoring must not interfere with inference or release
        if placement:
            with self.lock:
                j = self.jobs.get(id(job))
                if j is not None and j["state"] in ("prefill", "decode"):
                    j["_last_kv_placement"] = placement

    def engine_snapshot(self, info, live_slots=None):
        """Publish slot ownership and occupied KV tiers together, never infer from prompt size."""
        with self.lock:
            self.engine = info
            if live_slots is None:
                return
            for key, job in self.jobs.items():
                job.pop("kv_vram_tokens", None)
                job.pop("kv_ram_tokens", None)
                index = live_slots.get(key, -1) if job["state"] in ("prefill", "decode") else -1
                job["slot"] = index
                placement = self._kv_placement(info, index)
                if placement:
                    job.update(placement)
                    job["_last_kv_placement"] = placement

    # ------------------------------------------------------------ background: NVML + buckets
    def _loop(self):
        nv = None
        try:
            import warnings
            with warnings.catch_warnings():  # "pynvml is deprecated" (it still works)
                warnings.simplefilter("ignore")
                import pynvml
            pynvml.nvmlInit()
            nv = pynvml
        except Exception:
            pass
        last_save = time.time()
        while True:
            time.sleep(1.0 - (time.time() % 1.0))
            now = time.time()
            gpus, power = [], 0.0
            if nv:
                try:
                    for i in range(nv.nvmlDeviceGetCount()):
                        h = nv.nvmlDeviceGetHandleByIndex(i)
                        m = nv.nvmlDeviceGetMemoryInfo(h)
                        u = nv.nvmlDeviceGetUtilizationRates(h)
                        p = nv.nvmlDeviceGetPowerUsage(h) / 1000
                        e = nv.nvmlDeviceGetTotalEnergyConsumption(h) / 1000  # J since driver load
                        with self.lock:
                            if i in self._energy:
                                self.session["energy_j"] += max(e - self._energy[i], 0)
                            self._energy[i] = e
                        gpus.append({"i": i, "mem": m.used, "mem_total": m.total, "util": u.gpu,
                                     "power": p, "limit": nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
                                     "temp": nv.nvmlDeviceGetTemperature(h, 0),
                                     "clock": nv.nvmlDeviceGetClockInfo(h, 1), **gpu_details(nv, h)})
                        power += p
                except Exception:
                    pass
            with self.lock:
                self.gpus = gpus
                c = self.cur
                c["power"] = power
                c["active"] = sum(1 for j in self.jobs.values() if j["state"] != "queued")
                c["queued"] = sum(1 for j in self.jobs.values() if j["state"] == "queued")
                if c["active"]:
                    self.session["decode_s"] += 1
                self.hist.append(c)
                self.cur = self._bucket(int(now))
                while self.decode_ev and self.decode_ev[0][0] < now - 60:
                    self.decode_ev.popleft()
                tps10 = sum(n for t, n in self.decode_ev if t >= now - 10) / 10
                self.records["peak_tok_s"] = max(self.records["peak_tok_s"], tps10)
                self.srec["peak_tok_s"] = max(self.srec["peak_tok_s"], tps10)
            if now - last_save > 30:
                self.save()
                last_save = now

    # ------------------------------------------------------------ views
    def _rate(self, sec, now):
        return sum(n for t, n in self.decode_ev if t >= now - sec) / sec

    @staticmethod
    def _job_view(j, now):
        x = dict(j)
        x.pop("_last_kv_placement", None)  # history is published only on completion
        x.pop("_q_mono", None)
        x.pop("_last_yield_mono", None)
        ev = x.pop("ev", ())
        x["age_s"] = now - x["t_q"]  # since the request arrived
        if x["state"] == "queued":
            x["wait_s"] = now - x["t_q"]
        elif x["state"] == "prefill":
            x["elapsed_s"] = now - x["t_p"]
        else:
            x["tps"] = x["gen"] / max(now - x["t_d"], 1e-6)  # average since decode start
            win = min(10, max(now - x["t_d"], 1e-6))
            x["tps_now"] = sum(c for t, c in ev if t >= now - win) / win  # last 10 s
        for k in ("t_q", "t_p", "t_d"):
            x.pop(k, None)
        return x

    def performance_snapshot(self):
        """Cheap numeric-only sampling; no prompt content, conversation IDs or history."""
        now = time.time()
        with self.lock:
            engine = self.engine or {}
            slots = engine.get("slots") or []
            pool = engine.get("kv_tiers") or {}
            return {
                "session_started": self.t0,
                "session": {k: self.session[k] for k in COUNTERS if k != "uptime_s"},
                "queued": sum(j["state"] == "queued" for j in self.jobs.values()),
                "prefilling": sum(j["state"] == "prefill" for j in self.jobs.values()),
                "decoding": sum(j["state"] == "decode" for j in self.jobs.values()),
                "decode_tok_s_1": self._rate(1, now),
                "decode_tok_s_10": self._rate(10, now),
                "kv_pool_tokens": engine.get("pool_tokens", 0),
                "kv_used_tokens": sum(max(0, s.get("pos", 0)) for s in slots if not s.get("paused")),
                "kv_vram_used_tokens": pool.get("vram_used_tokens", 0),
                "kv_ram_used_tokens": pool.get("ram_used_tokens", 0),
                "retained_slots": engine.get("retained_slots", 0),
                "active_slots": sum(bool(s.get("active")) for s in slots),
                "paused_slots": sum(bool(s.get("paused")) for s in slots),
                "total_slots": len(slots),
                "engine_events": dict(engine.get("events") or {}),
                "archives": dict(engine.get("archives") or {}),
                "gpus": [dict(g) for g in self.gpus],
            }

    def snapshot(self):
        now = time.time()
        with self.lock:
            s = dict(self.session)
            s["uptime_s"] = now - self.t0
            s["cache_src"] = dict(self.session["cache_src"])
            g = {k: self.base[k] + s[k] for k in COUNTERS}
            g["cache_src"] = {k: self.base["cache_src"].get(k, 0) + s["cache_src"].get(k, 0)
                              for k in set(self.base["cache_src"]) | set(s["cache_src"])}
            jobs = []
            for j in self.jobs.values():
                jobs.append(self._job_view(j, now))
            while self.ended and self.ended[0][0] < now - 10:
                self.ended.popleft()
            sm = sorted(self.step_ms)
            return {
                "name": self.name, "time": now, "runs": self.runs, "first_start": self.first_start,
                "rate": {"tok_s_1": self._rate(1, now), "tok_s_10": self._rate(10, now),
                         "tok_s_60": self._rate(60, now),
                         "step_ms": sm[len(sm) // 2] if sm else 0,
                         "tokens_per_step": s["gen_tokens"] / s["seq_steps"] if s["seq_steps"] else 0},
                "jobs": jobs, "ended": [x for _, x in self.ended], "recent": list(self.last_done)[::-1],
                "session": s, "global": g, "records": dict(self.records), "session_records": dict(self.srec),
                "engine": self.engine, "gpus": self.gpus, "history": list(self.hist)[-300:],
            }

    def save(self):
        try:
            snap = self.snapshot()
            g = snap["global"]
            g["records"] = snap["records"]
            g["runs"] = self.runs
            g["first_start"] = self.first_start
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(g, open(tmp, "w"), indent=1)
            os.replace(tmp, self.path)
        except Exception as ex:
            print(f"metrics: cannot save {self.path}: {ex}", flush=True)

    def prometheus(self):
        s = self.snapshot()
        se, en = s["session"], s["engine"] or {}
        out = []

        def m(name, val, help_, typ="gauge", labels=""):
            out.append(f"# HELP qengine_{name} {help_}\n# TYPE qengine_{name} {typ}\n"
                       f"qengine_{name}{labels} {val}")
        m("generated_tokens_total", se["gen_tokens"], "tokens generated since start", "counter")
        m("prompt_tokens_total", se["prompt_tokens"], "prompt tokens since start", "counter")
        m("cached_tokens_total", se["cached_tokens"], "prompt tokens served from the cache", "counter")
        m("prefill_tokens_total", se["prefill_tokens"], "prompt tokens computed", "counter")
        m("requests_total", se["requests"], "requests since start", "counter")
        m("energy_joules_total", round(se["energy_j"], 1), "GPU energy since start", "counter")
        m("decode_tokens_per_second", round(s["rate"]["tok_s_10"], 2), "decode rate (10 s)")
        m("active_sequences", sum(1 for j in s["jobs"] if j["state"] != "queued"), "sequences running")
        m("queued_requests", sum(1 for j in s["jobs"] if j["state"] == "queued"), "requests waiting")
        if en:
            m("kv_pool_tokens", en["pool_tokens"], "KV pool capacity (tokens)")
            m("kv_used_tokens", sum(x["pos"] for x in en["slots"]), "tokens held in the KV pool")
        for gpu in s["gpus"]:
            lb = f'{{gpu="{gpu["i"]}"}}'
            out.append(f'qengine_gpu_memory_used_bytes{lb} {gpu["mem"]}\nqengine_gpu_power_watts{lb} {gpu["power"]}\n'
                       f'qengine_gpu_temperature_celsius{lb} {gpu["temp"]}\nqengine_gpu_utilization_percent{lb} {gpu["util"]}')
        return "\n".join(out) + "\n"

    # ------------------------------------------------------------ HTTP (separate port)
    def serve(self, host, port):
        me = self
        page = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                b = body.encode() if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                if self.path.split("?")[0] == "/api/reset":
                    me.reset_session()
                    self._send(200, json.dumps({"ok": True}), "application/json")
                else:
                    self._send(404, "not found", "text/plain")

            def do_GET(self):
                p = self.path.split("?")[0]
                if p in ("/", "/dashboard"):
                    self._send(200, open(page, "rb").read(), "text/html; charset=utf-8")
                elif p == "/api/stats":
                    self._send(200, json.dumps(me.snapshot()), "application/json")
                elif p == "/metrics":
                    self._send(200, me.prometheus(), "text/plain; version=0.0.4")
                elif p == "/api/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            self.wfile.write(f"data: {json.dumps(me.snapshot())}\n\n".encode())
                            self.wfile.flush()
                            time.sleep(0.5)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self._send(404, "not found", "text/plain")

        try:
            srv = ThreadingHTTPServer((host, port), H)
        except OSError as ex:
            print(f"metrics: port {port} unavailable ({ex}); monitoring off", flush=True)
            return
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"monitoring: http://{host}:{port}/  (qetop, /api/stats, /metrics)", flush=True)
