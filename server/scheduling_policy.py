"""Bounded, engine-thread-owned scheduling policy; no native state mutation.

The engine remains the authority on fit, ownership, cache identity and resumption.
Timing samples are host-visible call durations, not GPU kernel or PCIe timings.
"""
from collections import OrderedDict, deque
import math
import os
import threading


def _positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _ewma(old, sample):
    return sample if old is None else old * 0.8 + sample * 0.2


def _p95(values):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(0.95 * len(ordered)) - 1] * 1000, 2)


class SchedulingPolicy:
    """Opt-in adaptive decisions; legacy still collects bounded telemetry.

    All updates are made by the scheduler thread. Readers get a published copy
    rather than inspecting mutable samples. No timer/thread or cache probe here.
    """

    def __init__(self, mode="legacy", telemetry=True, seats=0):
        if mode not in ("legacy", "adaptive"):
            raise ValueError("QE_SCHED_POLICY must be legacy or adaptive")
        self.mode = mode
        self.telemetry = telemetry
        self.enabled = mode == "adaptive"
        self.observe = telemetry or self.enabled
        self.seats = max(0, int(seats))
        self.limit = self.seats
        self.rate = None
        self.start_cost = {}
        self.prefill = deque(maxlen=256)
        self.decode = deque(maxlen=256)
        self.start = deque(maxlen=256)
        self.gaps = deque(maxlen=256)
        self.disk_wait = deque(maxlen=256)
        self.service = OrderedDict()
        self.last_yield = None
        self.last_adjust = None
        self.last_pause = None
        self.last_publish = None
        self.last_batch = None
        self.last_budget = None
        self.last_share = None
        self.chunk_reduced = False
        self.chunk_changed = None
        self.blocked = None
        self.total = dict(prefill_calls=0, prefill_rows=0, prefill_s=0.0,
                          decode_calls=0, decode_slots=0, decode_tokens=0, decode_s=0.0,
                          start_calls=0, start_s=0.0, zero_yield_calls=0,
                          cap_reductions=0, cap_increases=0, aged_bypasses=0,
                          native_refusals=0, disk_refusals=0, disk_retry_wait_s=0.0)
        self._lock = threading.Lock()
        self._published = {"policy": mode, "telemetry": telemetry}

    @classmethod
    def from_env(cls, seats):
        return cls(os.environ.get("QE_SCHED_POLICY", "legacy").strip().lower(),
                   os.environ.get("QE_SCHED_TELEMETRY", "1") != "0", seats)

    @staticmethod
    def bucket(cached):
        # Compare like-sized starts. A bucket is NOT a cache source/tier.
        return max(0, int(cached)).bit_length()

    def record_start(self, cached, seconds):
        if not self.observe or not _positive(seconds):
            return
        self.start.append(seconds)
        self.total["start_calls"] += 1
        self.total["start_s"] += seconds
        if cached is not None:
            key = self.bucket(cached)
            self.start_cost[key] = _ewma(self.start_cost.get(key), min(seconds, 60.0))

    def record_prefill(self, rows, seconds):
        if not self.observe or not _positive(seconds):
            return
        self.prefill.append(seconds)
        self.total["prefill_calls"] += 1
        self.total["prefill_s"] += seconds
        if rows is not None and rows > 0:
            self.total["prefill_rows"] += rows
            self.rate = _ewma(self.rate, min(1e7, rows / seconds))

    def record_decode(self, slots, tokens, seconds, now):
        if not self.observe or not _positive(seconds):
            return
        self.decode.append(seconds)
        self.last_batch = slots
        self.total["decode_calls"] += 1
        self.total["decode_slots"] += slots
        self.total["decode_tokens"] += tokens
        self.total["decode_s"] += seconds
        if tokens > 0:
            if self.last_yield is not None and now >= self.last_yield:
                self.gaps.append(now - self.last_yield)
            self.last_yield = now
        else:
            self.total["zero_yield_calls"] += 1

    def debt(self, owner, now):
        if owner is None or now is None or owner not in self.service:
            return 0.0
        seconds, previous = self.service[owner]
        return seconds * math.exp(-max(0.0, now - previous) / 10.0)

    def charge(self, owner, seconds, now):
        if not self.enabled or owner is None or not _positive(seconds):
            return
        self.service[owner] = (min(2.0, self.debt(owner, now) + seconds), now)
        self.service.move_to_end(owner)
        while len(self.service) > 1024:
            self.service.popitem(last=False)

    def charge_batch(self, owners, seconds, now):
        # Each participating request receives an equal share of host call time.
        # Unknown owners still consume a share, but cannot accumulate debt.
        if self.enabled and owners and _positive(seconds):
            share = seconds / len(owners)
            for owner in owners:
                self.charge(owner, share, now)

    def record_refusal(self, disk=False):
        if self.observe:
            self.total["native_refusals"] += 1
            self.total["disk_refusals"] += int(disk)

    def record_disk_wait(self, seconds):
        # Time from first native DISK refusal until admission, including queue
        # delay/backoff. This is not a measured disk transfer duration.
        if self.observe and _positive(seconds):
            self.disk_wait.append(seconds)
            self.total["disk_retry_wait_s"] += seconds

    def cost(self, remaining, cached, age, aging, owner=None, now=None):
        """Estimated work in row-equivalents, compatible with legacy ageing.

        Start time includes setup/possible restore; tier is unknown before native
        admission. Do not treat a cache hit as free, or probe a different prefix.
        If no comparable observation exists, preserve legacy ranking.
        """
        extra = self.start_cost.get(self.bucket(cached)) if cached is not None else None
        if self.enabled and _positive(self.rate):
            if extra is not None:
                remaining += extra * self.rate
            remaining += self.debt(owner, now) * self.rate
        return remaining - max(0.0, age) * aging

    def update_capacity(self, now, active, queued, pause_count=None, paused=None):
        """Conservative admission cap on observed native pauses, not idle evictions.

        Increase at most one seat per second when there is demand and no paused
        sequence. A decrease never interrupts a currently running request.
        """
        if not self.enabled or not self.seats or pause_count is None or paused is None:
            return
        if self.last_pause is None:
            self.last_pause = pause_count
            self.last_adjust = now
            return
        if pause_count > self.last_pause:
            reduced = max(1, min(self.limit, max(1, active - 1)))
            self.total["cap_reductions"] += int(reduced < self.limit)
            self.limit = reduced
            self.last_adjust = now
        elif not paused and queued and active >= self.limit and self.limit < self.seats and now - self.last_adjust >= 1.0:
            self.limit += 1
            self.total["cap_increases"] += 1
            self.last_adjust = now
        self.last_pause = pause_count

    def allows(self, active, oldest_age, starvation_wait):
        if not self.enabled or not self.limit or active is None or active < self.limit:
            return True
        if oldest_age >= max(0.0, starvation_wait):
            self.total["aged_bypasses"] += 1
            return True  # native backfill/preemption rules remain authoritative
        self.blocked = "adaptive capacity"
        return False

    def prefill_budget(self, budget, alignment, busy, auto, pass_bound, now=None):
        """Shrink only automatic compute-bound chunks, to an aligned safe size.

        A pass-bound engine gains nothing from shorter PCIe expert-copy passes.
        The existing configured budget remains the upper limit.
        """
        selected = budget
        if (self.enabled and busy and auto and not pass_bound and alignment > 0
                and budget >= 2 * alignment and len(self.prefill) >= 8):
            recent = list(self.prefill)[-8:]
            avg = sum(recent) / len(recent)
            if now is None or self.chunk_changed is None or now - self.chunk_changed >= 1.0:
                reduced = avg > (0.125 if self.chunk_reduced else 0.25)
                if reduced != self.chunk_reduced:
                    self.chunk_reduced = reduced
                    self.chunk_changed = now
            if self.chunk_reduced:
                selected = max(alignment, (budget // 2 // alignment) * alignment)
        self.last_budget = selected
        return selected

    def decode_share(self, maximum, minimum, active, waiting, auto):
        """Only adapt an automatic time split, within its configured maximum.

        Always reserve the floor; preserve explicit shares, slice mode, and the
        pre-existing QA credit/window implementation outside this helper.
        """
        share = maximum
        if self.enabled and auto and active > 0 and waiting > 0 and maximum > 0:
            share = max(minimum, min(maximum, active / (active + waiting)))
            if len(self.gaps) >= 8 and sum(list(self.gaps)[-8:]) / 8 > 0.25:
                share = maximum
        self.last_share = share
        return share

    def publish(self, now, active, prefilling, queued, parked, force=False):
        if not self.observe:
            return
        if not active:
            self.last_yield = None
        if not force and self.last_publish is not None and now - self.last_publish < 0.5:
            return
        self.last_publish = now
        result = {"policy": self.mode, "telemetry": self.telemetry}
        if self.telemetry:
            result.update(self.total, active=active, prefilling=prefilling, queued=queued, parked=parked,
                          admission_limit=self.limit if self.seats else None,
                          native_seats=self.seats or None, blocked=self.blocked,
                          prefill_rows_s=round(self.rate, 2) if self.rate is not None else None,
                          prefill_call_p95_ms=_p95(self.prefill), decode_call_p95_ms=_p95(self.decode),
                          start_call_p95_ms=_p95(self.start), decode_yield_gap_p95_ms=_p95(self.gaps),
                          disk_retry_wait_p95_ms=_p95(self.disk_wait),
                          last_decode_slots=self.last_batch, last_prefill_budget=self.last_budget,
                          last_decode_share=self.last_share)
        with self._lock:
            self._published = result

    def snapshot(self):
        with self._lock:
            return dict(self._published)
