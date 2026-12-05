"""Bounded smart-cache retention policy. Scores are heuristics, not timings."""
import math

HOUR_NS = 3_600_000_000_000
MAX_HEAT = 32.0
MAX_PENDING = 256
FLUSH_SECONDS = 5.0
CLASS_WEIGHTS = {"content-utf8-v1": 4.0, "toolset-v1": 6.0}


def kind(ns):
    if ns == "content-utf8-v1":
        return "content"
    if ns == "toolset-v1":
        return "toolset"
    if ns.startswith("generated-turn-v1:"):
        return "generated"
    return "segment"


def age_hours(now, then):
    return max(0, now - then) / HOUR_NS


def decay(heat, at, now):
    """One-hour half-life, capped; clock rollback cannot increase heat."""
    if not math.isfinite(heat):
        return 0.0
    return min(MAX_HEAT, max(0.0, heat)) * 2.0 ** (-min(64.0, age_hours(now, at)))


def retention(ns, cost, accessed, heat, heat_at, now):
    """Higher value = retain. Favor repeated use, useful source references,
    and lower space cost; no entry has indefinite protection."""
    weight = CLASS_WEIGHTS.get(ns, 2.0 if kind(ns) == "generated" else 1.0)
    age = age_hours(now, accessed)
    return weight * (1.0 + decay(heat, heat_at, now)) / ((1.0 + age) * math.sqrt(max(1.0, cost / 4096.0)))
