"""Bounded startup warming of verified persistent token/content payloads.

Keys, not reconstructed text, are warmed. Reads still pass through the normal
namespace, token, content and generated-context checks. Never manufacture a
cache entry, touch retention heat, or issue inference during prewarming.
"""
import hashlib
import hmac
import time

from cache_policy import retention

MIB = 1 << 20
RAW_NAMESPACES = ("content-utf8-v1", "toolset-v1")
MAX_BYTES = 64 * MIB
MAX_ENTRIES = 512
MAX_CANDIDATES = 2048


class WarmIndex:
    def __init__(self, limit):
        self.limit = max(0, min(MAX_BYTES, int(limit)))
        self.rows = {}
        self.bytes = 0
        self.version = None
        self.loaded = self.loaded_bytes = self.hits = self.hit_bytes = 0
        self.invalidations = self.rejected = self.failures = 0

    def discard(self, ns, key):
        row = self.rows.pop((ns, key), None)
        if row is not None:
            self.bytes -= len(row[0]) + 256
            self.invalidations += 1

    def clear(self):
        self.invalidations += len(self.rows)
        self.rows.clear()
        self.bytes = 0

    def get(self, store, ns, key):
        if (ns, key) not in self.rows:
            return None
        version = store.data_version()
        if version is None or version != self.version:
            self.clear()  # another connection may evict or tombstone this key
            return None
        row = self.rows[(ns, key)]
        self.hits += 1
        self.hit_bytes += len(row[0])
        return row

    def touch(self, ns, key, accessed):
        row = self.rows.get((ns, key))
        if row is not None:
            self.rows[(ns, key)] = (row[0], row[1], accessed)

    def stats(self):
        return dict(entries=len(self.rows), resident_bytes=self.bytes, limit_bytes=self.limit,
                    loaded=self.loaded, loaded_bytes=self.loaded_bytes, lookup_hits=self.hits,
                    lookup_bytes=self.hit_bytes, invalidations=self.invalidations,
                    rejected=self.rejected, failures=self.failures)


def prewarm(store, max_bytes=16*MIB, max_entries=256, max_ms=250):
    """One startup pass, under the store lock; soft time limit between rows.

    The existing page cap bounds the metadata scan. Only current tokenizer
    namespaces and globally registered UTF-8 sources/toolsets are eligible.
    """
    from shared_token_cache import ENTRY_LIMIT, unpack_ids
    import sqlite3

    warm = WarmIndex(max_bytes)
    max_entries = max(0, min(MAX_ENTRIES, int(max_entries)))
    deadline = time.monotonic() + max(0, min(1000, max_ms))/1000
    if not warm.limit or not max_entries or max_ms <= 0:
        return warm
    with store.lock:
        try:
            warm.version = store.data_version()
            if warm.version is None:
                return warm
            namespaces = (store.ns, store.generated_ns) + RAW_NAMESPACES
            args = (*namespaces, MAX_CANDIDATES)
            if store.smart:
                rows = store.db.execute("""SELECT e.ns,e.key,e.cost,e.accessed,
                    COALESCE(h.heat,0),COALESCE(h.at,0) FROM entries e
                    LEFT JOIN entry_heat h ON e.ns=h.ns AND e.key=h.key
                    WHERE e.ns IN (?,?,?,?) ORDER BY e.accessed DESC LIMIT ?""", args).fetchall()
            else:
                rows = store.db.execute("""SELECT ns,key,cost,accessed,0,0 FROM entries
                    WHERE ns IN (?,?,?,?) ORDER BY accessed DESC LIMIT ?""", args).fetchall()
            now = time.time_ns()
            rows.sort(key=lambda r: (-retention(r[0], r[2], r[3], r[4], r[5], now), -r[3], r[0], r[1]))
            for ns, key, cost, _, _, _ in rows:
                if len(warm.rows) >= max_entries or time.monotonic() >= deadline:
                    break
                if cost < 256 or cost > warm.limit - warm.bytes or cost > ENTRY_LIMIT+256:
                    continue
                row = store.db.execute("SELECT payload,digest,accessed FROM entries WHERE ns=? AND key=? AND length(payload)<=?",
                                       (ns, key, min(ENTRY_LIMIT, warm.limit-warm.bytes-256))).fetchone()
                if row is None:
                    continue
                payload, digest, accessed = row
                if (not isinstance(payload, bytes) or not isinstance(digest, str) or
                        not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), digest)):
                    warm.rejected += 1
                    continue
                if ns in RAW_NAMESPACES:
                    if not hmac.compare_digest(digest, key):
                        warm.rejected += 1
                        continue
                    try:
                        payload.decode("utf-8")
                    except UnicodeError:
                        warm.rejected += 1
                        continue
                elif (ns == store.generated_ns and not payload) or unpack_ids(payload, store.vocab_limit) is None:
                    warm.rejected += 1
                    continue
                charge = len(payload)+256
                if charge > warm.limit-warm.bytes:
                    continue
                warm.rows[(ns,key)] = (payload,digest,accessed)
                warm.bytes += charge
                warm.loaded += 1
                warm.loaded_bytes += len(payload)
            if store.data_version() != warm.version:
                warm.clear()
        except (sqlite3.Error, TypeError, ValueError, UnicodeError, OverflowError, MemoryError):
            warm.failures += 1
            warm.clear()
    return warm
