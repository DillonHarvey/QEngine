"""Persistent, exact tokenization and context-bound generated-token replay.

This is not a KV cache: only the native engine may decide which model states
are reusable. Token IDs are reversible text; keep the directory private.
"""
import array
import hashlib
import os
import sqlite3
import sys
import threading
import time


def pack_ids(ids):
    a = array.array("I", ids)
    if a.itemsize != 4:
        raise ValueError("expected 32-bit token IDs")
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def unpack_ids(data):
    a = array.array("I")
    a.frombytes(data)
    if sys.byteorder != "little":
        a.byteswap()
    return a.tolist()


def namespace(tokenizer_json, seg_mark, tokenizer_version, marker_source, model):
    h = hashlib.sha256(b"qengine-exact-token-cache-v1")
    for part in (tokenizer_json, seg_mark, tokenizer_version, marker_source, model):
        b = part.encode("utf-8") if isinstance(part, str) else part
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.digest()


class PersistentTokenCache:
    """SQLite with a fixed page budget, checksummed payloads and bounded LRU.

    Each completed insertion is committed. Multiple workers may share the same
    local database. Contention, invalid rows and I/O failures are cache misses.
    """
    def __init__(self, directory, scope, vocab, mb=256):
        self.scope, self.vocab = scope, int(vocab)
        self.budget = max(1, int(mb)) * (1 << 20)
        self.lock = threading.RLock()
        self.counts = dict(disk_hits=0, disk_misses=0, tokens=0, writes=0,
                           errors=0, evicted=0, replay_hits=0)
        self.db = None
        self.path = os.path.join(os.path.expanduser(directory), "tokens-v1.sqlite3")
        try:
            os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=0.05, check_same_thread=False)
            self.db = db
            if os.name != "nt":
                os.chmod(self.path, 0o600)
            db.execute("PRAGMA busy_timeout=50")
            db.execute("PRAGMA auto_vacuum=FULL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("CREATE TABLE IF NOT EXISTS tokens ("
                       "k BLOB PRIMARY KEY, payload BLOB NOT NULL, digest BLOB NOT NULL,"
                       "atime INTEGER NOT NULL) WITHOUT ROWID")
            db.execute("CREATE INDEX IF NOT EXISTS tokens_atime ON tokens(atime)")
            db.commit()
            self.pages = max(16, self.budget // db.execute("PRAGMA page_size").fetchone()[0])
            while db.execute("PRAGMA page_count").fetchone()[0] > self.pages:
                if not self._evict():
                    break
            db.execute("PRAGMA max_page_count=" + str(self.pages))
        except (OSError, sqlite3.Error, ValueError) as ex:
            self._error(ex)
            self.close()

    def _error(self, ex):
        self.counts["errors"] += 1
        if self.counts["errors"] == 1:
            print("[token-cache] unavailable or degraded: " + str(ex), flush=True)

    def key(self, text, kind="segment", context=b""):
        # Exact rendered bytes, including protected marker sentinels and spaces.
        h = hashlib.sha256(self.scope)
        h.update(kind.encode("ascii") + b"\0")
        h.update(len(context).to_bytes(4, "little"))
        h.update(context)
        h.update(text.encode("utf-8"))
        return h.digest()

    def _evict(self):
        with self.db:
            cur = self.db.execute(
                "DELETE FROM tokens WHERE k IN (SELECT k FROM tokens ORDER BY atime LIMIT 128)")
        n = max(0, cur.rowcount)
        self.counts["evicted"] += n
        return n

    def get(self, key, replay=False):
        with self.lock:
            if self.db is None:
                return None
            try:
                row = self.db.execute("SELECT payload,digest,atime FROM tokens WHERE k=?", (key,)).fetchone()
                if row is not None:
                    data, digest, atime = row
                    valid = (len(data) % 4 == 0 and len(data) <= self.budget // 4
                             and hashlib.sha256(key + data).digest() == digest)
                    ids = unpack_ids(data) if valid else None
                    if ids is not None and all(t < self.vocab for t in ids):
                        self.counts["disk_hits"] += 1
                        self.counts["tokens"] += len(ids)
                        self.counts["replay_hits"] += int(replay)
                        now = int(time.time())
                        if now - atime >= 60:  # do not fsync every hot lookup
                            try:
                                with self.db:
                                    self.db.execute("UPDATE tokens SET atime=? WHERE k=?", (now, key))
                            except sqlite3.Error as ex:
                                self._error(ex)
                        return ids
                    with self.db:
                        self.db.execute("DELETE FROM tokens WHERE k=?", (key,))
                    self._error(ValueError("invalid token payload"))
            except (sqlite3.Error, ValueError, TypeError) as ex:
                self._error(ex)
            self.counts["disk_misses"] += 1
            return None

    def put(self, key, ids, replay=False):
        if len(ids) < (1 if replay else 128) or len(ids) * 4 > self.budget // 4:
            return
        with self.lock:
            if self.db is None:
                return
            try:
                if any(t < 0 or t >= self.vocab for t in ids):
                    return
                data = pack_ids(ids)
                digest = hashlib.sha256(key + data).digest()
                for attempt in range(2):
                    try:
                        with self.db:
                            cur = self.db.execute("INSERT OR IGNORE INTO tokens VALUES (?,?,?,?)",
                                                  (key, data, digest, int(time.time())))
                        self.counts["writes"] += max(0, cur.rowcount)
                        return
                    except sqlite3.Error as ex:
                        if (getattr(ex, "sqlite_errorcode", None) != sqlite3.SQLITE_FULL
                                or attempt or not self._evict()):
                            raise
            except (sqlite3.Error, ValueError, OverflowError, TypeError) as ex:
                self._error(ex)

    def snapshot(self):
        with self.lock:
            return dict(self.counts, enabled=self.db is not None,
                        budget_bytes=self.budget)

    def close(self):
        with self.lock:
            if self.db is not None:
                try:
                    self.db.close()
                except sqlite3.Error as ex:
                    self._error(ex)
                finally:
                    self.db = None


def shared_prefix_target(a, b, cached, progress, minimum, hint=0):
    """An in-flight donor may publish this prefix soon; never a claimed KV hit.

    The final input row cannot be skipped without the native logits/state.
    Prefer the donor's explicit system-end checkpoint when it is sufficient.
    """
    limit = min(len(a), len(b)) - 1
    if limit < cached + minimum:
        return 0
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    if lo < cached + minimum:
        return 0
    target = hint if cached + minimum <= hint <= lo else lo
    return target if progress < target else 0
