"""Bounded, local, persistent cache of exact rendered prompt segments and toolsets.

No model state is stored here; the native KV archive handles that. Token IDs are
only read from locally tokenized segments or completed generations, never
from an HTTP request. A miss,
corrupt record, or unavailable SQLite database must not break ordinary chat.
"""
import array
import collections
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import time

import cache_policy as policy

MIB = 1 << 20
DB_LIMIT = 128 * MIB
ENTRY_LIMIT = 4 * MIB
PAYLOAD_LIMIT = 96 * MIB
TOOL_NS = "toolset-v1"
TOOL_PREFIX = "qetool_"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def namespace(tokenizer_json, tokenizer_version, template_bytes, seg_mark, marker_bytes):
    """Invalidate token entries whenever their tokenizer/rendering semantics change."""
    h = hashlib.sha256()
    for part in (b"qe-segment-v1", tokenizer_json.encode("utf-8"),
                 tokenizer_version.encode("utf-8"), template_bytes,
                 seg_mark.encode("utf-8"), marker_bytes):
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return h.hexdigest()


def eligible(segment, allow_assistant=False):
    # Only the context-bound generated replay path keeps sampled IDs out of
    # the ordinary segment index. It can safely cache *normal tokenization*
    # of complete assistant history on a generated replay miss.
    # Skip tiny segments: the disk round trip may cost more than tokenizing.
    assistant = segment.startswith("<|im_start|>assistant")
    return len(segment) >= 256 and (not assistant or
           (allow_assistant and segment.endswith("<|im_end|>\n")))


def pack_ids(ids):
    values = array.array("I", ids)
    if values.itemsize != 4:
        raise ValueError("expected 32-bit unsigned integer array")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def unpack_ids(payload, vocab_limit):
    if len(payload) % 4:
        return None
    values = array.array("I")
    if values.itemsize != 4:
        return None
    values.frombytes(payload)
    if sys.byteorder != "little":
        values.byteswap()
    if values and max(values) >= vocab_limit:
        return None
    return values.tolist()


class CacheError(ValueError):
    pass


class _AdmissionRefused(Exception):
    pass


class SharedTokenCache:
    def __init__(self, root, ns, vocab_limit, db_limit=DB_LIMIT,
                 payload_limit=PAYLOAD_LIMIT, smart=False):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.root / "tokens.sqlite3"
        # Create a private file when possible. Existing directory permissions
        # and Windows ACLs are the operator's responsibility.
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        except FileExistsError:
            pass
        self.ns, self.vocab_limit = ns, vocab_limit
        self.payload_limit = min(payload_limit, db_limit)
        self.lock = threading.RLock()
        self.smart = bool(smart)
        self.warm_index = None
        self._heat_pending = collections.OrderedDict()
        self._probation = collections.OrderedDict()
        self._last_heat_flush = time.monotonic()
        self.generated_ns = "generated-turn-v1:" + ns
        self.counters = dict(segment_hits=0, segment_misses=0, segment_tokens_loaded=0,
                             toolset_hits=0, toolset_misses=0, write_failures=0,
                             generated_hits=0, generated_misses=0, generated_tokens_loaded=0,
                             generated_ram_hits=0, generated_ram_tokens=0,
                             generated_saved=0, generated_conflicts=0, generated_write_skips=0,
                             generated_invalid=0, policy_evictions=0, policy_evicted_bytes=0,
                             policy_admission_skips=0, policy_heat_flushes=0, policy_heat_failures=0,
                             policy_promotions=0)
        self.db = sqlite3.connect(str(self.path), timeout=0.1, check_same_thread=False)
        try:
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.execute("PRAGMA cache_size=-4096")
            page_size = self.db.execute("PRAGMA page_size").fetchone()[0]
            pages = db_limit // page_size
            if pages < 16 or self.db.execute("PRAGMA page_count").fetchone()[0] > pages:
                raise CacheError("token database already exceeds the configured file budget")
            limit = self.db.execute(f"PRAGMA max_page_count={pages}").fetchone()[0]
            if limit > pages:
                raise CacheError("could not enforce token database page budget")
            with self.db:
                self.db.execute("""CREATE TABLE IF NOT EXISTS entries (
                    ns TEXT NOT NULL, key TEXT NOT NULL, payload BLOB NOT NULL,
                    digest TEXT NOT NULL, cost INTEGER NOT NULL, accessed INTEGER NOT NULL,
                    PRIMARY KEY (ns, key))""")
                self.db.execute("CREATE INDEX IF NOT EXISTS entries_lru ON entries(accessed)")
                if self.smart:
                    # Separate table: old cache binaries can still use their
                    # original six-column entries INSERT. The deletion trigger
                    # prevents orphaned metadata even from a legacy writer.
                    self.db.execute("""CREATE TABLE IF NOT EXISTS entry_heat (
                        ns TEXT NOT NULL, key TEXT NOT NULL, heat REAL NOT NULL,
                        at INTEGER NOT NULL, PRIMARY KEY(ns,key))""")
                    self.db.execute("""CREATE TRIGGER IF NOT EXISTS entry_heat_delete
                        AFTER DELETE ON entries BEGIN
                          DELETE FROM entry_heat WHERE ns=OLD.ns AND key=OLD.key;
                        END""")
                    self.db.execute("""DELETE FROM entry_heat WHERE NOT EXISTS (
                        SELECT 1 FROM entries e WHERE e.ns=entry_heat.ns AND e.key=entry_heat.key)""")
                victims = self._room(0)
                if victims is None:
                    raise CacheError("cannot satisfy token index budget")
            self._note_evictions(victims)
        except (sqlite3.Error, CacheError):
            self.db.close()
            raise

    def close(self):
        with self.lock:
            self._flush_heat_locked()
            self.db.close()

    def note_access(self, ns, key):
        """Batch successful use signals, including RAM hits; never create an entry.

        At most MAX_PENDING keys and MAX_HEAT events per key. Admission flushes
        the batch first so a frequently used entry cannot look cold merely
        because its reads came from RAM. Probes/registrations are not hits.
        """
        if not self.smart:
            return
        with self.lock:
            now = time.time_ns()
            previous, _ = self._heat_pending.pop((ns, key), (0, now))
            self._heat_pending[(ns, key)] = (min(policy.MAX_HEAT, previous + 1), now)
            elapsed = time.monotonic() - self._last_heat_flush
            if (elapsed >= policy.FLUSH_SECONDS or
                    (len(self._heat_pending) >= policy.MAX_PENDING and elapsed >= 0.25)):
                self._flush_heat_locked()
            while len(self._heat_pending) > policy.MAX_PENDING:
                self._heat_pending.popitem(last=False)

    def _flush_heat_locked(self):
        if not self.smart or not self._heat_pending:
            return
        self._last_heat_flush = time.monotonic()
        try:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                for (ns, key), (count, at) in self._heat_pending.items():
                    row = self.db.execute("""SELECT e.accessed, COALESCE(h.heat,0), COALESCE(h.at,0)
                        FROM entries e LEFT JOIN entry_heat h ON e.ns=h.ns AND e.key=h.key
                        WHERE e.ns=? AND e.key=?""", (ns, key)).fetchone()
                    if row is None:
                        continue
                    accessed, heat, old_at = row
                    when = max(at, old_at)
                    value = min(policy.MAX_HEAT, policy.decay(heat, old_at, when) +
                                policy.decay(count, at, when))
                    self.db.execute("UPDATE entries SET accessed=? WHERE ns=? AND key=?",
                                    (max(accessed, at), ns, key))
                    self.db.execute("INSERT OR REPLACE INTO entry_heat VALUES (?,?,?,?)",
                                    (ns, key, value, when))
        except sqlite3.Error:
            self.counters["policy_heat_failures"] += 1
            return
        self._heat_pending.clear()
        self.counters["policy_heat_flushes"] += 1

    def flush_policy(self):
        with self.lock:
            self._flush_heat_locked()

    def note_segment_ram_hit(self, segment, ids=None):
        if not self.smart:
            return
        try:
            key = sha(segment.encode("utf-8"))
        except UnicodeError:
            return
        with self.lock:
            candidate = self._probation.get(key)
            if candidate is None or ids is None:
                self.note_access(self.ns, key)
                return
            heat, at, attempts, retry_at = candidate
            now = time.time_ns()
            heat = min(policy.MAX_HEAT, policy.decay(heat, at, now) + 1)
            attempts += 1
            # A previously refused one-off can earn admission through real
            # RAM use. Retry at 4, 8, 16 and 32 hits, then at most once/30s.
            if attempts in (4, 8, 16, 32) or (attempts > 32 and time.monotonic() >= retry_at):
                retry_at = time.monotonic() + 30
                try:
                    if self._write(self.ns, key, pack_ids(ids), admission_heat=heat):
                        self._probation.pop(key, None)
                        self.counters["policy_promotions"] += 1
                        return
                except (OverflowError, ValueError, TypeError):
                    pass
            self._probation[key] = (heat, now, min(attempts, 33), retry_at)
            self._probation.move_to_end(key)

    def prewarm(self, max_bytes=16*MIB, max_entries=256, max_ms=250):
        from cache_prewarm import prewarm
        with self.lock:
            self.warm_index = prewarm(self, max_bytes, max_entries, max_ms)
            return self.warm_index.stats()

    def _note_evictions(self, victims):
        if self.warm_index is not None:
            for ns, key, _ in victims:
                self.warm_index.discard(ns, key)
        self.counters["policy_evictions"] += len(victims)
        self.counters["policy_evicted_bytes"] += sum(x[2] for x in victims)

    def _room(self, need, incoming_ns=None, incoming_heat=0.0):
        # Plan before deleting anything; the enclosing transaction rolls back
        # if admission or the physical page cap refuses the eventual insert.
        used = self.db.execute("SELECT COALESCE(SUM(cost),0) FROM entries").fetchone()[0]
        required = max(0, used + need - self.payload_limit)
        if not required:
            return []
        if need > self.payload_limit:
            return None
        if self.smart:
            now = time.time_ns()
            rows = self.db.execute("""SELECT e.ns,e.key,e.cost,e.accessed,
                COALESCE(h.heat,0),COALESCE(h.at,0) FROM entries e
                LEFT JOIN entry_heat h ON e.ns=h.ns AND e.key=h.key""").fetchall()
            def value(row):
                ns, _, cost, accessed, heat, at = row
                return policy.retention(ns, cost, accessed, heat, at, now)
            rows.sort(key=lambda row: (value(row), row[3], row[0], row[1]))
            # Only speculative ordinary tokenization is optional. Don't
            # sacrifice hotter entries for a first-use segment of lower value.
            ceiling = (policy.retention(incoming_ns, need, now, incoming_heat, now, now)
                       if incoming_ns is not None and policy.kind(incoming_ns) == "segment" else None)
        else:
            rows = self.db.execute("SELECT ns,key,cost FROM entries ORDER BY accessed,ns,key")
            ceiling = None
        victims = []
        for row in rows:
            if ceiling is not None and value(row) > ceiling:
                return None
            victims.append(tuple(row[:3]))
            required -= row[2]
            if required <= 0:
                break
        if required > 0:
            return None
        self.db.executemany("DELETE FROM entries WHERE ns=? AND key=?", [(n, k) for n, k, _ in victims])
        return victims

    def _read(self, ns, key, touch=True):
        with self.lock:
            try:
                row = self.warm_index.get(self, ns, key) if self.warm_index is not None else None
                if row is None:
                    row = self.db.execute("SELECT payload,digest,accessed FROM entries WHERE ns=? AND key=?",
                                          (ns, key)).fetchone()
                if row is None:
                    return None
                payload, digest, accessed = row
                if not isinstance(payload, bytes) or not isinstance(digest, str) or not hmac.compare_digest(sha(payload), digest):
                    with self.db:
                        self.db.execute("DELETE FROM entries WHERE ns=? AND key=?", (ns, key))
                    if self.warm_index is not None:
                        self.warm_index.discard(ns, key)
                    return None
                # Smart mode records successful uses in a bounded batch.
                # Legacy mode retains the original throttled timestamp policy.
                if self.smart:
                    if touch:
                        self.note_access(ns, key)
                    return payload
                now = time.time_ns()
                if now - accessed >= 60_000_000_000:
                    try:
                        with self.db:
                            self.db.execute("UPDATE entries SET accessed=? WHERE ns=? AND key=?",
                                            (now, ns, key))
                        if self.warm_index is not None:
                            self.warm_index.touch(ns, key, now)
                    except sqlite3.Error:
                        pass
                return payload
            except (sqlite3.Error, TypeError, ValueError):
                return None

    def _write(self, ns, key, payload, reject_conflicts=False, admission_heat=0.0):
        if len(payload) > ENTRY_LIMIT:
            return False
        cost = len(payload) + 256
        if cost > self.payload_limit:
            return False
        digest = sha(payload)
        with self.lock:
            self._flush_heat_locked()
            try:
                with self.db:
                    # Acquire a writer transaction before computing global
                    # usage; another connection cannot overcommit the budget.
                    self.db.execute("BEGIN IMMEDIATE")
                    old = self.db.execute("SELECT digest,payload FROM entries WHERE ns=? AND key=?",
                                          (ns, key)).fetchone()
                    if old and old[0] == digest and old[1] == payload:
                        return True
                    if (reject_conflicts and old and isinstance(old[1], bytes) and
                            isinstance(old[0], str) and hmac.compare_digest(sha(old[1]), old[0])):
                        # Ambiguous generated tokenization. A persistent empty
                        # tombstone makes subsequent lookups miss, and cannot
                        # be overwritten by another variant until evicted.
                        if not old[1]:
                            return False
                        self.counters["generated_conflicts"] += 1
                        payload, digest, cost = b"", sha(b""), 256
                    if self.warm_index is not None:
                        self.warm_index.discard(ns, key)
                    self.db.execute("DELETE FROM entries WHERE ns=? AND key=?", (ns, key))
                    victims = self._room(cost, ns, admission_heat)
                    if victims is None:
                        raise _AdmissionRefused()
                    now = time.time_ns()
                    self.db.execute("INSERT INTO entries VALUES (?,?,?,?,?,?)",
                                    (ns, key, payload, digest, cost, now))
                    if self.smart and admission_heat:
                        self.db.execute("INSERT OR REPLACE INTO entry_heat VALUES (?,?,?,?)",
                                        (ns, key, admission_heat, now))
                self._note_evictions(victims)
                return bool(payload) if reject_conflicts else True
            except _AdmissionRefused:
                self.counters["policy_admission_skips"] += 1
                return False
            except sqlite3.Error:
                self.counters["write_failures"] += 1
                return False

    def get_segment(self, segment):
        try:
            key = sha(segment.encode("utf-8"))
        except UnicodeError:
            return None
        data = self._read(self.ns, key, touch=False)
        ids = None if data is None else unpack_ids(data, self.vocab_limit)
        with self.lock:
            self.counters["segment_hits" if ids is not None else "segment_misses"] += 1
            if ids is not None:
                self.counters["segment_tokens_loaded"] += len(ids)
                self.note_access(self.ns, key)
        return ids

    def put_segment(self, segment, ids):
        try:
            key = sha(segment.encode("utf-8"))
            data = pack_ids(ids)
            with self.lock:
                skips = self.counters["policy_admission_skips"]
                ok = self._write(self.ns, key, data)
                if ok:
                    self._probation.pop(key, None)
                elif self.smart and self.counters["policy_admission_skips"] > skips:
                    self._probation.setdefault(key, (0.0, time.time_ns(), 0, 0.0))
                    self._probation.move_to_end(key)
                    while len(self._probation) > policy.MAX_PENDING:
                        self._probation.popitem(last=False)
                return ok
        except (UnicodeError, OverflowError, ValueError, TypeError):
            return False

    def data_version(self):
        with self.lock:
            try:
                return self.db.execute("PRAGMA data_version").fetchone()[0]
            except sqlite3.Error:
                return None

    def get_generated(self, key):
        data = self._read(self.generated_ns, key, touch=False)
        return unpack_ids(data, self.vocab_limit) if data else None

    def note_generated_disk_lookup(self, tokens=0, invalid=False, key=None):
        # Count only replayed IDs, after the caller verifies the contextual
        # signature. A checksum-valid but misplaced payload is not a hit.
        with self.lock:
            self.counters["generated_hits" if tokens else "generated_misses"] += 1
            self.counters["generated_tokens_loaded"] += tokens
            self.counters["generated_invalid"] += bool(invalid)
            if tokens and key is not None:
                self.note_access(self.generated_ns, key)

    def put_generated(self, key, ids):
        try:
            payload = pack_ids(ids)
            ok = bool(payload and unpack_ids(payload, self.vocab_limit) is not None and
                      self._write(self.generated_ns, key, payload, reject_conflicts=True))
        except (OverflowError, ValueError, TypeError):
            ok = False
        with self.lock:
            self.counters["generated_saved" if ok else "generated_write_skips"] += 1
        return ok

    def note_generated_ram_hit(self, tokens, key=None):
        with self.lock:
            self.counters["generated_ram_hits"] += 1
            self.counters["generated_ram_tokens"] += tokens
            if key is not None:
                self.note_access(self.generated_ns, key)

    @staticmethod
    def _validate_tools(tools):
        if not isinstance(tools, list) or not tools:
            raise CacheError("tools must be a nonempty list of OpenAI function definitions")
        for tool in tools:
            f = tool.get("function") if isinstance(tool, dict) else None
            if (not isinstance(f, dict) or tool.get("type") != "function" or
                    not isinstance(f.get("name"), str) or not f["name"]):
                raise CacheError("each tool must have type=function and a nonempty function.name")

    def register_tools(self, tools):
        self._validate_tools(tools)
        try:
            data = json.dumps(tools, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (ValueError, TypeError, UnicodeError) as ex:
            raise CacheError("tool definitions must be valid JSON") from ex
        key = sha(data)
        if not self._write(TOOL_NS, key, data):
            raise CacheError("toolset is too large or persistent storage is unavailable")
        return TOOL_PREFIX + key

    def get_tools(self, ref):
        if not isinstance(ref, str) or not re.fullmatch(r"qetool_[0-9a-f]{64}", ref):
            raise CacheError("invalid qengine_toolset identifier")
        key = ref[len(TOOL_PREFIX):]
        data = self._read(TOOL_NS, key, touch=False)
        tools = None
        if data is not None and hmac.compare_digest(sha(data), key):
            try:
                tools = json.loads(data)
                self._validate_tools(tools)
            except (ValueError, TypeError, UnicodeError):
                tools = None
        with self.lock:
            self.counters["toolset_hits" if tools is not None else "toolset_misses"] += 1
            if tools is not None:
                self.note_access(TOOL_NS, key)
        if tools is None:
            raise CacheError("toolset missing or evicted; register the definitions again")
        return tools

    def stats(self):
        with self.lock:
            try:
                rows, used = self.db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(cost),0) FROM entries").fetchone()
                classes = {}
                for ns, n, size in self.db.execute("SELECT ns,COUNT(*),SUM(cost) FROM entries GROUP BY ns"):
                    bucket = classes.setdefault(policy.kind(ns), {"entries": 0, "logical_bytes": 0})
                    bucket["entries"] += n
                    bucket["logical_bytes"] += size
                return dict(self.counters, entries=rows, logical_bytes=used,
                            database_bytes=self.path.stat().st_size,
                            logical_budget_bytes=self.payload_limit,
                            policy="smart" if self.smart else "lru", classes=classes,
                            pending_heat_keys=len(self._heat_pending), probation_entries=len(self._probation),
                            prewarm=self.warm_index.stats() if self.warm_index is not None else None)
            except (OSError, sqlite3.Error):
                return dict(self.counters, unavailable=True)


def resolve_toolset(body, cache):
    """Resolve before existing request validation, template and tool parser."""
    if not isinstance(body, dict) or "qengine_toolset" not in body:
        return body
    if body.get("tools") is not None:
        raise CacheError("send tools or qengine_toolset, not both")
    if cache is None:
        raise CacheError("persistent toolsets are disabled")
    result = dict(body)
    result["tools"] = cache.get_tools(result.pop("qengine_toolset"))
    return result
