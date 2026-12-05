"""Bounded, local, persistent cache of exact rendered prompt segments and toolsets.

No model state is stored here; the native KV archive handles that. Token IDs are
only read from locally tokenized segments or completed generations, never
from an HTTP request. A miss,
corrupt record, or unavailable SQLite database must not break ordinary chat.
"""
import array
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


class SharedTokenCache:
    def __init__(self, root, ns, vocab_limit, db_limit=DB_LIMIT,
                 payload_limit=PAYLOAD_LIMIT):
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
        self.generated_ns = "generated-turn-v1:" + ns
        self.counters = dict(segment_hits=0, segment_misses=0, segment_tokens_loaded=0,
                             toolset_hits=0, toolset_misses=0, write_failures=0,
                             generated_hits=0, generated_misses=0, generated_tokens_loaded=0,
                             generated_ram_hits=0, generated_ram_tokens=0,
                             generated_saved=0, generated_conflicts=0, generated_write_skips=0,
                             generated_invalid=0)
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
                self._room(0)
        except (sqlite3.Error, CacheError):
            self.db.close()
            raise

    def close(self):
        with self.lock:
            self.db.close()

    def _room(self, need):
        # Include conservative metadata cost, across every tokenizer namespace
        # and registered toolset. SQLite separately enforces the physical file cap.
        used = self.db.execute("SELECT COALESCE(SUM(cost),0) FROM entries").fetchone()[0]
        while used + need > self.payload_limit:
            rows = self.db.execute(
                "SELECT ns,key,cost FROM entries ORDER BY accessed,ns,key LIMIT 64"
            ).fetchall()
            if not rows:
                return False
            victims = []
            for ns, key, cost in rows:
                victims.append((ns, key))
                used -= cost
                if used + need <= self.payload_limit:
                    break
            self.db.executemany("DELETE FROM entries WHERE ns=? AND key=?", victims)
        return True

    def _read(self, ns, key):
        with self.lock:
            try:
                row = self.db.execute("SELECT payload,digest,accessed FROM entries WHERE ns=? AND key=?",
                                      (ns, key)).fetchone()
                if row is None:
                    return None
                payload, digest, accessed = row
                if not isinstance(payload, bytes) or not isinstance(digest, str) or not hmac.compare_digest(sha(payload), digest):
                    with self.db:
                        self.db.execute("DELETE FROM entries WHERE ns=? AND key=?", (ns, key))
                    return None
                # A disk hit only (RAM hits stay in Generator.seg_cache).
                now = time.time_ns()
                if now - accessed >= 60_000_000_000:
                    try:
                        with self.db:
                            self.db.execute("UPDATE entries SET accessed=? WHERE ns=? AND key=?",
                                            (now, ns, key))
                    except sqlite3.Error:
                        pass
                return payload
            except (sqlite3.Error, TypeError, ValueError):
                return None

    def _write(self, ns, key, payload, reject_conflicts=False):
        if len(payload) > ENTRY_LIMIT:
            return False
        cost = len(payload) + 256
        if cost > self.payload_limit:
            return False
        digest = sha(payload)
        with self.lock:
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
                    self.db.execute("DELETE FROM entries WHERE ns=? AND key=?", (ns, key))
                    if not self._room(cost):
                        return False
                    self.db.execute("INSERT INTO entries VALUES (?,?,?,?,?,?)",
                                    (ns, key, payload, digest, cost, time.time_ns()))
                return bool(payload) if reject_conflicts else True
            except sqlite3.Error:
                self.counters["write_failures"] += 1
                return False

    def get_segment(self, segment):
        try:
            key = sha(segment.encode("utf-8"))
        except UnicodeError:
            return None
        data = self._read(self.ns, key)
        ids = None if data is None else unpack_ids(data, self.vocab_limit)
        with self.lock:
            self.counters["segment_hits" if ids is not None else "segment_misses"] += 1
            if ids is not None:
                self.counters["segment_tokens_loaded"] += len(ids)
        return ids

    def put_segment(self, segment, ids):
        try:
            return self._write(self.ns, sha(segment.encode("utf-8")), pack_ids(ids))
        except (UnicodeError, OverflowError, ValueError, TypeError):
            return False

    def data_version(self):
        with self.lock:
            try:
                return self.db.execute("PRAGMA data_version").fetchone()[0]
            except sqlite3.Error:
                return None

    def get_generated(self, key):
        data = self._read(self.generated_ns, key)
        return unpack_ids(data, self.vocab_limit) if data else None

    def note_generated_disk_lookup(self, tokens=0, invalid=False):
        # Count only replayed IDs, after the caller verifies the contextual
        # signature. A checksum-valid but misplaced payload is not a hit.
        with self.lock:
            self.counters["generated_hits" if tokens else "generated_misses"] += 1
            self.counters["generated_tokens_loaded"] += tokens
            self.counters["generated_invalid"] += bool(invalid)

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

    def note_generated_ram_hit(self, tokens):
        with self.lock:
            self.counters["generated_ram_hits"] += 1
            self.counters["generated_ram_tokens"] += tokens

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
        data = self._read(TOOL_NS, key)
        tools = None
        if data is not None and hmac.compare_digest(sha(data), key):
            try:
                tools = json.loads(data)
                self._validate_tools(tools)
            except (ValueError, TypeError, UnicodeError):
                tools = None
        with self.lock:
            self.counters["toolset_hits" if tools is not None else "toolset_misses"] += 1
        if tools is None:
            raise CacheError("toolset missing or evicted; register the definitions again")
        return tools

    def stats(self):
        with self.lock:
            try:
                rows, used = self.db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(cost),0) FROM entries").fetchone()
                return dict(self.counters, entries=rows, logical_bytes=used,
                            database_bytes=self.path.stat().st_size,
                            logical_budget_bytes=self.payload_limit)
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
