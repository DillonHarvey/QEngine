"""Bounded persistent cache of exact, independently tokenized prompt segments."""
import hashlib
import json
import sqlite3
import os
import time

class TokenCache:
    def __init__(self, directory, tokenizer, budget=128 << 20, marker_namespace=None):
        self.namespace = hashlib.sha256(("qe-segment-v1\0" + tokenizer.to_str()).encode()).digest()
        self.protected_namespace = (hashlib.sha256(self.namespace + b"qe-protected-v1\0" +
            marker_namespace.encode("utf-8")).digest() if marker_namespace is not None else None)
        self.budget = budget
        self.hits = self.misses = self.tokens_reused = self.writes = 0
        os.makedirs(directory, exist_ok=True)
        self.db = sqlite3.connect(os.path.join(directory, "segments.sqlite3"), timeout=0.15, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS segments (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, touched INTEGER NOT NULL)")
        self.db.commit()

    def key(self, segment, protected=False):
        namespace = self.protected_namespace if protected else self.namespace
        if namespace is None:
            raise ValueError("protected token namespace unavailable")
        return hashlib.sha256(namespace + segment.encode("utf-8")).digest()

    def get(self, segment, protected=False):
        try:
            key = self.key(segment, protected)
            row = self.db.execute("SELECT tokens FROM segments WHERE key=?", (key,)).fetchone()
            if row is not None:
                data = row[0]
                digest, payload = data[:32], data[32:]
                if hashlib.sha256(key + payload).digest() == digest:
                    ids = json.loads(payload)
                    if isinstance(ids, list) and all(type(i) is int and 0 <= i < 2**31 for i in ids):
                        self.hits += 1
                        self.tokens_reused += len(ids)
                        # Keep frequently reused setup/instruction segments hot on disk.
                        try:
                            with self.db:
                                self.db.execute("UPDATE segments SET touched=? WHERE key=?", (time.time_ns(), key))
                        except sqlite3.Error:
                            pass
                        return ids
        except (sqlite3.Error, ValueError, TypeError):
            pass
        self.misses += 1
        return None

    def put(self, segment, ids, protected=False):
        try:
            key = self.key(segment, protected)
            payload = json.dumps(ids, separators=(",", ":")).encode()
            data = hashlib.sha256(key + payload).digest() + payload
            if len(data) + len(key) > self.budget:
                return
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO segments VALUES (?, ?, ?)", (key, data, time.time_ns()))
                self.writes += 1
                size = self.db.execute("SELECT COALESCE(SUM(length(tokens)+length(key)),0) FROM segments").fetchone()[0]
                if size > self.budget:
                    for k, n in self.db.execute("SELECT key,length(tokens)+length(key) FROM segments ORDER BY touched,key").fetchall():
                        self.db.execute("DELETE FROM segments WHERE key=?", (k,))
                        size -= n
                        if size <= self.budget:
                            break
        except (sqlite3.Error, ValueError, TypeError):
            pass

    def stats(self):
        count, size = self.db.execute('SELECT COUNT(*), COALESCE(SUM(length(tokens)+length(key)),0) FROM segments').fetchone()
        return {'hits': self.hits, 'misses': self.misses, 'tokens_reused': self.tokens_reused, 'writes': self.writes, 'entries': count, 'payload_bytes': size, 'budget_bytes': self.budget}

    def close(self):
        self.db.close()
