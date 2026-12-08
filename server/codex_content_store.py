"""Immutable client-supplied text blobs. Never reads paths on the server."""
import hashlib
import sqlite3
import os
import time

class ContentStore:
    def __init__(self, directory=None, budget=128 << 20):
        self.budget = budget
        if directory:
            os.makedirs(directory, exist_ok=True)
        self.db = sqlite3.connect(os.path.join(directory, "content.sqlite3") if directory else ":memory:", timeout=1, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS blobs (id TEXT PRIMARY KEY, data BLOB NOT NULL, touched INTEGER NOT NULL)")
        self.db.commit()

    def put(self, text):
        if not isinstance(text, str):
            raise ValueError("content must be text")
        data = text.encode("utf-8")
        if len(data) > min(self.budget, 16 << 20):
            raise ValueError("content exceeds size limit")
        key = "sha256:" + hashlib.sha256(data).hexdigest()
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO blobs VALUES (?,?,?)", (key, data, time.time_ns()))
            used = self.db.execute("SELECT COALESCE(SUM(length(data)),0) FROM blobs").fetchone()[0]
            if used > self.budget:
                for rid, size in self.db.execute("SELECT id,length(data) FROM blobs ORDER BY touched").fetchall():
                    self.db.execute("DELETE FROM blobs WHERE id=?", (rid,))
                    used -= size
                    if used <= self.budget:
                        break
        return key

    def get(self, key):
        if not isinstance(key, str):
            raise ValueError("content_id must be a string")
        row = self.db.execute("SELECT data FROM blobs WHERE id=?", (key,)).fetchone()
        if row is None or "sha256:" + hashlib.sha256(row[0]).hexdigest() != key:
            raise ValueError("cached content missing or corrupt; resend original content")
        return row[0].decode("utf-8")

    def close(self):
        self.db.close()
