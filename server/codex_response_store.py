"""Bounded durable response replay, isolated by served model."""
import hashlib
import json
import os
import sqlite3
import time

class ResponseStore:
    def __init__(self, directory, model, budget=128 << 20, limit=256):
        os.makedirs(directory, exist_ok=True)
        self.budget, self.limit = budget, limit
        self.namespace = hashlib.sha256(model.encode()).hexdigest()
        self.db = sqlite3.connect(os.path.join(directory, "responses.sqlite3"), timeout=1, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS responses (id TEXT PRIMARY KEY, model TEXT NOT NULL, payload BLOB NOT NULL, touched INTEGER NOT NULL)")
        self.db.commit()

    def get(self, rid):
        try:
            row = self.db.execute("SELECT payload FROM responses WHERE id=? AND model=?", (rid, self.namespace)).fetchone()
            if row is not None:
                payload = json.loads(row[0])
                history, response = payload[:2]
                replay = payload[2] if len(payload) > 2 else {}
                return history, response, len(row[0]), replay
        except (sqlite3.Error, ValueError, TypeError):
            pass
        return None

    def put(self, rid, history, response, replay=None):
        try:
            payload = json.dumps([history, response, replay or {}], ensure_ascii=False).encode()
            if len(payload) > self.budget:
                return
            with self.db:
                # Use a logical write timestamp within the insert transaction.
                # Windows clocks can return identical values for adjacent writes;
                # wall clocks can also move backwards. Existing tied rows retain
                # their insertion order via the rowid tiebreaker.
                self.db.execute(
                    "INSERT OR REPLACE INTO responses "
                    "SELECT ?,?,?,MAX(?,COALESCE(MAX(touched),0)+1) FROM responses",
                    (rid, self.namespace, payload, time.time_ns()),
                )
                rows = self.db.execute(
                    "SELECT id,length(payload) FROM responses ORDER BY touched DESC,rowid DESC"
                ).fetchall()
                used = 0
                for i, (key, size) in enumerate(rows):
                    used += size
                    if i >= self.limit or used > self.budget:
                        self.db.execute("DELETE FROM responses WHERE id=?", (key,))
        except (sqlite3.Error, ValueError, TypeError):
            pass

    def close(self):
        self.db.close()
