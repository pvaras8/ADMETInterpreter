"""Durable per-run cache and row results, serialized by an advisory run lock."""
import fcntl
import json
import sqlite3
from contextlib import contextmanager

from .common import canonical_json


@contextmanager
def run_lock(path):
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Run is already active") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class State:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS rows (row_id TEXT PRIMARY KEY, detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT NOT NULL);
        """)

    def get_row(self, row_id):
        row = self.connection.execute("SELECT detail FROM rows WHERE row_id=?", (row_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_get(self, key):
        row = self.connection.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_put(self, key, response):
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO cache VALUES (?,?)", (key, canonical_json(response)))

    def save(self, row_id, detail):
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO rows VALUES (?,?)", (row_id, canonical_json(detail)))

    def iter_rows(self):
        for (detail,) in self.connection.execute("SELECT detail FROM rows ORDER BY row_id"):
            yield json.loads(detail)

    def close(self):
        self.connection.close()
