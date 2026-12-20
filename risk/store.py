"""Small SQL event store. Table and column names are fixed, all values are bound."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime


def now():
    return datetime.now(UTC).isoformat(timespec="microseconds")


class Conflict(Exception):
    pass


class Store:
    def __init__(self, url):
        self.url = url
        self.pg = url.startswith(("postgresql://", "postgres://"))
        if not self.pg and not url.startswith("sqlite:///"):
            raise ValueError("Use a postgresql:// URL or sqlite:/// followed by a file path")

    @contextmanager
    def connection(self):
        if self.pg:
            import psycopg

            db = psycopg.connect(self.url, connect_timeout=5)
        else:
            db = sqlite3.connect(self.url.removeprefix("sqlite:///"), timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def query(self, db, statement, args=()):
        return db.execute(statement.replace("?", "%s") if self.pg else statement, args)

    def init(self):
        with self.connection() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS transactions (
                id TEXT PRIMARY KEY, created TEXT NOT NULL, status TEXT NOT NULL,
                bucket TEXT NOT NULL, body TEXT NOT NULL)""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS transactions_time ON transactions(created DESC)"
            )

    def add(self, item, bucket):
        with self.connection() as db:
            result = self.query(
                db,
                """INSERT INTO transactions(id, created, status, bucket, body)
                 VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                (item["id"], item["created"], item["status"], bucket, json.dumps(item)),
            )
            if not result.rowcount:
                raise Conflict("Duplicate ID")
        return item

    def get(self, key):
        with self.connection() as db:
            row = self.query(db, "SELECT body FROM transactions WHERE id=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, status=None, limit=100, offset=0):
        sql = "SELECT body FROM transactions"
        params = []
        if status:
            sql += " WHERE status=?"
            params.append(status)
        with self.connection() as db:
            rows = self.query(
                db,
                sql + " ORDER BY created DESC, id DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def summarize(self):
        with self.connection() as db:
            rows = db.execute(
                "SELECT status, bucket, COUNT(*) FROM transactions GROUP BY status, bucket ORDER BY status, bucket"
            ).fetchall()
        return [{"status": s, "bucket": b, "count": n} for s, b, n in rows]

    def transition(self, key, expected, changes):
        item = self.get(key)
        if not item:
            raise KeyError(key)
        item.update(changes)
        with self.connection() as db:
            result = self.query(
                db,
                "UPDATE transactions SET status=?, body=? WHERE id=? AND status=?",
                (item["status"], json.dumps(item), key, expected),
            )
            if not result.rowcount:
                raise Conflict("Record is no longer awaiting review")
        return item
