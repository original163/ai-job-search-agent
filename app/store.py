"""A local approval ledger. Nothing is written before explicit approval."""
import json
import os
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone

class Tracker:
    def __init__(self, path=None, dsn=None):
        self.dsn = dsn if dsn is not None else os.getenv("DATABASE_URL", "")
        self.path = str(path or Path("data") / "tracker.db")
        if not self.dsn:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS applications (
                fingerprint TEXT PRIMARY KEY, title TEXT NOT NULL, url TEXT NOT NULL,
                draft TEXT NOT NULL, payload TEXT NOT NULL, approved_at TEXT NOT NULL
            )""")

    @contextmanager
    def connect(self):
        if self.dsn:
            import psycopg
            con=psycopg.connect(self.dsn)
        else:
            con=sqlite3.connect(self.path, timeout=10)
        try:
            with con:
                yield con
        finally:
            con.close()

    def exists(self, fp):
        placeholder = "%s" if self.dsn else "?"
        with self.connect() as con:
            return con.execute("SELECT 1 FROM applications WHERE fingerprint=" + placeholder, (fp,)).fetchone() is not None

    def save(self, data):
        vals = (data["fingerprint"], data["vacancy"]["title"], data["vacancy"]["url"], data["draft"],
                json.dumps(data, ensure_ascii=False), datetime.now(timezone.utc).isoformat())
        p = "%s" if self.dsn else "?"
        with self.connect() as con:
            cur = con.execute("INSERT INTO applications VALUES (" + ",".join([p]*6) + ") ON CONFLICT(fingerprint) DO NOTHING", vals)
            return cur.rowcount == 1

    def list(self):
        with self.connect() as con:
            rows = con.execute("SELECT fingerprint,title,url,draft,approved_at FROM applications ORDER BY approved_at DESC LIMIT 100").fetchall()
        return [dict(zip(("fingerprint","title","url","draft","approved_at"), row)) for row in rows]
