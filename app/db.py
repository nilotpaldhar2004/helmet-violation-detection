"""SQLite storage for runs and violation events with per-session isolation and TTL cleanup."""
import os, sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = os.getenv("DB_PATH", str(ROOT / "data" / "events.db"))
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT DEFAULT 'default',
  created_at TEXT DEFAULT (datetime('now')),
  source TEXT, filename TEXT, conf REAL, frames INTEGER, fps REAL, processing_ms REAL,
  riders INTEGER, violations INTEGER, compliant INTEGER, compliance_rate REAL, output_file TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
  session_id TEXT DEFAULT 'default',
  created_at TEXT DEFAULT (datetime('now')),
  event_type TEXT, track_id INTEGER, class_name TEXT, confidence REAL,
  frame INTEGER, t_sec REAL, snapshot TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""


def conn():
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init():
    with closing(conn()) as c:
        c.executescript(SCHEMA)
        # Safe migration in case an older events.db already exists on disk
        for table in ("runs", "events"):
            cols = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
            if "session_id" not in cols:
                c.execute(f"ALTER TABLE {table} ADD COLUMN session_id TEXT DEFAULT 'default'")
        c.commit()


def save_run(source, filename, conf, frames, fps, ms, riders, violations, compliant, output_file, events=(), session_id="default"):
    rate = round(compliant / riders, 3) if riders else None
    with closing(conn()) as c:
        cur = c.execute(
            "INSERT INTO runs(session_id,source,filename,conf,frames,fps,processing_ms,riders,violations,compliant,compliance_rate,output_file)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (session_id, source, filename, conf, frames, fps, ms, riders, violations, compliant, rate, output_file))
        run_id = cur.lastrowid
        c.executemany(
            "INSERT INTO events(run_id,session_id,event_type,track_id,class_name,confidence,frame,t_sec,snapshot) VALUES(?,?,?,?,?,?,?,?,?)",
            [(run_id, session_id, e.get("event_type", "no_helmet_violation"), e.get("track_id"), e.get("class", "no_helmet"),
              e.get("confidence"), e.get("frame"), e.get("t_sec"), e.get("snapshot")) for e in events])
        c.commit()
    return run_id


def list_runs(limit=50, session_id="default"):
    with closing(conn()) as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM runs WHERE session_id=? ORDER BY id DESC LIMIT ?", (session_id, limit))]


def list_events(run_id=None, limit=100, session_id="default"):
    q, args = "SELECT * FROM events WHERE session_id=?", [session_id]
    if run_id is not None:
        q += " AND run_id=?"; args.append(run_id)
    q += " ORDER BY id DESC LIMIT ?"; args.append(limit)
    with closing(conn()) as c:
        return [dict(r) for r in c.execute(q, args)]


def stats(session_id="default"):
    with closing(conn()) as c:
        t = c.execute(
            "SELECT COUNT(*) AS runs, COALESCE(SUM(violations),0) AS violations, "
            "COALESCE(SUM(riders),0) AS riders, COALESCE(SUM(compliant),0) AS compliant "
            "FROM runs WHERE session_id=?", (session_id,)).fetchone()
        by_source = [dict(r) for r in c.execute(
            "SELECT source, COUNT(*) AS runs, SUM(violations) AS violations FROM runs WHERE session_id=? GROUP BY source",
            (session_id,))]
    rate = round(t["compliant"] / t["riders"], 3) if t["riders"] else None
    return {"runs": t["runs"], "violations": t["violations"], "riders": t["riders"],
            "compliance_rate": rate, "by_source": by_source}


def clear(session_id="default"):
    with closing(conn()) as c:
        files = [r[0] for r in c.execute(
            "SELECT output_file FROM runs WHERE session_id=? AND output_file IS NOT NULL", (session_id,))]
        files += [r[0] for r in c.execute(
            "SELECT snapshot FROM events WHERE session_id=? AND snapshot IS NOT NULL", (session_id,))]
        c.execute("DELETE FROM events WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM runs WHERE session_id=?", (session_id,))
        c.commit()
    return files


def cleanup_expired(minutes=20):
    modifier = f"-{int(minutes)} minutes"
    with closing(conn()) as c:
        files = [r[0] for r in c.execute(
            "SELECT output_file FROM runs WHERE created_at < datetime('now', ?) AND output_file IS NOT NULL",
            (modifier,))]
        files += [r[0] for r in c.execute(
            "SELECT snapshot FROM events WHERE created_at < datetime('now', ?) AND snapshot IS NOT NULL",
            (modifier,))]
        c.execute("DELETE FROM events WHERE created_at < datetime('now', ?)", (modifier,))
        c.execute("DELETE FROM runs WHERE created_at < datetime('now', ?)", (modifier,))
        c.commit()
    return files
