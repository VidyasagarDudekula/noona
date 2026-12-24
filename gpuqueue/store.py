import json
import sqlite3
import time
import uuid
from pathlib import Path
from .policy import TERMINAL


class Store:
    """Called under the daemon lock; SQLite commits state and its event together."""
    def __init__(self, home):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(self.home / "queue.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL, owner TEXT NOT NULL, session TEXT NOT NULL, data TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS keys (key TEXT PRIMARY KEY, job_id TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ''')
        self.db.executescript("""
          CREATE INDEX IF NOT EXISTS job_state ON jobs(json_extract(data, '$.state'));
          CREATE INDEX IF NOT EXISTS job_workload ON jobs(json_extract(data, '$.workload_key'));
          CREATE INDEX IF NOT EXISTS event_owner ON events(owner, seq);
          CREATE INDEX IF NOT EXISTS event_session ON events(session, seq);
          CREATE INDEX IF NOT EXISTS event_job ON events(job_id, seq);
          CREATE INDEX IF NOT EXISTS event_project ON events(json_extract(data, '$.project'), seq);
        """)
        self.db.commit()

    def all(self):
        return [json.loads(row[0]) for row in self.db.execute("SELECT data FROM jobs ORDER BY rowid")]

    def unfinished(self):
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT data FROM jobs WHERE json_extract(data, '$.state') IN ('queued','starting','running','stopping') ORDER BY rowid")]

    def history(self, limit=20):
        rows = self.db.execute(
            "SELECT data FROM jobs WHERE json_extract(data, '$.state') NOT IN ('queued','starting','running','stopping') ORDER BY rowid DESC LIMIT ?",
            (min(1000, max(1, int(limit))),)).fetchall()
        return [json.loads(row[0]) for row in reversed(rows)]

    def get(self, identifier):
        exact = self.db.execute("SELECT data FROM jobs WHERE id=?", (identifier,)).fetchone()
        if exact:
            return json.loads(exact[0])
        matches = [j for j in self.all() if j["id"].startswith(identifier) or j["name"] == identifier]
        if len(matches) != 1:
            raise ValueError("job not found or ambiguous; use its immutable ID")
        return matches[0]

    def leftovers_pending(self):
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT data FROM jobs WHERE json_extract(data, '$.leftover_pending') ORDER BY rowid DESC LIMIT 1000")]

    def past_gpu_peaks(self, workload_key, limit=20):
        """The highest GPU memory seen in each of the last successful runs of the same command in the same folder."""
        return [row[0] for row in self.db.execute(
            "SELECT json_extract(data, '$.gpu_peak_gb') FROM jobs WHERE json_extract(data, '$.workload_key')=? AND "
            "json_extract(data, '$.state')='succeeded' AND json_extract(data, '$.gpu_peak_gb')>0 ORDER BY rowid DESC LIMIT ?",
            (workload_key, limit))]

    def keyed(self, key):
        row = self.db.execute("SELECT job_id FROM keys WHERE key=?", (key,)).fetchone() if key else None
        return self.get(row[0]) if row else None

    def insert(self, spec, key=None, identifier=None):
        job = dict(spec, id=identifier or uuid.uuid4().hex, state="queued", submitted=time.time(),
                   started=None, ended=None, exit_code=None, reason="queued",
                   # None: a shared job may have had company, so its timings were never protected
                   measurement_valid=None if spec.get("isolation") == "shared" else True, interference=[])
        with self.db:
            self.db.execute("INSERT INTO jobs VALUES (?,?)", (job["id"], json.dumps(job)))
            if key:
                self.db.execute("INSERT INTO keys VALUES (?,?)", (key, job["id"]))
            self._event(job, "queued")
        return job

    def _event(self, job, kind):
        event = {k: job.get(k) for k in ("id", "name", "project", "owner", "session", "state",
                                        "exit_code", "reason", "measurement_valid")}
        event.update(kind=kind, time=time.time(), terminal=job["state"] in TERMINAL)
        if job.get("cancelled_by"):  # N5: who asked for the cancel, on its events
            event["cancelled_by"] = job["cancelled_by"]
        self.db.execute("INSERT INTO events(job_id,owner,session,data) VALUES (?,?,?,?)",
                        (job["id"], job["owner"], job["session"], json.dumps(event)))

    def update(self, job, kind=None, **changes):
        job.update(changes)
        with self.db:
            self.db.execute("UPDATE jobs SET data=? WHERE id=?", (json.dumps(job), job["id"]))
            if kind:
                self._event(job, kind)
        return job

    def events(self, after=0, owner=None, session=None, job_id=None, project=None):
        sql, args = "SELECT seq,data FROM events WHERE seq>?", [after]
        for column, value in (("owner", owner), ("session", session), ("job_id", job_id)):
            if value is not None:
                sql += f" AND {column}=?"
                args.append(value)
        if project is not None:
            sql += " AND json_extract(data, '$.project')=?"
            args.append(project)
        sql += " ORDER BY seq LIMIT 256"
        return [dict(json.loads(data), seq=seq) for seq, data in self.db.execute(sql, args)]

    def meta(self, key, value=None):
        if value is not None:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
