"""What the page reads: the queue (its socket), its database (read only) and the job folders. Nothing here writes."""
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import importlib

from .. import features
from ..policy import TERMINAL

ACTIVE = ("starting", "running", "stopping")
UNFINISHED = "('queued','starting','running','stopping')"
JOB_ID = re.compile(r"[0-9a-f]{32}")
LOG_MOST = 256 * 1024
LOOK_BACK = 8192                 # a piece of a log is masked with so much of what stands before it
BUSY = 15.0                      # so long may the queue be too busy to answer before the page says so
REPORT_MOST = 64 * 1024 ** 2     # a report or receipts file larger than this is not summed up for the page
LIST_MOST, STRING_MOST, TEXT_MOST = 2000, 4000, 200_000  # a result sent to the page does not grow without limit
SECRET_FLAG = re.compile(r"--(?:api[-_]key|hf[-_]token|token|password)")
SECRET = re.compile(r"(--(?:api[-_]key|hf[-_]token|token|password)(?:=|\s+)|\b[A-Za-z0-9_]*_(?:TOKEN|KEY|SECRET|PASSWORD)=)"
                    r"(\"[^\"]*(?:\"|\Z)|'[^']*(?:'|\Z)|[^\s\"']+)")  # a quote still open at the end hides all that follows


def mask(text):
    """Best effort: keys and passwords in commands and logs are not shown."""
    return SECRET.sub(r"\1***", text)


def mask_from(text, start):
    """text[start:] masked, with what stands before it taken into account: a piece of a log may begin inside a password."""
    out = []
    for match in SECRET.finditer(text):
        first, last = match.span(2)
        if last > start:
            out += [text[start:first], "***"]
            start = last
    return "".join(out) + text[start:]


def tidy(value):
    """A feature's report as the page gets it: secrets masked in every string (a duel holds both commands), and lists too
    long to draw left out, with their length."""
    if isinstance(value, str):
        value = mask(value)
        return value if len(value) <= STRING_MOST else value[:STRING_MOST] + " ..."
    if isinstance(value, (list, tuple)):
        out, secret = [], False
        for item in value:
            out.append("***" if secret and isinstance(item, str) else tidy(item))
            secret = isinstance(item, str) and bool(SECRET_FLAG.fullmatch(item))
        return out
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if isinstance(item, (list, dict)) and len(item) > LIST_MOST:
                out[f"{key}_total"] = len(item)
            else:
                out[key] = tidy(item)
        return out
    return value


def shorten(text):
    """A result in words, masked. Of a very long one the beginning and the end stay: the verdict is at one of them."""
    text = mask(text)
    if len(text) <= TEXT_MOST:
        return text
    return f"{text[:TEXT_MOST // 2]}\n[... {len(text) - TEXT_MOST} characters left out; noona report shows all ...]\n{text[-TEXT_MOST // 2:]}"


def shown_name(job):
    """A job that was given no name is called "job": then its program says more."""
    argv = job.get("argv") or []
    if job.get("name") != "job" or not argv:
        return job.get("name")
    script = next((word for word in argv[:8] if word.endswith((".py", ".sh"))), None)
    if not script and "-m" in argv[:4] and argv.index("-m") + 1 < len(argv):
        script = argv[argv.index("-m") + 1]
    return os.path.basename(script or argv[0]) or "job"


def queue_rpc(home, request, timeout=2.0):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        folder = os.open(home, os.O_RDONLY | os.O_DIRECTORY)
        try:  # through the folder's descriptor: a socket path longer than 107 bytes cannot be named directly
            client.connect(f"/proc/self/fd/{folder}/queue.sock")
        finally:
            os.close(folder)
        client.sendall(json.dumps(request).encode() + b"\n")
        with client.makefile("rb") as stream:
            response = json.loads(stream.readline())
    if not response["ok"]:
        raise ValueError(response["error"])
    return response["data"]


# (feature, the file it leaves in a job's folder)
FILES = [(name, f"{name}.json") for name in features.COMMANDS] + [
    (look, importlib.import_module(f"{features.__name__}.inside.noona_{look}").FILE) for look in features.LOOKS]


def fetch(uri, sql, args):
    with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=0.5)) as db:
        return db.execute(sql, args).fetchall()


class Data:
    def __init__(self, home):
        self.home = Path(home)
        self.lock = threading.Lock()
        self.status_at, self.status_value, self.status_error, self.status_good = -10.0, None, None, -1e9
        self.good = {}       # the last answer of each query, for when the database is busy
        self.reports = {}    # (job, feature) -> (what the file and job looked like, finding)
        self.folders = {}    # job -> (folder time, state, rows for /api/findings)
        self.named = 0, []   # (newest row seen, project names)
        self.blackbox_answer = None

    def status(self):
        """The queue's status, asked at most every 1.5 s however many look. None: it does not answer."""
        with self.lock:
            if time.monotonic() - self.status_at >= 1.5:
                try:
                    self.status_value, self.status_error = queue_rpc(self.home, dict(op="status")), None
                    self.status_good = time.monotonic()
                except (OSError, ValueError, KeyError) as exc:
                    gone = isinstance(exc, (FileNotFoundError, ConnectionError))
                    # while it is only busy, its last answer counts
                    if gone or time.monotonic() - self.status_good > BUSY:
                        self.status_value = None
                        self.status_error = "the queue is not running" if gone else f"the queue does not answer: {exc}"
                self.status_at = time.monotonic()
            return self.status_value

    def select(self, sql, args=()):
        """Rows of the database, which is opened read only and for this one question, so the queue is never in its way."""
        path = self.home / "queue.sqlite3"
        if not path.exists():
            return []
        uri = path.resolve().as_uri() + "?mode=ro"
        try:
            try:
                rows = fetch(uri, sql, args)
            except sqlite3.OperationalError:
                # A cleanly closed WAL database in a folder we may not write to opens only as "immutable". Without a
                # -wal file nobody is writing it.
                if path.with_name(path.name + "-wal").exists():
                    raise
                rows = fetch(uri + "&immutable=1", sql, args)
        except sqlite3.Error:
            return self.good.get((sql, args), [])
        if len(self.good) > 64:
            self.good.clear()
        self.good[sql, args] = rows
        return rows

    def projects(self):
        """All project names in the order they first appeared. The queue never removes a job, so only rows added since the
        last look are read."""
        newest = self.select("SELECT max(rowid) FROM jobs")
        newest = newest[0][0] or 0 if newest else 0
        last, names = self.named
        if newest != last:
            if newest < last:  # another database than before
                last, names = 0, []
            rows = self.select("SELECT json_extract(data, '$.project') FROM jobs WHERE rowid > ? AND rowid <= ? ORDER BY rowid", (last, newest))
            names = list(dict.fromkeys([*names, *(row[0] for row in rows)]))
            self.named = newest, names
        return names

    def job(self, identifier):
        if not JOB_ID.fullmatch(identifier):
            return None
        rows = self.select("SELECT data FROM jobs WHERE id=?", (identifier,))
        return json.loads(rows[0][0]) if rows else None

    def folder(self, identifier):
        return self.home / "jobs" / identifier

    def found(self, identifier):
        try:
            there = set(os.listdir(self.folder(identifier)))
        except OSError:
            return []
        return [name for name, file in FILES if file in there]

    def public(self, job, stale=False):
        """A job as the page gets it. The environment (manifest.json) is never opened."""
        out = {key: job.get(key) for key in (
            "id", "name", "project", "owner", "session", "state", "reason", "cwd", "submitted", "started", "ended", "exit_code",
            "gb", "gpu_gb", "cpus", "isolation", "gpu_peak_gb", "max_seconds", "measurement_valid")}
        try:
            log_bytes = os.stat(self.folder(job["id"]) / "output.log").st_size
        except OSError:
            log_bytes = 0
        out.update(name=shown_name(job), command=mask(shlex.join(job.get("argv") or [])), gpu_share=job.get("gpu"), log_bytes=log_bytes,
                   gpu_now_gb=job.get("gpu_seen_gb") if job["state"] in ACTIVE else None,
                   interference=job.get("interference") or [], flags=job.get("flags") or [], found=self.found(job["id"]))
        if stale and job["state"] in ACTIVE:
            out["stale"] = True  # the database says it runs, but nobody is there to say so
        return out

    def queue_and_jobs(self):
        status = self.status()
        if status is None:
            rows = self.select(f"SELECT data FROM jobs WHERE json_extract(data, '$.state') IN {UNFINISHED} ORDER BY rowid")
            jobs = [json.loads(row[0]) for row in rows]
            queue = dict(running=False, error=self.status_error, paused=False, safe_mode=None, warnings=[], capacity=None,
                         reserved=None, gpu_reserved_gb=None, gpu_usable_gb=None)
        else:
            jobs, safe = status["jobs"], status.get("safe_mode")
            queue = dict(running=True, error=status.get("error"), paused=bool(status.get("paused")),
                         safe_mode=safe and dict(since=safe.get("since"), reason=safe.get("reason")),
                         warnings=[w["warning"] for w in status.get("warnings") or []], capacity=status.get("capacity"),
                         reserved=status.get("reserved"),
                         gpu_reserved_gb=round(sum(j.get("gpu_gb") or 0 for j in jobs if j["state"] in ACTIVE), 2),
                         gpu_usable_gb=status.get("gpu_usable_gb"))
        return queue, [self.public(job, stale=status is None) for job in jobs]

    def history_jobs(self, start):
        rows = self.select(f"SELECT data FROM jobs WHERE json_extract(data, '$.state') IN {UNFINISHED} "
                           "OR json_extract(data, '$.ended') >= ? ORDER BY rowid DESC LIMIT 500", (start,))
        keys = ("id", "name", "project", "state", "submitted", "started", "ended", "isolation", "gpu_gb", "reason", "exit_code")
        return [dict({key: job.get(key) for key in keys}, name=shown_name(job), gpu_share=job.get("gpu"), found=self.found(job["id"]))
                for job in (json.loads(row[0]) for row in reversed(rows))]

    def last_finished(self):
        """Changes whenever a job ends, also one so short that the page never saw it run."""
        rows = self.select(f"SELECT count(*), max(json_extract(data, '$.ended')) FROM jobs WHERE json_extract(data, '$.state') NOT IN {UNFINISHED}", ())
        return list(rows[0]) if rows else None

    def jobs(self, before=None, limit=50):
        limit = min(200, max(1, limit))
        rows = self.select(f"SELECT rowid, data FROM jobs WHERE json_extract(data, '$.state') NOT IN {UNFINISHED} "
                           "AND rowid < ? ORDER BY rowid DESC LIMIT ?", (before or 2 ** 62, limit))
        counts = self.select("SELECT json_extract(data, '$.state'), count(*) FROM jobs GROUP BY 1")
        return dict(jobs=[self.public(json.loads(data)) for _, data in rows],
                    next=rows[-1][0] if len(rows) == limit else None, counts=dict(counts))

    def finding(self, job, name):
        """What one feature left in this job, or None. A broken or huge report must not break the page."""
        look = name in features.LOOKS
        module = importlib.import_module(f"{features.__name__}.inside.noona_{name}") if look else None
        path = self.folder(job["id"]) / (module.FILE if look else f"{name}.json")
        try:
            info = path.stat()
        except OSError:
            return None
        looked = (info.st_mtime_ns, info.st_size, job["state"], job.get("measurement_valid"))
        cached = self.reports.get((job["id"], name))
        if cached and cached[0] == looked:
            return cached[1]
        try:
            if info.st_size > REPORT_MOST:
                raise ValueError(f"too large to sum up here; noona report {job['id'][:12]} does it")
            if look:
                data = module.read(path)
                code = module.status(data) if job["state"] in TERMINAL else features.RUNNING
                found = dict(feature=name, exit_code=code, text=shorten("\n".join(module.tell(data))), data=tidy(data))
            else:
                report = features.result(self.home, name, job)
                found = dict(feature=name, exit_code=report["exit_code"], text=shorten(report["text"]),
                             data=tidy({key: value for key, value in report.items() if key != "text"}))
        except Exception as exc:  # the file may be half written
            found = dict(feature=name, exit_code=None, data=None,
                         text=shorten(f"This result cannot be read: {type(exc).__name__}: {exc}"))
        if len(self.reports) > 200:
            self.reports.clear()
        self.reports[job["id"], name] = looked, found
        return found

    def detail(self, identifier):
        job = self.job(identifier)
        if job is None:
            return None
        found = [self.finding(job, name) for name in self.found(identifier)]
        out = self.public(job, stale=job["state"] in ACTIVE and self.status() is None)
        return dict(out, findings=[x for x in found if x], left_running=job.get("left_running"), after=job.get("after") or [])

    def findings(self):
        """Every result of every job, newest first. A job's folder is read again only when it has changed."""
        jobs = self.select("SELECT id, json_extract(data, '$.state'), json_extract(data, '$.ended') FROM jobs")
        out = []
        for identifier, state, ended in jobs:
            try:
                changed = os.stat(self.folder(identifier)).st_mtime_ns
            except OSError:
                continue
            cached = self.folders.get(identifier)
            if not cached or cached[:2] != (changed, state):
                names, rows = self.found(identifier), []
                job = self.job(identifier) if names else None
                for name in names if job else ():
                    found = self.finding(job, name)
                    if found:
                        rows.append(dict(job=identifier, name=shown_name(job), feature=name, ended=ended,
                                         exit_code=found["exit_code"], headline=headline(found["text"])))
                cached = self.folders[identifier] = (changed, state, rows)
            out += cached[2]
        return dict(findings=sorted(out, key=lambda row: -(row["ended"] or 1e12))[:500])

    def log(self, identifier, start=None, tail=None):
        if self.job(identifier) is None:
            return None
        try:
            fd = os.open(self.folder(identifier) / "output.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return dict(text="", to=0, size=0, **{"from": 0})
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return dict(text="", to=0, size=0, **{"from": 0})
            size = info.st_size
            if start is None:
                start = size - min(LOG_MOST, max(0, 65536 if tail is None else tail))
            start = min(size, max(0, start))
            stream.seek(start)
            chunk = stream.read(LOG_MOST)
            stream.seek(max(0, start - LOOK_BACK))
            before = stream.read(start - max(0, start - LOOK_BACK))
        skip = 0
        while start and skip < len(chunk) and chunk[skip] & 0xC0 == 0x80:  # not in the middle of a character
            skip += 1
        before, chunk, start = before + chunk[:skip], chunk[skip:], start + skip
        for back in range(1, min(4, len(chunk)) + 1):  # keep an unfinished last character for the next call
            byte = chunk[-back]
            if byte & 0xC0 != 0x80:
                if byte >= 0xC0 and back < (2 if byte < 0xE0 else 3 if byte < 0xF0 else 4):
                    chunk = chunk[:-back]
                break
        before = before.decode("utf-8", "replace")
        return dict(text=mask_from(before + chunk.decode("utf-8", "replace"), len(before)), to=start + len(chunk), size=size, **{"from": start})

    def blackbox(self):
        """What happened before the machine went down, asked once, when somebody first looks."""
        with self.lock:
            if self.blackbox_answer is None:
                self.blackbox_answer = dict(present=(self.home / "blackbox.ring").exists(), text=None)
                if self.blackbox_answer["present"]:
                    try:
                        done = subprocess.run([sys.executable, str(features.ENTRY), "--home", str(self.home), "blackbox",
                                               "--last-boot"], capture_output=True, text=True, timeout=30)
                        self.blackbox_answer["text"] = mask((done.stdout or done.stderr)[-LOG_MOST:])
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        self.blackbox_answer["text"] = f"the black box could not be read: {exc}"
            return self.blackbox_answer


def headline(text):
    """The line that says the result, in one sentence: features write it in capitals, the eyetest marks problems with !! and waste with $."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    kinds = [found[1] for found in (re.match(r"- ([^:]{1,60}): ", line) for line in lines) if found]
    if kinds and re.match(r"FOUND in .+: \d+ things? the job", lines[0]):  # noona check
        return f"{lines[0].rsplit(': ', 1)[0]}: {', '.join(kinds)}"[:240]
    limited = [re.match(r"(\S+) .*?([\d.]+) -> ([\d.]+) s$", line) for line in lines]
    if lines[0].startswith("tenant ") and any(limited):  # noona jam --limit: a table
        return ("With this limit a mean answer takes " + ", ".join(f"{m[1]} {float(m[2]):.0f} -> {float(m[3]):.0f} s" for m in limited if m))[:240]
    guilty = next((line for line in lines if line.startswith("the sentence: ")), None)
    if guilty and any(line.startswith("THE CAUSE: ") for line in lines):  # noona why
        return f"THE CAUSE: “{guilty.removeprefix('the sentence: ')}”"[:240]
    for pattern in (r"!!", r"NO REPAIR", r"\$ ", r"(\S+ ){0,3}[A-Z]{3,}\b", r"ok "):
        line = next((line for line in lines if re.match(pattern, line)), None)
        if line:
            return re.sub(r", in /\S+$", "", line)[:240]
    return lines[0][:240]
