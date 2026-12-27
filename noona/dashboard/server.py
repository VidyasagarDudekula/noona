"""The web server: GET only, a handful of JSON answers and the static page.

Who may look without the key: this account (or root) on this machine, asking for localhost. Everybody else needs the key,
and so does whatever says that it comes through a proxy. A proxy that runs as us and says nothing looks like us, so with
--public, which is meant to be reached from outside, there is no way in without the key at all."""
import hashlib
import hmac
import http.server
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit

from .. import __version__
from ..backend import parse_cpus
from .sampler import DAY

WEB = Path(__file__).resolve().parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".json": "application/json", ".png": "image/png", ".ico": "image/x-icon",
         ".woff2": "font/woff2"}
STATIC = re.compile(r"/([A-Za-z0-9_-][A-Za-z0-9_.-]*/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*")
HEADERS = (("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"),
           ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"), ("X-Frame-Options", "DENY"))
NO_KEY = ("<!doctype html><meta charset=utf-8><title>Noona</title><h1>This page needs its key.</h1>"
          "<p>On the server, run <code>noona dashboard</code> and open the address it prints. "
          "Behind a proxy or tunnel, add <code>?key=...</code> from <code>noona dashboard --public</code>.</p>")
MOST_CONNECTIONS = 32
PROXY_HEADERS = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Real-IP", "Via", "Cf-Connecting-Ip")


def address(hexed):
    """An address of /proc/net/tcp{,6}: 32 bit words in the machine's byte order (little endian everywhere we run)."""
    host, port = hexed.split(":")
    raw = b"".join(bytes.fromhex(host[i:i + 8])[::-1] for i in range(0, len(host), 8))
    ip = ipaddress.ip_address(raw)
    return str(getattr(ip, "ipv4_mapped", None) or ip), int(port, 16)


def plain(sockaddr):
    ip = ipaddress.ip_address(sockaddr[0].split("%")[0])
    return str(getattr(ip, "ipv4_mapped", None) or ip), sockaddr[1]


def peer_uid(client, server):
    """Which account made this connection from this machine, or None if the kernel's tables do not say."""
    client, server = plain(client), plain(server)
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as stream:
                next(stream)
                for line in stream:
                    cells = line.split()
                    if address(cells[1]) == client and address(cells[2]) == server:
                        return int(cells[7])
        except (OSError, ValueError, IndexError, StopIteration):
            continue
    return None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "noona", ""
    timeout = 30
    uid = False  # not looked up yet on this connection

    def log_message(self, *args):
        pass

    def send(self, status, body=b"", kind="application/json", headers=(), cache="no-store", etag=False):
        if etag:
            tag = '"' + hashlib.sha1(body).hexdigest()[:20] + '"'
            headers = (*headers, ("ETag", tag))
            if self.headers.get("If-None-Match") == tag:
                status, body = 304, b""
        self.send_response(status)
        for name, value in (*HEADERS, ("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", cache), *headers):
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def reply(self, value, status=200, etag=False):
        self.send(status, json.dumps(value, separators=(",", ":")).encode(), etag=etag)

    def refuse(self):
        self.close_connection = True  # its body is not read
        self.send(405, headers=(("Allow", "GET, HEAD"),))

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = refuse

    def local(self):
        """Same machine, same account (or root), asking for localhost. A foreign Host is DNS rebinding or a proxy, and a
        proxy that runs as us and rewrites Host still says so in its headers."""
        if self.server.app.public or any(name in self.headers for name in PROXY_HEADERS):
            return False
        host = (self.headers.get("Host") or "").lower()
        host = host.split("]")[0] + "]" if host.startswith("[") else host.split(":")[0]
        if host not in ("localhost", "127.0.0.1", "[::1]") or not ipaddress.ip_address(plain(self.client_address)[0]).is_loopback:
            return False
        if self.uid is False:
            self.uid = self.server.app.peer_uid(self.client_address, self.connection.getsockname())
        return self.uid is not None and self.uid in (os.getuid(), 0)

    def has_key(self, given):
        key = self.server.app.key
        return bool(key and given) and hmac.compare_digest(key.encode(), given.encode("utf-8", "replace"))

    def do_GET(self):
        try:
            self.route()
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            print(f"{self.path}: {type(exc).__name__}: {exc}", flush=True)
            self.close_connection = True
            self.reply(dict(error=f"{type(exc).__name__}: {exc}"), 500)

    do_HEAD = do_GET

    def route(self):
        app, url = self.server.app, urlsplit(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        cookie = f"noona_key_{app.port}"
        sent = dict(part.strip().split("=", 1) for part in (self.headers.get("Cookie") or "").split(";") if "=" in part)
        if "key" in query and self.has_key(query["key"]):
            # the key leaves the address bar; "./" and not "/" so that it also works below a proxy's path
            self.send(302, headers=(("Location", "./" if url.path == "/" else url.path.rsplit("/", 1)[1] or "./"),
                                    ("Set-Cookie", f"{cookie}={app.key}; Path=/; HttpOnly; SameSite=Lax; Max-Age=31536000")))
            return
        if not (self.has_key(sent.get(cookie)) or self.local()):
            self.send(403, NO_KEY.encode(), TYPES[".html"])
            return
        if url.path.startswith("/api/"):
            if (self.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site":
                self.reply(dict(error="not for other sites"), 403)
                return
            self.api(url.path[5:], query)
        else:
            self.static(url.path)

    def static(self, path):
        path = "/index.html" if path == "/" else path
        file = (WEB / path[1:]).resolve()
        if not STATIC.fullmatch(path) or not file.is_relative_to(WEB) or not file.is_file():
            self.send(404, b"not found", "text/plain")
            return
        self.send(200, file.read_bytes(), TYPES.get(file.suffix, "application/octet-stream"), cache="no-cache", etag=True)

    def api(self, path, query):
        app, data = self.server.app, self.server.app.data
        name, _, rest = path.partition("/")

        def whole(key, default=None):
            try:
                return int(float(query[key]))
            except (KeyError, ValueError, OverflowError):
                return default

        if path == "now":
            app.sampler.touch()
            self.reply(app.now())
        elif path == "history":
            app.sampler.touch()
            seconds = whole("seconds", 3600)
            answer = app.sampler.history.answer(seconds, whole("points", 600), whole("since"))
            answer["jobs"] = data.history_jobs(answer["now"] - min(DAY, max(60, seconds)))
            self.reply(answer)
        elif path == "jobs":
            self.reply(data.jobs(whole("before"), whole("limit", 50)), etag=True)
        elif path == "findings":
            self.reply(data.findings(), etag=True)
        elif path == "blackbox":
            self.reply(data.blackbox())
        elif name in ("job", "log") and rest:
            answer = data.detail(rest) if name == "job" else data.log(rest, whole("from"), whole("tail"))
            if answer is None:
                self.reply(dict(error="no such job"), 404)
            else:
                if name == "job":
                    answer["card"] = app.card(answer)
                self.reply(answer)
        else:
            self.reply(dict(error="no such thing"), 404)


class Listener(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, family, address, app):
        self.address_family, self.app = family, app
        super().__init__(address, Handler)

    def server_bind(self):
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        http.server.socketserver.TCPServer.server_bind(self)  # without HTTPServer's slow name lookup

    def process_request(self, request, client):
        if not self.app.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client)

    def process_request_thread(self, request, client):
        try:
            super().process_request_thread(request, client)
        finally:
            self.app.slots.release()

    def handle_error(self, request, client):
        pass


def listen(app, public, ports):
    """Both addresses of "localhost" (or all, if public) on the first free port of the list."""
    pairs = ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")) if public else \
            ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))
    for port in ports:
        made = []
        try:
            for family, host in pairs:
                try:
                    made.append(Listener(family, (host, port), app))
                    port = made[0].server_address[1]
                except OSError as exc:
                    if family == socket.AF_INET or exc.errno == 98:  # taken; a machine without IPv6 is all right
                        raise
            return made, port
        except OSError:
            for server in made:
                server.server_close()
    raise OSError(f"no free port: tried {', '.join(map(str, ports[:5]))}")


class App:
    def __init__(self, data, sampler, key, peer=peer_uid):
        self.data, self.sampler, self.key, self.peer_uid = data, sampler, key, peer
        self.port, self.servers, self.public = None, [], False
        self.slots = threading.BoundedSemaphore(MOST_CONNECTIONS)

    def start(self, public, ports):
        self.public = public
        self.servers, self.port = listen(self, public, ports)
        self.sampler.start()
        for server in self.servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        return self.port

    def close(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        self.sampler.stop()

    def now(self):
        sampler = self.sampler
        queue, jobs = self.data.queue_and_jobs()
        gpus = [dict(gpu) for gpu in sampler.gpus]
        processes, known = self.processes(gpus)
        for gpu in gpus:
            mine = processes.get(gpu["uuid"], [])
            listed = sum(p["mem_gb"] or 0 for p in mine)
            used = gpu["mem_used_gb"]
            gpu["processes"] = mine
            gpu["unlisted_gb"] = round(max(0.0, used - listed), 2) if used is not None and known else None
            gpu.pop("driver", None)
        return dict(time=time.time(), host=sampler.host.value, gpu_error=sampler.error,
                    driver=sampler.gpus[0]["driver"] if sampler.gpus else None,
                    shared_memory=bool(gpus) and all(g["mem_total_gb"] is None for g in gpus),
                    gpus=gpus, queue=queue, jobs=jobs, projects=self.data.projects(), finished=self.data.last_finished(),
                    version=__version__)

    def processes(self, gpus):
        """{GPU uuid: processes} and whether anybody could say. The queue's own samples know pid, job and memory."""
        telemetry = (self.data.status() or {}).get("telemetry") or {}
        out = {}
        if telemetry.get("gpu_pids") is not None:
            held = telemetry.get("gpu_pid_gb") or {}
            for pid, group in telemetry["gpu_pids"].items():
                job = re.search(r"noona-job-([0-9a-f]{32})\.service", group)
                try:
                    name = Path(f"/proc/{int(pid)}/comm").read_text().strip()
                except (OSError, ValueError):
                    name = None
                out.setdefault(telemetry.get("gpu_uuid"), []).append(
                    dict(pid=int(pid), name=name, mem_gb=None if held.get(pid) is None else round(held[pid], 2), job=job and job[1]))
            return out, True
        for process in self.sampler.processes or []:
            out.setdefault(process["uuid"], []).append(dict(
                pid=process["pid"], name=process["name"], job=None,
                mem_gb=None if process["gb"] is None else round(process["gb"], 2)))
        return out, self.sampler.processes is not None

    def card(self, job):
        """What the card did while this job ran, as far as the history still has it. The queue's jobs use GPU 0."""
        if not job.get("gpu_share") or not job.get("started"):
            return None
        start, end = job["started"], job.get("ended") or time.time()
        history = self.sampler.history
        fine = bool(history.fine) and history.fine[0][0] <= start
        rows = [row for row in history.rows(start, fine) if row[0] <= end + 1 and row[3]]
        if not rows:
            return None
        seconds = [min(15.0, row[0] - before[0]) for before, row in zip(rows, rows[1:])]
        seconds = [seconds[0] if seconds else min(end - start, 2.0), *seconds]
        values = [row[3][0] for row in rows]

        def average(k):
            known = [(v[k], s) for v, s in zip(values, seconds) if v[k] is not None]
            total = sum(s for _, s in known)
            return round(sum(x * s for x, s in known) / total, 1) if total else None

        recorded = sum(seconds)
        power = average(3)
        held = {code: round(sum(s for v, s in zip(values, seconds) if v[7] is not None and v[7] >> bit & 1) / recorded, 3)
                for bit, code in enumerate(("idle", "power", "thermal", "hardware", "app_clocks", "sync", "other"))}
        others = self.data.select(
            "SELECT count(*) FROM jobs WHERE id != ? AND json_extract(data, '$.gpu') > 0 AND json_extract(data, '$.started') < ? "
            "AND coalesce(json_extract(data, '$.ended'), ?) > ?", (job["id"], end, end + 1, start))
        return dict(covered=round(min(1.0, recorded / max(1.0, end - start)), 2), util=average(0), power_w=power,
                    energy_wh=None if power is None else round(power * recorded / 3600, 2),
                    temp_max=max((v[4] for v in values if v[4] is not None), default=None),
                    held={code: share for code, share in held.items() if share}, others=others[0][0] if others else 0)


def be_gentle(data):
    """The page yields to the work: nice 10, and off the CPU that the queue keeps jobs off (the watchdog's)."""
    os.nice(max(0, 10 - os.nice(0)))
    cpus = (data.status() or {}).get("job_cpu_affinity")
    if cpus:
        try:
            os.sched_setaffinity(0, parse_cpus(cpus))
        except (OSError, ValueError):
            pass
