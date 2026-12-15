import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socketserver
import threading
import time

from .backend import GIB, Systemd, Telemetry, atomic_json
from .policy import ACTIVE, DEFAULTS, TERMINAL, choose, memory_fits, validate
from .store import Store


class Scheduler:
    def __init__(self, home):
        self.home = Path(home)
        self.store = Store(home)
        self.backend = Systemd(home)
        self.telemetry = Telemetry()
        self.condition = threading.Condition(threading.RLock())
        self.config = dict(DEFAULTS)
        path = self.home / "config.json"
        if path.exists():
            supplied = json.loads(path.read_text())
            if set(supplied) - set(DEFAULTS):
                raise ValueError("unknown configuration keys")
            self.config.update(supplied)
        for key, value in self.config.items():
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid configuration: {key}")
        if self.config["max_jobs"] < 1 or self.config["poll_seconds"] < 0.1:
            raise ValueError("max_jobs >= 1 and poll_seconds >= 0.1 required")
        if self.config["cleanup_seconds"] < 15:
            raise ValueError("cleanup_seconds must cover the 10 second systemd stop grace (minimum 15)")
        self.sample = self.telemetry.sample([])
        self.capacity = dict(gb=self.sample["total_gb"] - self.config["reserve_gb"],
                             cpus=self.sample["cpus"] - self.config["reserve_cpus"], gpu=100)
        if min(self.capacity.values()) <= 0:
            raise ValueError("host reserves leave no capacity")
        self.reserved = self.store.meta("reserved")
        self.paused = self.store.meta("paused") or False
        self.gpu_quiet_since = None
        self.host_quiet_since = None
        self.last_error = None
        self.last_monitor_mono = time.monotonic()
        self.legacy = []
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        for job in self.store.unfinished():
            if job["state"] in ACTIVE and job["isolation"] != "shared":
                self.taint(job, "scheduler monitoring interrupted")

    def taint(self, job, reason):
        if reason not in job["interference"]:
            self.store.update(job, "interference", measurement_valid=False,
                              interference=job["interference"] + [reason])

    def finish(self, job, state, code, reason, **details):
        self.store.update(job, "completed", state=state, exit_code=code,
                          reason=reason, ended=time.time(), **details)
        (self.home / "jobs" / job["id"] / "manifest.json").unlink(missing_ok=True)
        self.condition.notify_all()

    def reconcile(self):
        active = []
        for job in self.store.unfinished():
            if job["state"] not in ACTIVE:
                continue
            if job.get("boot") != self.boot:
                self.finish(job, "lost", 125, "host rebooted; job not replayed")
                continue
            info = self.backend.inspect(job)
            root = self.home / "jobs" / job["id"]
            result_path = root / "result.json"
            if job["state"] == "stopping":
                self.backend.stop(job)
                self.finish(job, "cancelled", 130, "cancelled by request")
                continue
            if result_path.exists():
                result = json.loads(result_path.read_text())
                peak = info.get("MemoryPeak", "0")
                self.backend.stop(job)
                code = result["exit_code"]
                self.finish(job, "succeeded" if code == 0 else "failed", code,
                            result.get("error") or "command exited",
                            peak_memory_gb=int(peak) / GIB if peak.isdigit() else None,
                            log_truncated=result.get("log_truncated", False))
                continue
            if info.get("LoadState") == "not-found" or info.get("ActiveState") in ("failed", "inactive"):
                reason = info.get("Result", "service missing")
                self.backend.stop(job)
                state = "lost" if info.get("LoadState") == "not-found" else "failed"
                self.finish(job, state, 124 if reason == "timeout" else 125,
                            f"service ended without receipt: {reason}; never automatically replayed")
                continue
            memory = info.get("MemoryCurrent", "0")
            job["memory_gb"] = int(memory) / GIB if memory.isdigit() else 0
            job["cgroup"] = info.get("ControlGroup", "")
            if job["state"] == "starting":
                self.store.update(job, "started", state="running", started=job.get("started") or time.time())
            active.append(job)
        return active

    def legacy_jobs(self):
        found = []
        for path in (Path.home() / ".gpuq" / "tickets").glob("*.json"):
            try:
                ticket = json.loads(path.read_text())
                for pid in (ticket.get("pid"), ticket.get("child")):
                    if not pid:
                        continue
                    try:
                        state = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[0]
                    except FileNotFoundError:
                        continue
                    if state != "Z":
                        found.append(dict(name=ticket.get("name"), pid=pid))
                        break
            except FileNotFoundError:
                continue
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                found.append(dict(name=path.name, error="unreadable legacy ticket"))
        return found

    def gate(self, job, active, now):
        if self.legacy:
            return "waiting for legacy queue to drain"
        if not memory_fits(job, active, self.sample["available_gb"], self.config["reserve_gb"]):
            return "available RAM minus unallocated reservations is too low"
        if job["gpu"] or job["isolation"] == "host":
            if not self.sample["gpu_ok"]:
                return "GPU telemetry unavailable; admission held"
            if self.sample["external_pids"]:
                return "unmanaged GPU processes present"
        if job["isolation"] != "shared":
            since = self.host_quiet_since if job["isolation"] == "host" else self.gpu_quiet_since
            if since is None or now - since < self.config["quiet_seconds"]:
                return f"waiting for {self.config['quiet_seconds']:g}s {job['isolation']} quiet window"
        return None

    def tick(self):
        monitor_gap = time.monotonic() - self.last_monitor_mono > max(10, 3 * self.config["poll_seconds"])
        if monitor_gap:
            self.gpu_quiet_since = self.host_quiet_since = None
            for job in self.store.unfinished():
                if job["state"] in ACTIVE and job["isolation"] != "shared":
                    self.taint(job, "scheduler observation gap")
        active = self.reconcile()
        self.sample = self.telemetry.sample([j.get("cgroup") for j in active])
        self.legacy = self.legacy_jobs()
        now = time.time()
        monotonic_now = time.monotonic()
        self.last_monitor_mono = monotonic_now
        quiet_gpu = (self.sample["gpu_ok"] and not self.sample["external_pids"] and
                     self.sample["gpu_util"] <= 5 and not any(j["gpu"] for j in active) and not self.legacy)
        self.gpu_quiet_since = (self.gpu_quiet_since or monotonic_now) if quiet_gpu else None
        quiet_host = (quiet_gpu and not active and self.sample["cpu_busy_percent"] is not None and
                      self.sample["cpu_busy_percent"] <= self.config["host_idle_percent"])
        self.host_quiet_since = (self.host_quiet_since or monotonic_now) if quiet_host else None
        for job in active:
            if job["isolation"] == "shared":
                continue
            if not self.sample["gpu_ok"]:
                self.taint(job, "GPU telemetry unavailable during measurement")
            if self.sample["external_pids"] or self.legacy:
                self.taint(job, "unmanaged GPU or legacy workload appeared")
            # Total CPU use includes this job. Its quota bounds its contribution.
            busy = self.sample["cpu_busy_percent"]
            if job["isolation"] == "host" and busy is not None:
                maximum_own = 100 * job["cpus"] / self.sample["cpus"]
                if busy > maximum_own + self.config["host_idle_percent"]:
                    self.taint(job, "CPU activity exceeded job quota plus background allowance")
        queued = []
        for job in self.store.unfinished():
            if job["state"] != "queued":
                continue
            dependencies = [self.store.get(identifier) for identifier in job["after"]]
            if any(d["state"] in TERMINAL and d["state"] != "succeeded" for d in dependencies):
                self.finish(job, "skipped", 125, "dependency did not succeed")
            elif all(d["state"] == "succeeded" for d in dependencies):
                queued.append(job)
            else:
                self.store.update(job, reason="waiting for dependencies")
        if self.paused:
            for job in queued:
                self.store.update(job, reason="admissions paused")
            return
        # External conditions do not justify bypassing a reserved head.
        selected, self.reserved, reason = choose(queued, active, self.capacity, self.config, now, self.reserved, monotonic_now)
        self.store.meta("reserved", self.reserved or "")
        for job in queued:
            self.store.update(job, reason=reason if job["id"] == self.reserved else "waiting for fair admission")
        if not selected:
            return
        blocked = self.gate(selected, active, monotonic_now)
        if blocked:
            self.reserved = self.reserved or selected["id"]
            self.store.meta("reserved", self.reserved)
            self.store.update(selected, reason=blocked)
            return
        root = self.home / "jobs" / selected["id"]
        try:
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["gpu_uuid"] = self.sample.get("gpu_uuid", "")
            atomic_json(root / "manifest.json", manifest)
        except (OSError, ValueError) as exc:
            self.finish(selected, "failed", 125, f"submission manifest unavailable: {exc}")
            return
        self.store.update(selected, "starting", state="starting", started=now, started_mono=monotonic_now, boot=self.boot,
                          reason=reason)
        try:
            self.backend.start(selected)
        except Exception as exc:
            # A timed-out D-Bus start may still have succeeded. Reconcile the unique
            # unit on the next tick; do not replay or release its resource promise.
            self.store.update(selected, reason=f"start uncertain; reconciling: {exc}")
            return
        self.store.update(selected, "started", state="running", started=time.time(), started_mono=time.monotonic())
        self.gpu_quiet_since = None if selected["gpu"] else self.gpu_quiet_since
        self.host_quiet_since = None
        self.condition.notify_all()

    def submit(self, request):
        spec = {key: request[key] for key in ("name", "owner", "session", "project", "cwd", "argv",
                                              "gb", "cpus", "gpu", "isolation", "max_seconds", "after")}
        validate(spec, self.capacity)
        for key in ("name", "owner", "session", "project", "cwd"):
            if not isinstance(spec[key], str) or len(spec[key]) > 4096 or "\0" in spec[key]:
                raise ValueError(f"invalid {key}")
        if not Path(spec["cwd"]).is_dir() or not Path(spec["cwd"]).is_absolute():
            raise ValueError("working directory must be an existing absolute directory")
        if not spec["argv"] or not all(isinstance(x, str) and "\0" not in x for x in spec["argv"]):
            raise ValueError("command must be a nonempty argument array")
        env = request["env"]
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                              and k and "=" not in k and "\0" not in k + v for k, v in env.items()):
            raise ValueError("invalid environment")
        spec["after"] = [self.store.get(identifier)["id"] for identifier in spec["after"]]
        fingerprint = hashlib.sha256(json.dumps(dict(spec, env=env), sort_keys=True).encode()).hexdigest()
        key = request.get("key")
        existing = self.store.keyed(key)
        if existing:
            if existing.get("fingerprint") != fingerprint:
                raise ValueError("idempotency key already used for a different submission")
            return existing
        spec["fingerprint"] = fingerprint
        job = self.store.insert(spec, key)
        root = self.home / "jobs" / job["id"]
        root.mkdir(parents=True, mode=0o700)
        atomic_json(root / "manifest.json", dict(argv=spec["argv"], cwd=spec["cwd"], env=env,
                    gpu=spec["gpu"], log_bytes=int(self.config["log_mb"] * 1024 ** 2)))
        self.condition.notify_all()
        return job

    def handle(self, request):
        with self.condition:
            op = request["op"]
            if op == "submit":
                return self.submit(request)
            if op == "status":
                return dict(jobs=self.store.history(request.get("limit", 20)) if request.get("history") else self.store.unfinished(),
                            telemetry=self.sample, capacity=self.capacity,
                            config=self.config, paused=self.paused, reserved=self.reserved,
                            legacy=self.legacy, error=self.last_error)
            if op == "get":
                return self.store.get(request["id"])
            if op == "cancel":
                job = self.store.get(request["id"])
                if job["state"] == "queued":
                    self.finish(job, "cancelled", 130, "cancelled before start")
                elif job["state"] in ACTIVE:
                    self.store.update(job, "cancelling", state="stopping", reason="cancellation requested")
                self.condition.notify_all()
                return job
            if op in ("pause", "resume"):
                self.paused = op == "pause"
                self.store.meta("paused", self.paused)
                self.condition.notify_all()
                return dict(paused=self.paused)
            if op == "events":
                deadline = time.monotonic() + min(25, max(0, float(request.get("timeout", 0))))
                while True:
                    events = self.store.events(after=int(request.get("after", 0)), owner=request.get("owner"),
                                               session=request.get("session"), job_id=request.get("job_id"),
                                               project=request.get("project"))
                    if events or time.monotonic() >= deadline:
                        return events
                    self.condition.wait(deadline - time.monotonic())
            if op == "wait":
                deadline = time.monotonic() + min(25, max(0.1, float(request.get("timeout", 25))))
                while True:
                    job = self.store.get(request["id"])
                    if job["state"] in TERMINAL or time.monotonic() >= deadline:
                        return job
                    self.condition.wait(deadline - time.monotonic())
            raise ValueError("unknown operation")

    def loop(self):
        while True:
            with self.condition:
                try:
                    self.tick()
                    self.last_error = None
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    print(self.last_error, flush=True)
                    # Fail closed on any reconciliation or telemetry error.
                    for job in self.store.unfinished():
                        if job["state"] in ACTIVE and job["isolation"] != "shared":
                            self.taint(job, "scheduler monitoring error")
                self.condition.wait(self.config["poll_seconds"])


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(35)
        try:
            data = self.rfile.readline(1024 * 1024 + 1)
            if len(data) > 1024 * 1024 or not data.endswith(b"\n"):
                raise ValueError("request too large or incomplete")
            result = {"ok": True, "data": self.server.scheduler.handle(json.loads(data))}
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            self.wfile.write(json.dumps(result).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True


def serve(home):
    os.umask(0o077)
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    home.chmod(0o700)
    with (home / "daemon.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        socket = home / "queue.sock"
        socket.unlink(missing_ok=True)
        scheduler = Scheduler(home)
        with Server(str(socket), Handler) as server:
            socket.chmod(0o600)
            server.scheduler = scheduler
            threading.Thread(target=scheduler.loop, daemon=True).start()
            server.serve_forever()
