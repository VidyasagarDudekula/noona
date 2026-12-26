"""One sampler for every browser: one long-lived nvidia-smi, the host from /proc, and 24 hours of history in memory."""
import collections
import json
import math
import os
from pathlib import Path
import platform
import re
import select
import shutil
import subprocess
import threading
import time

from ..backend import GIB, atomic_json

FAST, SLOW, WATCHED_FOR = 2.0, 15.0, 60.0   # seconds between samples while watched, when not, and how long a request counts
FINE_SECONDS, DAY = 3600, 86400
HOLD = SLOW * 1.5
SAVE_EVERY = 300
STALL_EXTRA = 8.0                          # silence longer than three periods plus this: nvidia-smi hangs

# What the page shows -> the names nvidia-smi may know it by, newest first. Never -q, never anything not listed here.
FIELDS = dict(
    index=("index",), uuid=("uuid",), name=("name",), driver=("driver_version",), util=("utilization.gpu",),
    mem_util=("utilization.memory",), enc_util=("utilization.encoder",), dec_util=("utilization.decoder",),
    mem_used=("memory.used",), mem_total=("memory.total",), temp=("temperature.gpu",), temp_margin=("temperature.gpu.tlimit",),
    temp_mem=("temperature.memory",), power_w=("power.draw",), power_limit_w=("enforced.power.limit", "power.limit"),
    fan=("fan.speed",), pstate=("pstate",), clock_gpu=("clocks.gr",), clock_sm=("clocks.sm",), clock_mem=("clocks.mem",),
    clock_video=("clocks.video",), clock_gpu_max=("clocks.max.gr",), clock_sm_max=("clocks.max.sm",),
    clock_mem_max=("clocks.max.mem",), pcie_gen=("pcie.link.gen.gpucurrent", "pcie.link.gen.current"),
    pcie_gen_max=("pcie.link.gen.max",), pcie_width=("pcie.link.width.current",), pcie_width_max=("pcie.link.width.max",),
    reasons=("clocks_event_reasons.active", "clocks_throttle_reasons.active"))
TEXT = ("uuid", "name", "driver", "pstate")
# Why the clock is held back: code, the NVML bits that mean it, in words. The order is the bit order of the history.
HELD = (("idle", 0x1, "nothing to do"), ("power", 0x84, "the power limit"), ("thermal", 0x60, "heat"),
        ("hardware", 0x8, "a hardware slowdown"), ("app_clocks", 0x2, "clocks fixed by a setting"),
        ("sync", 0x10, "keeping step with other GPUs"), ("other", ~0xff, "another limit of the driver"))
SERIES = ("util", "util_max", "mem_gb", "power_w", "temp", "clock_gpu", "clock_mem", "held")  # one GPU in one history row


def number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() else value


def parse_row(line, keys):
    """One CSV line as a GPU. None if it is not one (an error message of the driver, a torn line)."""
    cells = [cell.strip() for cell in line.split(", ")]
    if len(cells) != len(keys):
        return None
    raw = dict.fromkeys(FIELDS)
    raw.update(zip(keys, cells))
    gpu = {}
    for key, text in raw.items():
        if text is None or text.startswith("[") or text in ("N/A", ""):
            gpu[key] = None
        else:
            gpu[key] = text if key in TEXT or key == "reasons" else number(text)
    if gpu["index"] is None:
        return None
    reasons, margin = gpu.pop("reasons"), gpu.pop("temp_margin")
    try:
        mask = int(reasons, 16) if reasons else 0
    except ValueError:
        mask = 0
    gpu["held_back"] = [dict(code=code, text=text) for code, bits, text in HELD if mask & bits]
    gpu["temp_limit"] = gpu["temp"] + margin if margin is not None and gpu["temp"] is not None else None
    used, total = gpu.pop("mem_used"), gpu.pop("mem_total")
    gpu["mem_used_gb"] = None if used is None else round(used / 1024, 2)
    gpu["mem_total_gb"] = None if total is None else round(total / 1024, 2)
    gpu["clock_video_max"] = None  # no nvidia-smi field for it
    return gpu


def read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


class Host:
    """The machine from /proc, and in a container from its cgroup (v2, else v1): /proc there shows the whole host."""
    def __init__(self, home, container, root="/sys/fs/cgroup"):
        self.home, self.container, self.root = str(home), container, Path(root)
        self.previous, self.previous_group = {}, None
        self.value = dict(name=platform.node(), uptime=None, cpus=os.cpu_count() or 1, cpu_percent=None, core_percent=None,
                          load=None, mem_used_gb=None, mem_total_gb=None, mem_limited=False, disk_free_gb=None,
                          disk_total_gb=None, container=container)

    def busy(self):
        """Percent busy of all CPUs ("cpu") and of each one, since the last call."""
        found = {}
        for line in read("/proc/stat").splitlines():
            name, *numbers = line.split()
            if name.startswith("cpu"):
                values = [int(x) for x in numbers[:8]]
                total, idle = sum(values), values[3] + values[4]
                before = self.previous.get(name)
                if before and total > before[0]:
                    found[name] = round(max(0.0, 100 * (1 - (idle - before[1]) / (total - before[0]))), 1)
                self.previous[name] = total, idle
        return found

    def group(self, v2, v1):
        for name in (v2, v1):
            text = read(self.root / name).strip()
            if text:
                return text
        return ""

    def limits(self, host):
        """Memory and CPU as the container is allowed them."""
        limit = self.group("memory.max", "memory/memory.limit_in_bytes")
        used = self.group("memory.current", "memory/memory.usage_in_bytes")
        if limit.isdigit() and used.isdigit() and int(limit) / GIB < host["mem_total_gb"]:
            stat = dict(line.split()[:2] for line in self.group("memory.stat", "memory/memory.stat").splitlines())
            cache = int(stat.get("inactive_file", stat.get("total_inactive_file", 0)))
            host.update(mem_total_gb=int(limit) / GIB, mem_used_gb=max(0, int(used) - cache) / GIB, mem_limited=True)
        quota = self.group("cpu.max", "cpu/cpu.cfs_quota_us").split()
        period = quota[1] if len(quota) > 1 else read(self.root / "cpu/cpu.cfs_period_us").strip() or "100000"
        allowed = len(os.sched_getaffinity(0))
        if quota and quota[0].isdigit():
            allowed = min(allowed, int(quota[0]) / int(period))
        host["cpus"] = round(allowed, 1)
        stat = dict(line.split()[:2] for line in read(self.root / "cpu.stat").splitlines())
        usage = int(stat["usage_usec"]) / 1e6 if "usage_usec" in stat else None
        if usage is None:
            text = read(self.root / "cpuacct/cpuacct.usage").strip()
            usage = int(text) / 1e9 if text else None
        now, host["cpu_percent"] = time.monotonic(), None
        if usage is not None and self.previous_group:
            then, before = self.previous_group
            host["cpu_percent"] = round(min(100.0, 100 * (usage - before) / max(1e-3, now - then) / allowed), 1)
        self.previous_group = (now, usage) if usage is not None else None

    def sample(self):
        mem = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in read("/proc/meminfo").splitlines()}
        busy, disk = self.busy(), shutil.disk_usage(self.home)
        uptime = read("/proc/uptime").split()
        host = dict(self.value, uptime=float(uptime[0]) if uptime else None, cpu_percent=busy.get("cpu"),
                    core_percent=[busy[name] for name in sorted((n for n in busy if n != "cpu"), key=lambda n: int(n[3:]))] or None,
                    load=list(os.getloadavg()), mem_total_gb=mem.get("MemTotal", 0) / GIB,
                    mem_used_gb=(mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) / GIB,
                    disk_free_gb=disk.free / GIB, disk_total_gb=disk.total / GIB)
        if self.container:
            host["core_percent"] = None  # those are the whole host's
            self.limits(host)
        for key in ("mem_used_gb", "mem_total_gb", "disk_free_gb", "disk_total_gb"):
            host[key] = round(host[key], 2)
        self.value = host
        return host


class History:
    """Every sample of the last hour, and one per 15 s (mean, and highest use) for 24 hours."""
    def __init__(self):
        self.fine = collections.deque(maxlen=int(FINE_SECONDS / FAST) + 10)
        self.coarse = collections.deque(maxlen=int(DAY / SLOW) + 10)
        self.pending, self.lock = [], threading.Lock()

    def add(self, row):
        """row = [time, cpu percent, RAM GiB, [one list of SERIES per GPU]]"""
        with self.lock:
            self.fine.append(row)
            while self.fine[0][0] < row[0] - FINE_SECONDS:
                self.fine.popleft()
            self.pending.append(row)
            if not self.coarse or row[0] - self.coarse[-1][0] >= SLOW - 0.5:
                self.coarse.append(merge(self.pending))
                self.pending = []

    @property
    def start(self):
        """When what is still held began, also for history loaded after a restart."""
        with self.lock:
            return min((rows[0][0] for rows in (self.fine, self.coarse) if rows), default=None)

    def rows(self, since, fine):
        with self.lock:
            return [row for row in (self.fine if fine else self.coarse) if row[0] >= since]

    def save(self, path):
        with self.lock:
            data = dict(v=1, fine=list(self.fine), coarse=list(self.coarse))
        atomic_json(path, data)

    def load(self, path, now=None):
        now = now or time.time()
        try:
            data = json.loads(Path(path).read_text())
            if data["v"] != 1:
                return
            self.fine.extend(row for row in data["fine"] if now - FINE_SECONDS <= row[0] <= now)
            self.coarse.extend(row for row in data["coarse"] if now - DAY <= row[0] <= now)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass  # start without it

    def answer(self, seconds, points, since=None, now=None):
        now = now or time.time()
        seconds = min(DAY, max(60.0, seconds))
        points = min(2000, max(10, points))
        rows = self.rows(now - seconds, seconds <= FINE_SECONDS)
        step = float(math.ceil(max(seconds / points, FAST)))
        first = math.floor((now - seconds) / step) * step
        if since:
            first = max(first, math.floor(since / step) * step)
        times = [first + i * step for i in range(int((now - first) / step) + 1)]
        buckets, before = [[] for _ in times], []
        for row in rows:
            i = int((row[0] - first) // step)
            if i < 0:
                before.append(row)
            elif i < len(buckets):
                buckets[i].append(row)
        cards = max((len(row[3]) for row in rows), default=0)
        stands = Standing(cards)
        for row in before:
            stands.see(row[0], merge([row], cards))
        merged = []
        for start, bucket in zip(times, buckets):
            row = merge(bucket, cards) if bucket else None
            if row:
                stands.see(bucket[-1][0], row)
            merged.append(stands.fill(start, row))
        gpus = [{name: [m[3][g][k] if m else None for m in merged] for k, name in enumerate(SERIES)} for g in range(cards)]
        return dict(start=self.start, now=now, step=step, t=times, gpus=gpus,
                    cpu=[m[1] if m else None for m in merged], ram_gb=[m[2] if m else None for m in merged])


class Standing:
    """Between two samples the last one stands, each reading for itself (the driver sometimes leaves one out), for as long as
    the slow pace explains it. After that nothing was recorded, and the picture says so."""
    def __init__(self, cards):
        self.host, self.gpus = [(-1e18, None)] * 2, [[(-1e18, None)] * len(SERIES) for _ in range(cards)]

    def see(self, at, row):
        self.host = [(at, x) if x is not None else old for x, old in zip(row[1:3], self.host)]
        self.gpus = [[(at, x) if x is not None else old for x, old in zip(values, olds)] for values, olds in zip(row[3], self.gpus)]

    def fill(self, start, row):
        last = lambda seen: seen[1] if start - seen[0] <= HOLD else None
        host = [last(seen) for seen in self.host]
        gpus = [[last(seen) for seen in olds] for olds in self.gpus]
        if row is None and host[1] is None:
            return None
        return [start, *host, gpus]


def mean(values):
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), 2) if known else None


def merge(rows, cards=None):
    """Several rows as one, at the time of the last: means, the highest use, every reason that was there."""
    cards = len(rows[-1][3]) if cards is None else cards
    gpus = []
    for g in range(cards):
        own = [row[3][g] for row in rows if g < len(row[3])]
        values = [mean([x[k] for x in own]) for k in range(len(SERIES))]
        values[1] = max((x[1] for x in own if x[1] is not None), default=None)
        values[-1] = None
        for x in own:
            if x[-1] is not None:
                values[-1] = (values[-1] or 0) | x[-1]
        gpus.append(values)
    return [rows[-1][0], mean([row[1] for row in rows]), mean([row[2] for row in rows]), gpus]


def history_values(gpu):
    held = sum(1 << bit for bit, (code, _, _) in enumerate(HELD) if any(x["code"] == code for x in gpu["held_back"]))
    return [gpu["util"], gpu["util"], gpu["mem_used_gb"], gpu["power_w"], gpu["temp"], gpu["clock_gpu"], gpu["clock_mem"], held]


class Sampler(threading.Thread):
    """Keeps one nvidia-smi running and reads it. A new one is started only when the pace changes or the old one failed."""
    def __init__(self, home, container=False, queue_status=lambda: None, program="nvidia-smi"):
        super().__init__(daemon=True, name="noona-dashboard-sampler")
        self.path, self.program, self.queue_status = Path(home) / "dashboard-history", program, queue_status
        self.host, self.history = Host(home, container), History()
        self.gpus, self.error, self.sample_time = [], None, None
        self.keys = {key: names[0] for key, names in FIELDS.items()}  # what is asked for; unknown names are replaced
        self.count = None          # how many GPUs one round has, once a first question was answered
        self.child = self.period = None
        self.buffer, self.round = b"", []
        self.heard = self.retry_at = 0.0
        self.backoff = 1.0
        self.touched = -1e9
        self.stopping = threading.Event()
        self.wake_read, self.wake_write = os.pipe()
        os.set_blocking(self.wake_write, False)
        self.apps = None           # (process, started) of the one-shot process question
        self.apps_at, self.processes = 0.0, None
        self.spawned = 0

    def watched(self):
        return time.monotonic() - self.touched < WATCHED_FOR

    def touch(self):
        was = self.watched()
        self.touched = time.monotonic()
        if not was:
            self.wake()

    def wake(self):
        try:
            os.write(self.wake_write, b"x")
        except OSError:
            pass

    def stop(self):
        self.stopping.set()
        self.wake()
        if self.is_alive():
            self.join(10)

    def run(self):
        self.history.load(self.path)
        saved, ticked = time.monotonic(), 0.0
        while not self.stopping.is_set():
            try:
                now = time.monotonic()
                period = FAST if self.watched() else SLOW
                if self.child and self.period not in (None, period):
                    self.end_child()
                if not self.child and now >= self.retry_at:
                    self.start_child(period)
                if (self.child is None or self.period is None) and now - ticked >= period:
                    ticked = now
                    self.record()  # no GPU numbers to carry it: the host goes on
                self.ask_processes()
                self.listen(min(period, 1.0 if self.apps else period))
                if now - saved >= SAVE_EVERY:
                    saved = now
                    self.history.save(self.path)
            except Exception as exc:
                self.fail(f"{type(exc).__name__}: {exc}")
                self.stopping.wait(1)
        self.end_child()
        try:
            self.history.save(self.path)
        except OSError:
            pass

    def command(self, period):
        names = ",".join(self.keys.values())
        loop = [] if period is None else ["-lms", str(int(period * 1000))]
        return [self.program, f"--query-gpu={names}", "--format=csv,noheader,nounits", *loop]

    def start_child(self, period):
        period = period if self.count else None  # first one plain question: how many GPUs, which fields
        try:
            self.child = subprocess.Popen(self.command(period), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT)
        except OSError:
            self.fail("nvidia-smi was not found here", retry=60.0)
            return
        self.spawned += 1
        self.period, self.buffer, self.round, self.heard = period, b"", [], time.monotonic()

    def end_child(self):
        """Never a second child while one cannot be killed (stuck in the driver)."""
        if not self.child:
            return
        self.child.kill()
        try:
            self.child.wait(3)
        except subprocess.TimeoutExpired:
            self.error, self.gpus = "nvidia-smi is stuck and cannot be stopped; the GPU driver may be hanging", []
            while not self.stopping.wait(5) and self.child.poll() is None:
                self.record()
        self.child.stdout.close()
        self.child = None

    def fail(self, why, retry=None):
        self.error, self.gpus, self.processes = why, [], None
        self.end_child()
        self.retry_at = time.monotonic() + (retry or self.backoff)
        self.backoff = min(60.0, self.backoff * 2)

    def listen(self, timeout):
        sources = [self.wake_read] + ([self.child.stdout] if self.child else [])
        if not self.child:
            timeout = min(timeout, max(0.05, self.retry_at - time.monotonic()))
        ready = select.select(sources, [], [], timeout)[0]
        if self.wake_read in ready:
            os.read(self.wake_read, 100)
        if not self.child:
            return
        if self.child.stdout not in ready:
            if time.monotonic() - self.heard > 3 * (self.period or FAST) + STALL_EXTRA:
                self.fail("nvidia-smi stopped answering")
            return
        chunk = os.read(self.child.stdout.fileno(), 65536)
        if not chunk:
            self.ended()
            return
        self.buffer += chunk
        if self.period is None:
            return
        *lines, self.buffer = self.buffer.split(b"\n")
        for line in lines:
            gpu = parse_row(line.decode("utf-8", "replace"), list(self.keys))
            if gpu is None:  # a warning of the driver: no sample; if nothing else comes, the stall check ends the child
                self.round = []
                continue
            if self.round and gpu["index"] <= self.round[-1]["index"]:
                self.round = []
            self.round.append(gpu)
            if len(self.round) == self.count:
                self.publish(self.round)
                self.round = []

    def ended(self):
        """The child closed its output: the answer to the first question, or it died."""
        first, text = self.period is None, self.buffer.decode("utf-8", "replace")
        code = self.child.wait(5)
        self.child.stdout.close()
        self.child = None
        unknown = re.search(r'Field "([^"]+)" is not a valid field', text)
        if unknown:
            for key, name in list(self.keys.items()):
                if name == unknown[1]:
                    later = FIELDS[key][FIELDS[key].index(name) + 1:]
                    if later:
                        self.keys[key] = later[0]
                    else:
                        del self.keys[key]
                    self.count = None
                    return  # ask again at once
        gpus = [gpu for gpu in (parse_row(line, list(self.keys)) for line in text.splitlines()) if gpu] if first else []
        if code or not gpus:
            self.fail(f"nvidia-smi failed: {text.strip()[:200]}" if text.strip() else f"nvidia-smi ended (status {code})")
            return
        self.count, self.retry_at = len(gpus), 0.0
        self.publish(gpus)

    def publish(self, gpus):
        self.heard, self.error, self.backoff = time.monotonic(), None, 1.0
        self.sample_time = time.time()
        for gpu in gpus:
            gpu["sample_time"] = self.sample_time
        self.gpus = gpus
        self.record()

    def record(self):
        host = self.host.sample()
        self.history.add([round(time.time(), 2), host["cpu_percent"], host["mem_used_gb"], [history_values(g) for g in self.gpus]])

    def ask_processes(self):
        """Who is on the GPU. The queue already asks nvidia-smi that; only without it we ask, and only while watched."""
        now = time.monotonic()
        if self.apps:
            process, started = self.apps
            if process.poll() is None:
                if now - started > 5:
                    process.kill()  # and not asked again until it is gone
                return
            out = process.stdout.read().decode("utf-8", "replace")
            process.stdout.close()
            self.apps = None
            if process.returncode == 0:
                found = []
                for line in out.splitlines():
                    cells = line.split(", ", 3)
                    if len(cells) == 4 and cells[0].isdigit():
                        used = number(cells[1].strip())
                        found.append(dict(pid=int(cells[0]), gb=None if used is None else used / 1024, uuid=cells[2].strip(),
                                          name=os.path.basename(cells[3].strip())))
                self.processes = found
        if not (self.watched() and self.count) or now - self.apps_at < 5:
            return
        self.apps_at = now
        status = self.queue_status()
        if status and (status.get("telemetry") or {}).get("gpu_pids") is not None:
            self.processes = None  # the queue's list is used
            return
        try:
            self.apps = (subprocess.Popen([self.program, "--query-compute-apps=pid,used_memory,gpu_uuid,process_name",
                                           "--format=csv,noheader,nounits"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL), now)
        except OSError:
            pass
