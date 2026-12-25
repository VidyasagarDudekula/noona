import json
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

GIB = 1024 ** 3


def command(argv, timeout=15):
    return subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False)


def sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    sync_directory(path.parent)


class Systemd:
    def __init__(self, home):
        self.home = Path(home)
        self.entry = Path(__file__).resolve().parent.parent / "bin/noona"
        self.stopping = set()  # jobs asked to stop that had not ended at once
        self.cpu_affinity = None  # set by the daemon: policy.job_cpu_list (off the watchdogd CPU)

    def unit(self, job):
        return f"noona-job-{job['id']}.service"

    def inspect(self, job):
        result = command(["systemctl", "--user", "show", self.unit(job),
                          "--property=LoadState,ActiveState,SubState,Result,MainPID,ControlGroup,MemoryCurrent,MemoryPeak,ExecMainStatus"])
        if result.returncode:
            raise RuntimeError(f"cannot query service: {result.stderr.strip()}")
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

    def reclaimable_bytes(self, group):
        """N1/G3: the part of the job cgroup's memory that MemAvailable already counts as available, from
        memory.stat: file pages on the LRU lists plus reclaimable slab. shmem (pinned host buffers) and
        mlocked file pages are on neither list, so they stay counted as held.
        One plain file read (no process started, no driver). None when the group is unknown or the
        file cannot be read or parsed: the caller treats the job's memory as unknown (N2)."""
        if not group:
            return None
        try:
            text = (Path("/sys/fs/cgroup") / group.lstrip("/") / "memory.stat").read_text()
            fields = dict(line.split(" ", 1) for line in text.splitlines() if " " in line)
            return sum(int(fields[key]) for key in ("active_file", "inactive_file", "slab_reclaimable"))
        except (OSError, ValueError, KeyError):
            return None

    def start(self, job):
        props = ["Type=exec", "RemainAfterExit=yes", "KillMode=control-group",
                 "TimeoutStopSec=10s", "OOMPolicy=stop", "MemoryAccounting=yes", "CPUAccounting=yes",
                 f"MemoryMax={int(job['gb'] * GIB)}", "MemorySwapMax=0",
                 f"CPUQuota={job['cpus'] * 100:g}%"]
        if job["max_seconds"]:
            props.append(f"RuntimeMaxSec={job['max_seconds']:g}s")
        if self.cpu_affinity:
            props.append(f"CPUAffinity={self.cpu_affinity}")
        argv = ["systemd-run", "--user", "--quiet", f"--unit={self.unit(job)}"]
        for prop in props:
            argv.extend(["--property", prop])
        argv.extend([sys.executable, str(self.entry), "--home", str(self.home), "worker", job["id"]])
        result = command(argv)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or "systemd start failed")

    def stop(self, job):
        """Asks systemd to stop the job; True once nothing of it is left. False: not yet, ask again at the next
        poll. It may take 10 s, or for ever (a process stuck in the kernel), and the caller holds the scheduler's
        lock: waiting here would freeze status, cancel and every other job. A normal end takes milliseconds."""
        unit = self.unit(job)
        result = command(["systemctl", "--user", "stop", "--no-block", unit])
        if result.returncode:
            info = self.inspect(job)
            if info.get("LoadState") != "not-found":
                raise RuntimeError(f"cannot stop service: {result.stderr.strip()}")
        deadline = time.monotonic() + (0 if job["id"] in self.stopping else 0.3)
        self.stopping.add(job["id"])
        while True:
            info = self.inspect(job)
            if info.get("ActiveState") not in ("active", "activating", "deactivating"):
                break
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.03)
        # Explicitly verify descendants are gone before releasing the reservation.
        group = info.get("ControlGroup")
        if group:
            root = Path("/sys/fs/cgroup") / group.lstrip("/")
            for procs in root.rglob("cgroup.procs") if root.exists() else []:
                if procs.read_text().strip():
                    return False
        command(["systemctl", "--user", "reset-failed", unit])
        self.stopping.discard(job["id"])
        return True


def parse_cpus(text):
    """The CPU numbers in a systemd CPUAffinity= value ("0-18", "0 2,4-5"). ValueError if not a list."""
    cpus = set()
    for part in text.replace(",", " ").split():
        first, dash, last = part.partition("-")
        cpus.update(range(int(first), int(last if dash else first) + 1))
    return cpus


def dropin_affinity(unit_dir):
    """G5: (cpus, files) that CPUAffinity= drop-ins for all job units add. systemd merges every CPUAffinity=
    of a unit, so a drop-in can hand back the CPU the daemon keeps jobs off. ValueError or OSError if a
    drop-in cannot be read. Only the user's own unit directory is looked at."""
    cpus, files, found = set(), [], {}
    for name in ("service.d", "noona-.service.d", "noona-job-.service.d"):  # least specific first
        for path in (Path(unit_dir) / name).glob("*.conf"):
            found[path.name] = path  # a more specific directory replaces the same file name
    for _, path in sorted(found.items()):
        for line in path.read_text().splitlines():
            key, equals, value = line.strip().partition("=")
            if equals and key.strip() == "CPUAffinity":
                if value.strip():
                    cpus |= parse_cpus(value)
                    files.append(str(path))
                else:  # an empty value resets what came before
                    cpus, files = set(), []
    return cpus, files


def separate_gpu_memory():
    """Does the GPU have its own memory? NVIDIA GPUs in x86 machines do. On Arm the GPU may share host RAM
    (DGX Spark, Jetson), so there the answer is no and the cautious accounting is kept, also for an Arm server
    with an ordinary card. Decided without asking the driver."""
    return platform.machine().lower() in ("x86_64", "amd64")


def mib(text):
    """nvidia-smi's MiB number in GiB. ValueError when it reports none ("[N/A]")."""
    return int(text.strip()) / 1024


class Telemetry:
    def __init__(self):
        self.previous_cpu = None
        self.separate_memory = separate_gpu_memory()
        self.previous_unlisted = None
        self.ask_shared_memory = False  # where the GPU shares the RAM: also ask how much each process holds

    def host(self):
        """/proc only, no driver call (microseconds): read fresh in every tick."""
        mem = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            fields = line.split()
            mem[fields[0].rstrip(":")] = int(fields[1]) * 1024
        values = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        total, idle = sum(values), values[3] + values[4]
        busy = None
        if self.previous_cpu:
            pt, pi = self.previous_cpu
            if total > pt:
                busy = 100 * (1 - (idle - pi) / (total - pt))
        self.previous_cpu = total, idle
        return dict(total_gb=mem["MemTotal"] / GIB, available_gb=mem["MemAvailable"] / GIB,
                    cpus=os.cpu_count() or 1, cpu_busy_percent=busy, time=time.time())

    def gpu(self, managed_groups):
        """The two fixed nvidia-smi queries. Runs only on the daemon's sampler thread."""
        if self.separate_memory:
            return self.gpu_with_own_memory(managed_groups)
        sample = dict(gpu_ok=False, external_pids=[], gpu_util=None)
        try:
            gpu = command(["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"], timeout=5)
            wanted = "pid,used_memory" if self.ask_shared_memory else "pid"
            processes = command(["nvidia-smi", f"--query-compute-apps={wanted}", "--format=csv,noheader,nounits"], timeout=5)
            if gpu.returncode or processes.returncode:
                raise ValueError("nvidia-smi failed")
            rows = gpu.stdout.strip().splitlines()
            if len(rows) != 1:
                raise ValueError("this scheduler currently supports exactly one GPU")
            gpu_uuid, util = [x.strip() for x in rows[0].split(",")]
            external, owners, memory = [], {}, {}
            for line in processes.stdout.splitlines():
                pid, _, taken = line.partition(",")  # a GB10 reports memory per process, though not for the card
                pid = int(pid)
                try:
                    group = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
                except FileNotFoundError:
                    continue
                owners[pid] = group
                try:
                    memory[pid] = max(memory.get(pid) or 0, mib(taken))
                except ValueError:
                    memory.setdefault(pid, None)
                if not any(group == g or group.startswith(g + "/") for g in managed_groups if g):
                    external.append(pid)
            sample.update(gpu_ok=True, gpu_uuid=gpu_uuid, gpu_util=float(util), external_pids=external,
                          gpu_pids=owners, gpu_pid_gb=memory)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            sample["gpu_error"] = str(exc)
        return sample

    def gpu_with_own_memory(self, managed_groups):
        """gpu() for a card with its own memory, still two queries: they also ask for the memory, which such a card
        reports per process. Adds gpu_pid_gb {pid: GiB, None if not reported}, gpu_usable_gb (used + free, so
        without what the driver keeps for itself) and gpu_unlisted_gb (used, but by no listed process: a display,
        for example). gpu_util is None when not reported (MIG): then no job gets an exclusive quiet window.
        The processes are read first: memory taken between the two reads then counts twice. Memory given back
        between them makes gpu_unlisted_gb too small for that one sample, so the larger of two samples counts;
        gpu_unlisted_low_gb is the smaller one, what stays used. gpu_memory_complete: no job's memory can be in them."""
        sample, previous, self.previous_unlisted = (
            dict(gpu_ok=False, external_pids=[], gpu_util=None), self.previous_unlisted, None)
        try:
            processes = command(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                 "--format=csv,noheader,nounits"], timeout=5)
            gpu = command(["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used,memory.free",
                           "--format=csv,noheader,nounits"], timeout=5)
            if gpu.returncode or processes.returncode:
                raise ValueError("nvidia-smi failed")
            rows = gpu.stdout.strip().splitlines()
            if len(rows) != 1:
                raise ValueError("this scheduler currently supports exactly one GPU")
            gpu_uuid, util, used, free = [x.strip() for x in rows[0].split(",")]
            used, free = mib(used), mib(free)
            external, owners, memory, complete = [], {}, {}, True
            for line in processes.stdout.splitlines():
                pid, taken = line.split(",", 1)
                pid = int(pid)
                try:
                    group = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
                except FileNotFoundError:
                    complete = False  # gone, or its number is another container's: what it holds is unlisted
                    continue
                owners[pid] = group
                try:  # a pid listed twice counts once: if both were real, the rest shows up as unlisted
                    memory[pid] = max(memory.get(pid) or 0, mib(taken))
                except ValueError:
                    memory.setdefault(pid, None)
                    complete = False
                if not any(group == g or group.startswith(g + "/") for g in managed_groups if g):
                    external.append(pid)
            unlisted = max(0.0, used - sum(m for m in memory.values() if m is not None))
            self.previous_unlisted = unlisted
            sample.update(gpu_ok=True, gpu_uuid=gpu_uuid, external_pids=external,
                          gpu_util=None if util.startswith("[") else float(util),
                          gpu_memory_complete=complete,
                          gpu_pids=owners, gpu_pid_gb=memory, gpu_usable_gb=used + free,
                          gpu_unlisted_gb=max(unlisted, previous or 0.0),
                          gpu_unlisted_low_gb=unlisted if previous is None else min(unlisted, previous))
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            sample["gpu_error"] = str(exc)
        return sample

    def sample(self, managed_groups):
        return dict(self.host(), **self.gpu(managed_groups))
