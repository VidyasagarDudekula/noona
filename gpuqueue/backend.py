import json
import os
from pathlib import Path
import subprocess
import sys
import time

GIB = 1024 ** 3


def command(argv, timeout=15):
    return subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, check=False)


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class Systemd:
    def __init__(self, home):
        self.home = Path(home)
        self.entry = Path(__file__).resolve().parent.parent / "gpuq.py"
        self.cpu_affinity = None  # set by the daemon: policy.job_cpu_list (off the watchdogd CPU)

    def unit(self, job):
        return f"gpuq-job-{job['id']}.service"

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
        result = command(["systemctl", "--user", "stop", self.unit(job)], timeout=20)
        if result.returncode:
            info = self.inspect(job)
            if info.get("LoadState") != "not-found":
                raise RuntimeError(f"cannot stop service: {result.stderr.strip()}")
        info = self.inspect(job)
        if info.get("ActiveState") in ("active", "activating", "deactivating"):
            raise RuntimeError("service cgroup has not stopped")
        # Explicitly verify descendants are gone before releasing the reservation.
        group = info.get("ControlGroup")
        if group:
            root = Path("/sys/fs/cgroup") / group.lstrip("/")
            for procs in root.rglob("cgroup.procs") if root.exists() else []:
                if procs.read_text().strip():
                    raise RuntimeError("service still has descendant processes")
        command(["systemctl", "--user", "reset-failed", self.unit(job)])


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
    for name in ("service.d", "gpuq-.service.d", "gpuq-job-.service.d"):  # least specific first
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


class Telemetry:
    def __init__(self):
        self.previous_cpu = None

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
        sample = dict(gpu_ok=False, external_pids=[], gpu_util=None)
        try:
            gpu = command(["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"], timeout=5)
            processes = command(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], timeout=5)
            if gpu.returncode or processes.returncode:
                raise ValueError("nvidia-smi failed")
            rows = gpu.stdout.strip().splitlines()
            if len(rows) != 1:
                raise ValueError("this scheduler currently supports exactly one GPU")
            gpu_uuid, util = [x.strip() for x in rows[0].split(",")]
            external, owners = [], {}
            for line in processes.stdout.splitlines():
                pid = int(line.strip())
                try:
                    group = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
                except FileNotFoundError:
                    continue
                owners[pid] = group
                if not any(group == g or group.startswith(g + "/") for g in managed_groups if g):
                    external.append(pid)
            sample.update(gpu_ok=True, gpu_uuid=gpu_uuid, gpu_util=float(util), external_pids=external,
                          gpu_pids=owners)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            sample["gpu_error"] = str(exc)
        return sample

    def sample(self, managed_groups):
        return dict(self.host(), **self.gpu(managed_groups))
