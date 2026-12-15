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

    def unit(self, job):
        return f"gpuq-job-{job['id']}.service"

    def inspect(self, job):
        result = command(["systemctl", "--user", "show", self.unit(job),
                          "--property=LoadState,ActiveState,SubState,Result,MainPID,ControlGroup,MemoryCurrent,MemoryPeak,ExecMainStatus"])
        if result.returncode:
            raise RuntimeError(f"cannot query service: {result.stderr.strip()}")
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

    def start(self, job):
        props = ["Type=exec", "RemainAfterExit=yes", "KillMode=control-group",
                 "TimeoutStopSec=10s", "OOMPolicy=stop", "MemoryAccounting=yes", "CPUAccounting=yes",
                 f"MemoryMax={int(job['gb'] * GIB)}", "MemorySwapMax=0",
                 f"CPUQuota={job['cpus'] * 100:g}%"]
        if job["max_seconds"]:
            props.append(f"RuntimeMaxSec={job['max_seconds']:g}s")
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


class Telemetry:
    def __init__(self):
        self.previous_cpu = None

    def sample(self, managed_groups):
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
        sample = dict(total_gb=mem["MemTotal"] / GIB, available_gb=mem["MemAvailable"] / GIB,
                      cpus=os.cpu_count() or 1, cpu_busy_percent=busy,
                      gpu_ok=False, external_pids=[], gpu_util=None, time=time.time())
        try:
            gpu = command(["nvidia-smi", "--query-gpu=uuid,utilization.gpu", "--format=csv,noheader,nounits"], timeout=5)
            processes = command(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], timeout=5)
            if gpu.returncode or processes.returncode:
                raise ValueError("nvidia-smi failed")
            rows = gpu.stdout.strip().splitlines()
            if len(rows) != 1:
                raise ValueError("this scheduler currently supports exactly one GPU")
            gpu_uuid, util = [x.strip() for x in rows[0].split(",")]
            external = []
            for line in processes.stdout.splitlines():
                pid = int(line.strip())
                try:
                    group = Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
                except FileNotFoundError:
                    continue
                if not any(group == g or group.startswith(g + "/") for g in managed_groups if g):
                    external.append(pid)
            sample.update(gpu_ok=True, gpu_uuid=gpu_uuid, gpu_util=float(util), external_pids=external)
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
            sample["gpu_error"] = str(exc)
        return sample
