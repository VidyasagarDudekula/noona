"""Pure admission policy. Resource hints never inspect workload content."""
import math

TERMINAL = {"succeeded", "failed", "cancelled", "skipped", "lost"}
ACTIVE = {"starting", "running", "stopping"}
DEFAULTS = dict(reserve_gb=12.0, reserve_cpus=2.0, max_jobs=4,
                quiet_seconds=60.0, aging_seconds=300.0,
                cleanup_seconds=15.0, poll_seconds=2.0, log_mb=32,
                host_idle_percent=10.0)


def validate(spec, capacity):
    for key in ("gb", "cpus", "gpu", "max_seconds"):
        value = spec[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if spec["gb"] <= 0 or spec["cpus"] <= 0 or spec["max_seconds"] < 0:
        raise ValueError("RAM and CPUs must be positive; runtime must be nonnegative")
    if not 0 <= spec["gpu"] <= 100:
        raise ValueError("GPU share must be between 0 and 100")
    for key in ("gb", "cpus", "gpu"):
        if spec[key] > capacity[key]:
            raise ValueError(f"requested {key}={spec[key]} exceeds capacity {capacity[key]:.2f}")
    if spec["isolation"] not in ("shared", "gpu", "host"):
        raise ValueError("isolation must be shared, gpu or host")
    if spec["isolation"] == "gpu" and spec["gpu"] == 0:
        raise ValueError("GPU isolation requires a GPU job; use host for a CPU benchmark")


def conflict(a, b):
    if a["isolation"] == "host" or b["isolation"] == "host":
        return True
    return (a["gpu"] > 0 and b["gpu"] > 0 and
            (a["isolation"] == "gpu" or b["isolation"] == "gpu"))


def fits(job, active, capacity, max_jobs):
    return (len(active) < max_jobs and
            not any(conflict(job, other) for other in active) and
            all(job[k] + sum(j[k] for j in active) <= capacity[k] + 1e-8
                for k in ("gb", "cpus", "gpu")))


def rank(queued, active, capacity, now, aging_seconds):
    """Age overrides current project dominant resource share; FIFO within ties."""
    shares = {}
    for job in active:
        usage = shares.setdefault(job["project"], dict(gb=0, cpus=0, gpu=0))
        for key in usage:
            usage[key] += job[key]
    dominant = {p: max(u[k] / capacity[k] for k in u) for p, u in shares.items()}
    def key(j):
        aged = now - j["submitted"] >= aging_seconds
        return (0, j["submitted"], j["id"]) if aged else (
            1, dominant.get(j["project"], 0), j["submitted"], j["id"])
    return sorted(queued, key=key)


def reservation_time(head, active, capacity, config, now):
    if fits(head, active, capacity, config["max_jobs"]):
        return now
    def start(job):
        return job.get("started_mono", job.get("started"))
    deadlines = sorted({start(j) + j["max_seconds"] + config["cleanup_seconds"]
                        for j in active if start(j) is not None and j["max_seconds"] > 0})
    for deadline in deadlines:
        remaining = [j for j in active if start(j) is None or j["max_seconds"] == 0
                     or start(j) + j["max_seconds"] + config["cleanup_seconds"] > deadline]
        if fits(head, remaining, capacity, config["max_jobs"]):
            return max(now, deadline)
    return None


def choose(queued, active, capacity, config, now, reserved_id=None, monotonic_now=None):
    if not queued:
        return None, None, "queue empty"
    ordered = rank(queued, active, capacity, now, config["aging_seconds"])
    head = next((j for j in queued if j["id"] == reserved_id), ordered[0])
    if fits(head, active, capacity, config["max_jobs"]):
        return head, None, "reserved job fits"
    # Exclusive jobs form a drain barrier. No new workload can spoil their quiet window.
    if head["isolation"] != "shared":
        return None, head["id"], "draining for exclusive job"
    runtime_now = now if monotonic_now is None else monotonic_now
    deadline = reservation_time(head, active, capacity, config, runtime_now)
    if deadline is not None:
        for job in ordered:
            if job["id"] == head["id"] or job["isolation"] != "shared":
                continue
            if (job["max_seconds"] > 0 and
                runtime_now + job["max_seconds"] + config["cleanup_seconds"] <= deadline and
                fits(job, active, capacity, config["max_jobs"])):
                return job, head["id"], "bounded backfill before reserved start"
    return None, head["id"], "waiting for reserved resources"


def memory_fits(job, active, available_gb, reserve_gb):
    # Free RAM alone is unsafe: admitted processes may not have allocated yet.
    outstanding = sum(max(0, j["gb"] - j.get("memory_gb", 0)) for j in active)
    return job["gb"] + outstanding <= available_gb - reserve_gb
