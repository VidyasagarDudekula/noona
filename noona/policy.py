"""Pure admission policy. Resource hints never inspect workload content."""
import math

TERMINAL = {"succeeded", "failed", "cancelled", "skipped", "lost"}
ACTIVE = {"starting", "running", "stopping"}
DEFAULTS = dict(reserve_gb=12.0, reserve_gpu_gb=0.5, reserve_cpus=2.0, max_jobs=4,
                quiet_seconds=60.0, aging_seconds=300.0,
                cleanup_seconds=15.0, poll_seconds=2.0, log_mb=32,
                host_idle_percent=10.0, stop_over_gpu=1)
# X1: config.json is writable by any process of this account, so a key that
# loosens a safety check may only TIGHTEN against the built-in default, as the user policy may only
# tighten the owner's limits. "floor": a smaller value loosens; "ceiling": a larger value loosens.
#   reserve_gb         floor    RAM kept back from capacity and the MemAvailable gate (daemon set_capacity, gate)
#   reserve_gpu_gb     floor    memory kept free on a GPU with its own memory (daemon gate)
#   reserve_cpus       floor    CPUs kept back from capacity (daemon set_capacity)
#   quiet_seconds      floor    quiet window before a gpu/host-exclusive start (daemon gate)
#   cleanup_seconds    floor    stop grace counted in backfill deadlines (policy reservation_time, choose)
#   poll_seconds       floor    nvidia-smi call rate (daemon loop); a LARGER value cannot stretch the
#                               staleness limits either: they use at most the default (daemon stale_seconds)
#   max_jobs           ceiling  concurrent jobs (policy fits)
#   host_idle_percent  ceiling  CPU busy still called "idle", and the host-exclusive taint margin (daemon tick)
# Not safety keys: aging_seconds (order only), log_mb (log size).
TIGHTEN_ONLY = dict(reserve_gb="floor", reserve_gpu_gb="floor", reserve_cpus="floor", quiet_seconds="floor",
                    cleanup_seconds="floor", poll_seconds="floor",
                    max_jobs="ceiling", host_idle_percent="ceiling")


def host_defaults(separate_memory, total_gb, cpus=None):
    """DEFAULTS for this host. The 12 GiB kept back suits a host whose RAM is also the GPU's memory (a tenth of a
    DGX Spark). With a card that has its own memory it is a tenth of the RAM, at least 2 and at most 12 GiB:
    otherwise a 16 GiB machine could run almost nothing. CPUs likewise: an eighth, at most 2 (with 2 kept back a
    4-core machine ran one or two jobs, a 2-core machine none). And up to 16 jobs at once: there the memory of each
    job is read, so memory, CPUs and GPU share are the real limits; 4 would leave a big card half empty.
    Where the GPU shares the RAM no job is stopped for its GPU memory unless the owner says so in config.json: ending a
    job with much pinned memory has locked up a DGX Spark."""
    if not separate_memory:
        return dict(DEFAULTS, stop_over_gpu=0)
    if total_gb is None:
        return dict(DEFAULTS)
    return dict(DEFAULTS, reserve_gb=min(DEFAULTS["reserve_gb"], max(2.0, total_gb / 10)), max_jobs=16,
                reserve_cpus=min(DEFAULTS["reserve_cpus"], cpus / 8) if cpus else DEFAULTS["reserve_cpus"])


def tighten_only(config, defaults=DEFAULTS):
    """Replaces every loosening value in config with its default. Returns what was ignored."""
    ignored = []
    for key, direction in TIGHTEN_ONLY.items():
        value, default = config[key], defaults[key]
        if (value < default) if direction == "floor" else (value > default):
            config[key] = default
            ignored.append(dict(key=key, value=value, used=default,
                                why=f"config.json may only tighten {key} ({'raise' if direction == 'floor' else 'lower'} "
                                    f"it from the default {default:g}); the default is used"))
    return ignored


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


def undeclared_gpu(job):
    """A GPU job without a declared GPU memory. Submit refuses these, so it comes from an older release."""
    return bool(job.get("gpu")) and not job.get("gpu_gb")


def gpu_memory_gb(job):
    """Declared GPU memory of a job in GiB; infinite when a GPU job declares none. An older release
    had no limit on it, so no number, max_job_gpu_gb included, is known to be enough: nothing may be
    admitted beside such a job (fails closed)."""
    return math.inf if undeclared_gpu(job) else job.get("gpu_gb") or 0


def amount(job, key):
    """"mem" is a job's whole host-RAM claim where GPU memory is host RAM. With a card that has its own memory
    the capacity has no "mem" key, so it limits nothing (daemon.admission_capacity)."""
    if key == "mem":
        return job["gb"] + gpu_memory_gb(job)
    if key == "gpu_gb":  # gpu_peak_gb is only known for a GPU with its own memory
        return max(gpu_memory_gb(job), job.get("gpu_seen_gb") or 0, job.get("gpu_peak_gb") or 0)
    return job.get(key) or 0


CONTEXT_GB = 0.35  # what a CUDA program holds beside what its framework reports: 0.1-0.35 measured on two cards


def context_extra(jobs, covered_gb):
    """GPU memory kept for CUDA contexts that the declarations probably leave out (gpu_context_gb, set at submit unless
    earlier runs showed that the declaration covers everything). One of them may use covered_gb: what is left of the
    reserve beside memory in use outside noona. Four jobs that together declared the whole card were 1 GiB too many on
    an RTX 3090, and one of them died. A job alone pays nothing: what it forgets can only hurt itself."""
    if len(jobs) < 2:
        return 0.0
    extra = [max(0.0, (j.get("gpu_context_gb") or 0) - max(0.0, (j.get("gpu_peak_gb") or 0) - gpu_memory_gb(j)))
             for j in jobs]
    return sum(extra) - min(max(extra, default=0.0), covered_gb)


def fits(job, active, capacity, max_jobs):
    """A capacity key that is absent is unbounded (mem, gpu_gb: older callers pass gb/cpus/gpu only)."""
    return (len(active) < max_jobs and
            not any(conflict(job, other) for other in active) and
            all(amount(job, k) + sum(amount(j, k) for j in active) + (
                context_extra(active + [job], capacity.get("gpu_covered", math.inf)) if k == "gpu_gb" else 0)
                <= capacity.get(k, math.inf) + 1e-8
                for k in ("mem", "gb", "cpus", "gpu", "gpu_gb")))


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


def harmless(job, head, active, capacity, max_jobs):
    """True if this job, which uses no GPU, can never delay the head: with all that runs now there is still room for both
    in everything this job takes. What runs can only become less until the head starts, and whatever else is started in
    between has to pass the same test with this job counted. So its running time does not matter."""
    together = active + [job, head]
    return (not job["gpu"] and len(together) <= max_jobs and not conflict(job, head)
            and all(sum(amount(j, k) for j in together) <= capacity.get(k, math.inf) + 1e-8
                    for k in ("mem", "gb", "cpus") if amount(job, k)))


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
    # A job that is being stopped may take for ever (a process stuck in the kernel). Its place is the head's, but what
    # is left beside the two is free for others.
    staying = [j for j in active if not j.get("ending")]
    if len(staying) < len(active):
        for job in ordered:
            if (job["id"] != head["id"] and job["isolation"] == "shared" and fits(job, active, capacity, config["max_jobs"])
                    and fits(head, staying + [job], capacity, config["max_jobs"])):
                return job, head["id"], "fits beside the reserved job, which waits for a job to stop"
    # A model server may hold the card for days while a GPU job waits; what needs no GPU need not wait with it.
    for job in ordered:
        if (job["id"] != head["id"] and job["isolation"] == "shared" and fits(job, active, capacity, config["max_jobs"])
                and harmless(job, head, active, capacity, config["max_jobs"])):
            return job, head["id"], "takes nothing the reserved job waits for"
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


def held_gb(job):
    """N1: GiB a job's cgroup holds that the kernel cannot reclaim,
    memory.current minus the file LRUs and reclaimable slab (backend.reclaimable_bytes). Those are left
    out because MemAvailable already counts them as available; counting it here too would count
    it twice, and its leaving would look like a GPU allocation. None = unknown (N2): callers then
    err safe. A job dict without the field (policy-level callers) falls back to memory_gb."""
    if "memory_held_gb" in job:
        return job["memory_held_gb"]
    return job.get("memory_gb", 0)


def unmanaged_available(active, available_gb):
    """MemAvailable plus the non-reclaimable cgroup memory of every active job: what would be
    available if no job had charged memory. GPU memory is host RAM here but is NOT charged to a
    cgroup, so a GPU allocation lowers this value; a job's own CPU memory (charged) does not, and
    page cache moving into or out of a job's cgroup does not either (N1).
    None when any active job's memory is unknown (N2)."""
    held = [held_gb(j) for j in active]
    if any(h is None for h in held):
        return None
    return available_gb + sum(held)


LOADED_FRACTION = 0.8  # a GPU job seen to hold this much of its declared GPU memory has done its loading
LOADING_SECONDS = 600.0  # and one that never gets there keeps other GPU jobs waiting for at most this long


def gpu_left(active, available_gb):
    """INTERIM GUARD until C2/B3 (X2, G2). [(job, GiB)] for every active GPU job: the
    declared GPU memory it has not yet been seen to take, for its whole life (no time window).

    A job records unmanaged_available() at its start; a fall since then is taken to be its allocation.
    The host does not say which job took memory, and a job may take more than it declared: B (declared 40)
    taking 70 looks like B's 40 plus A's 30 while A has taken nothing. So when the next GPU job starts,
    the daemon stores what the earlier ones have left (gpu_left_gb), and later falls never lower that.
    A rise does raise it again: what looked like the job's allocation may have been another program's.
    No credit at all, the job counts whole: with no recorded value (N2: started while some job's memory
    was unknown and not yet given a late base), while any active job's memory is unknown (N2), and when
    more than one job has nothing stored (records from another version).

    Remaining hole, documented: memory taken outside noona, or by an earlier GPU job growing, after a GPU
    job starts is mistaken for that job's allocation. Only a per-process GPU memory
    reading can tell them apart (B4/C2).
    Errs safe: memory freed after a start (an earlier job or another program ending) makes the job look
    less allocated, so it is held longer, never admitted early. If another GPU job starts then, that is
    stored and stays until the job ends, also when jobs simply end in the order they came: a long-running
    job can be counted higher than it is. Page cache entering or leaving a
    job's cgroup is neutral (N1: unmanaged_available counts only non-reclaimable memory).
    A GPU job with no declared GPU memory has infinitely much left (gpu_memory_gb)."""
    now_value = unmanaged_available(active, available_gb)
    jobs = [j for j in active if j.get("gpu")]
    unstored = [j for j in jobs if j.get("gpu_left_gb") is None]
    result = []
    for job in jobs:
        declared, stored = gpu_memory_gb(job), job.get("gpu_left_gb")
        base = job.get("unmanaged_available_at_start")
        if base is None or now_value is None or (stored is None and len(unstored) > 1):
            left = declared
        else:
            left = max(stored or 0.0, declared - max(0.0, base - now_value))
        result.append((job, left))
    return result


def gpu_outstanding(active, available_gb):
    """GiB of declared GPU memory still to be taken by the active jobs (gpu_left)."""
    return sum(left for _, left in gpu_left(active, available_gb))


def gpu_loading(active, available_gb, now):
    """[(job, GiB left)]: the shared GPU jobs still loading; other shared GPU jobs wait for them. Not needed for
    safety (gpu_left is): a job that starts while another loads fixes the other's memory as "left" for
    good, so waiting a little keeps that memory usable. Hence the time limit."""
    return [(j, left) for j, left in gpu_left(active, available_gb)
            if j["isolation"] == "shared" and j.get("gpu_left_gb") is None
            and left > (1 - LOADED_FRACTION) * gpu_memory_gb(j)
            and j.get("started_mono") is not None and now - j["started_mono"] < LOADING_SECONDS]


def gpu_memory_fits(job, active, usable_gb, unlisted_gb, reserve_gb):
    """The memory gate of a GPU with its own memory. Nothing is guessed from host RAM: every active job counts with
    what it declared, or with the most its processes were ever seen to hold if that is more (any job, also one that
    asked for no GPU): it may take that again. unlisted_gb is in use by no listed process; the reserve is there for a little of it. No job has to wait for another one to load."""
    claims = sum(amount(j, "gpu_gb") for j in active)
    extra = context_extra(active + [job], max(0.0, reserve_gb - unlisted_gb))
    return gpu_memory_gb(job) + claims + extra + max(unlisted_gb, reserve_gb) <= usable_gb + 1e-8


OVER_GB, OVER_PART = 0.75, 0.05  # over by less than this is an honest mistake (a CUDA context is 0.3-0.6 GiB)


def job_to_stop(active, usable_gb, unlisted_gb):
    """A GPU with its own memory: (job, GiB missing) if a job took so much more than it declared that what the others
    declared and have not taken yet is no longer free, else None. The one furthest over its declaration goes. Without
    this the next one to allocate dies, usually the job that kept to its word. Never a job inside its declaration, and
    nobody while the others still have their room. What a job that is already being stopped holds counts as free, so
    one stop is not followed by another before its memory is back; but not for ever (`stuck`, set by the daemon)."""
    if any(undeclared_gpu(j) for j in active):  # from an older release: nobody knows what it was promised
        return None
    seen = {j["id"]: j.get("gpu_seen_gb") or 0 for j in active}
    staying = [j for j in active if j["state"] != "stopping" and not j.get("ending")]
    over = {j["id"]: seen[j["id"]] - gpu_memory_gb(j) for j in staying}
    takers = [j for j in staying if over[j["id"]] > max(OVER_GB, OVER_PART * gpu_memory_gb(j))]
    if not takers:
        return None
    worst = max(takers, key=lambda j: over[j["id"]])
    promised = sum(max(0.0, -gb) for gb in over.values())
    held = sum(seen[j["id"]] for j in active if j in staying or j.get("stuck"))
    free = max(0.0, usable_gb - unlisted_gb - held)
    return (worst, promised - free) if promised > free + 0.25 else None


def shared_job_to_stop(active, seen, available_gb, reserve_gb):
    """job_to_stop() where GPU memory is host RAM (DGX Spark): (job, GiB short) if a job holds more GPU memory than it
    declared and what the other jobs declared and have not taken yet, plus the reserve, is no longer available. seen:
    {job id: GiB its processes hold}. No cgroup limit covers this memory, so nothing else would stop the job, and the
    next one to allocate fails, or the machine runs out. Never a job inside its declaration."""
    if any(undeclared_gpu(j) for j in active):
        return None
    staying = [j for j in active if j["state"] != "stopping" and not j.get("ending")]
    over = {j["id"]: seen.get(j["id"], 0) - gpu_memory_gb(j) for j in staying}
    takers = [j for j in staying if over[j["id"]] > max(OVER_GB, OVER_PART * gpu_memory_gb(j))]
    if not takers:
        return None
    worst = max(takers, key=lambda j: over[j["id"]])
    coming = sum(seen.get(j["id"], 0) for j in active if j not in staying and not j.get("stuck"))
    owed = sum(max(0, gpu_memory_gb(j) - seen.get(j["id"], 0)) for j in staying if j is not worst)
    short = owed + reserve_gb - available_gb - coming
    return (worst, short) if short > 0 else None


def memory_fits(job, active, available_gb, reserve_gb, separate_memory=False):
    # Free RAM alone is unsafe: admitted processes may not have allocated yet. A job's CPU memory
    # is outstanding until its cgroup shows it as non-reclaimable (N1: page cache in a job's cgroup
    # is also in MemAvailable, so it does not count as taken); its GPU memory until the host is seen
    # to lose it. A job whose memory is unknown (N2) counts its whole gb.
    outstanding = 0
    for j in active:
        held = held_gb(j)
        outstanding += j["gb"] if held is None else max(0, j["gb"] - held)
    if separate_memory:  # the GPU's memory is not host RAM: gpu_memory_fits() is its gate
        return job["gb"] + outstanding <= available_gb - reserve_gb
    outstanding += gpu_outstanding(active, available_gb)
    return job["gb"] + gpu_memory_gb(job) + outstanding <= available_gb - reserve_gb


def job_cpu_list(cpu_count, avoid):
    """CPUAffinity= for job units: every CPU except `avoid`, the CPU of the kernel thread that pings
    the hardware watchdog (watchdogd, a single real-time thread). A job's exit work (driver teardown,
    unpinning pinned memory) runs on the job's own CPU; on PREEMPT(none) a long loop there holds
    the ping and the 10 s watchdog resets the host. None = no affinity (unknown CPU, or no CPU left).
    Affinity is advisory: a job may widen it itself (cpuset is not delegated to the user manager)."""
    if avoid is None or cpu_count < 2 or not 0 <= avoid < cpu_count:
        return None
    ranges = [(0, avoid - 1), (avoid + 1, cpu_count - 1)]
    return ",".join(f"{a}" if a == b else f"{a}-{b}" for a, b in ranges if a <= b)
