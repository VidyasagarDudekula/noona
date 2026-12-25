import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import socket as socket_module
import socketserver
import struct
import subprocess
import threading
import time
import uuid

from . import limits as limits_module
from .backend import GIB, Systemd, Telemetry, atomic_json, dropin_affinity, sync_directory
from .policy import ACTIVE, CONTEXT_GB, DEFAULTS, TERMINAL, choose, fits, memory_fits, rank, tighten_only, unmanaged_available, validate
from .policy import OVER_GB, OVER_PART, gpu_left, gpu_loading, gpu_memory_fits, gpu_memory_gb, host_defaults, job_cpu_list, job_to_stop, shared_job_to_stop, undeclared_gpu
from .store import Store

# Telemetry (nvidia-smi) never runs under the scheduler lock. One sampler thread makes the
# calls, one at a time: a call stuck in the driver cannot be killed, so none is stacked on it.
TELEMETRY_WAIT_SECONDS = 2.0  # a tick waits this long, lock released, for the sample it asked for
BYPASS_WINDOWS = (300.0, 1200.0, 14400.0)  # seconds; see Scheduler.pass_blocked
HISTORY_RUNS = 5              # a smaller --gpu-gb is suggested only after this many good runs of the same command
PLATEAU_GB, PLATEAU_SECONDS = 1.0, 90.0  # Scheduler.settled
STUCK_SECONDS = 30.0          # systemd kills after 10 s; a job still there now may never give its memory back
QUIET_TRY, ASIDE = 1800.0, 14400.0  # seconds; Scheduler.exclusive_aside
GROWING_SECONDS = 60.0        # GPU with its own memory: no GPU start this soon after a job outgrew its --gpu-gb
SUBMIT_WAIT_SECONDS = 3.0     # a submit waits this long for the first sample (host capacity)
# Kernel crash records: only the entry NAMES (epoch seconds) are read, never the root-only files.
PSTORE_DIR = Path("/var/lib/systemd/pstore")
CLEAN_MARKER = "clean-shutdown"
USER_UNITS = Path.home() / ".config/systemd/user"
RELEASE_HOW = ("Lifting safe mode is the owner's decision. Agents: stop and ask the owner. "
               "Owner: run `noona release --yes` in a terminal.")  # N6
# N5: ops whose sender is recorded (SO_PEERCRED and command line); the queue is shared by agents.
ATTRIBUTED_OPS = ("release", "pause", "resume", "cancel")
# X3: a clean-shutdown record counts only if written this close to the end of its boot, as the
# journal records it. An orderly reboot stops the daemon 2-3 s before the journal's last entry
# (boots of 2026-12-16 10:34 and 11:01); a manual `systemctl --user stop noona` long before the
# host went down is not evidence that the host went down cleanly.
CLEAN_MARKER_MAX_AGE_SECONDS = 120.0
JOURNAL_LIST_BOOTS = ["journalctl", "--list-boots", "--no-pager", "-o", "json"]  # a read (adm group)


def journal_boot_ends(command=None, timeout=20):
    """{boot id without dashes: wall time of that boot's last journal entry}. Raises OSError when
    the journal cannot be read. Tests replace this function: it starts a process."""
    try:
        done = subprocess.run(command or JOURNAL_LIST_BOOTS, capture_output=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise OSError(f"journalctl --list-boots failed: {type(exc).__name__}: {exc}") from exc
    if done.returncode != 0:
        raise OSError(f"journalctl --list-boots exited {done.returncode}: "
                      f"{done.stderr.decode(errors='replace').strip()[:300]}")
    if not done.stdout.lstrip().startswith(b"["):  # older systemd lists the boots as text only
        return journal_boot_ends_from_text(done.stdout.decode(errors="replace"), timeout)
    try:
        boots = json.loads(done.stdout)
        return {b["boot_id"].replace("-", ""): b["last_entry"] / 1e6 for b in boots}
    except (ValueError, TypeError, KeyError) as exc:
        raise OSError(f"journalctl --list-boots output not understood: {type(exc).__name__}: {exc}") from exc


def journal_boot_ends_from_text(text, timeout):
    """The same from the text list: the last entry of each of the latest ten boots is asked for."""
    ends = {}
    for boot in re.findall(r"\b[0-9a-f]{32}\b", text)[-10:]:
        try:
            done = subprocess.run(["journalctl", "-b", boot, "-n", "1", "--no-pager", "-q", "-o", "json"],
                                  capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
            ends[boot] = int(json.loads(done.stdout)["__REALTIME_TIMESTAMP"]) / 1e6
        except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
            continue  # the caller treats a boot that is not listed as an unclean end
    if not ends:
        raise OSError("journalctl --list-boots output not understood")
    return ends


def peer_of(connection):
    """X4: who is on the other end of a Unix socket connection (SO_PEERCRED) and its command line."""
    try:
        pid, uid, gid = struct.unpack("3i", connection.getsockopt(
            socket_module.SOL_SOCKET, socket_module.SO_PEERCRED, struct.calcsize("3i")))
    except (OSError, AttributeError, struct.error) as exc:
        return dict(error=f"no peer credentials: {type(exc).__name__}: {exc}")
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()[:4096]
        cmdline = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
    except OSError as exc:
        cmdline = f"unreadable: {type(exc).__name__}: {exc}"
    return dict(pid=pid, uid=uid, gid=gid, cmdline=cmdline)


def sender(peer):
    """X4/N5: the recorded sender of an attributed op; a direct call inside the daemon has no socket."""
    return peer or dict(note="not sent over the socket (in-process call)")


PROC_DIR = Path("/proc")


def watchdog_cpu(proc=None):
    """The CPU the kernel thread "watchdogd" (which pings the SBSA hardware watchdog) last ran on:
    field 39 of /proc/<pid>/stat. Reads /proc only; None if not found or unreadable."""
    proc = Path(proc or PROC_DIR)
    try:
        pids = sorted(int(name) for name in os.listdir(proc) if name.isdigit())
    except OSError:
        return None
    for pid in pids:
        try:
            if (proc / str(pid) / "comm").read_text().strip() != "watchdogd":
                continue
            fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
            return int(fields[36])  # fields after "(comm)" start at field 3, so field 39 is index 36
        except (OSError, IndexError, ValueError):
            continue
    return None


def workload_key(cwd, argv):
    return hashlib.sha256(json.dumps([cwd, argv]).encode()).hexdigest()[:32]


def no_sample():
    return dict(gpu_ok=False, gpu_error="no telemetry sample yet", external_pids=[],
                gpu_util=None, cpu_busy_percent=None, available_gb=0.0)


class Scheduler:
    def __init__(self, home, policy_path=None):
        self.home = Path(home)
        self.store = Store(home)
        self.telemetry = Telemetry()
        # A GPU with its own memory (backend.separate_gpu_memory) is budgeted apart from host RAM.
        self.separate_memory = getattr(self.telemetry, "separate_memory", False)
        self.gpu_usable = None  # GiB on such a GPU, from the first good sample
        self.gpu_outside = 0.0  # GiB of it that something outside noona keeps in use (read_gpu_use)
        self.last_end_mono = -math.inf
        self.taker_seen = (None, None)  # stop_memory_taker: job id found on the last reading, that reading's time
        self.load_seen = {}  # settled(): job id -> (GiB it was seen to take, since when no more)
        self.blocked = None  # (job id, window start, window number) while live conditions block the head (pass_blocked)
        self.last_unmanaged = None  # settle_leftovers
        self.job_error = None  # reconcile(): a job that could not be checked, shown in status
        self.ending_since = {}  # reconcile_one(): job id -> since when it is being stopped
        self.aside = None  # exclusive_aside(): (job id, since when it is blocked)
        limit_defaults = limits_module.SEPARATE_MEMORY_DEFAULTS if self.separate_memory else limits_module.DEFAULTS
        # Owner limits are read once, at start (guide Q2). An invalid policy does not stop the daemon:
        # submits are refused and admissions held, while status/cancel keep answering (guide Q1).
        self.policy_path = policy_path or limits_module.SYSTEM_PATH
        try:
            self.limits = limits_module.load_limits(self.policy_path, self.home / "policy.json",
                                                     defaults=limit_defaults)
            self.limits_error = None
        except limits_module.LimitsError as exc:
            self.limits = dict(limits=dict(limit_defaults),
                               source={k: "default" for k in limits_module.DEFAULTS}, notes=[])
            self.limits_error = str(exc)
        self.backend = Systemd(home)
        # Owner proposal 2 (2026-12-20): keep jobs off the CPU that pings the hardware watchdog.
        self.watchdog_cpu = watchdog_cpu()
        self.backend.cpu_affinity = job_cpu_list(os.cpu_count() or 1, self.watchdog_cpu)
        if self.backend.cpu_affinity is None:
            print("watchdogd CPU not found: job units get no CPUAffinity", flush=True)
        self.condition = threading.Condition(threading.RLock())
        host = self.read_host()  # /proc only, no driver call
        defaults = host_defaults(self.separate_memory, host and host["total_gb"], host and host["cpus"])
        self.config = dict(defaults)
        path = self.home / "config.json"
        if path.exists():
            supplied = json.loads(path.read_text())
            if set(supplied) - set(DEFAULTS):
                raise ValueError("unknown configuration keys")
            self.config.update(supplied)
        for key, value in self.config.items():
            if (isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
                    or value < 0):
                raise ValueError(f"invalid configuration: {key}")
        if self.config["max_jobs"] < 1:
            raise ValueError("max_jobs >= 1 required")
        # X1: a safety key may only tighten (policy.TIGHTEN_ONLY). A loosening value is ignored, the
        # default used, and the fact shown in status (config_ignored) and the daemon's log.
        self.config_ignored = tighten_only(self.config, defaults)
        for item in self.config_ignored:
            print(f"config.json: {item['key']}={item['value']!r} ignored: {item['why']}", flush=True)
        self.telemetry.ask_shared_memory = bool(self.config["stop_over_gpu"])
        self.clock = time.monotonic
        self.capacity = None
        self.host_fresh = False
        self.sample = no_sample()
        if host is not None:
            self.sample.update(host)
            problem = self.set_capacity(host)
            if problem:
                raise ValueError(problem)
        self.latest_sample = self.sample_mono = self.sample_error = None
        self.last_call_real = None  # time.monotonic() at the start of the latest GPU call
        self.call_mono = self.call_wall = self.call_real = None
        self.sample_requested = self.sample_done = 0
        self.sample_groups = []
        self.sample_wake = threading.Event()
        self.closing = False
        self.loop_thread = None
        self.last_tick_mono = None  # time of the last tick that finished without an error
        self.heartbeat_lock = threading.Lock()  # orders the loop's writes and close()'s last one
        self.heartbeat_stopped = False
        # N3: an explicit operation (submit, cancel, pause, resume, release) bumps tick_requests, which
        # wakes the loop for a tick that starts no GPU call and waits on no telemetry. Other notifies
        # (a finished GPU call, a job ending) do not wake it.
        self.tick_requests = self.tick_requests_seen = 0
        self.reserved = self.store.meta("reserved")
        self.paused = self.store.meta("paused") or False
        self.gpu_quiet_since = None
        self.disturbed = {}  # isolation -> (what last broke its quiet window, HH:MM)
        self.host_quiet_since = None
        self.last_error = None
        self.last_monitor_mono = time.monotonic()
        self.legacy = []
        self.boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.unsettled = [j for j in self.store.leftovers_pending() if j.get("boot") == self.boot]
        for job in self.store.unfinished():
            if job["state"] in ACTIVE and job["isolation"] != "shared":
                self.taint(job, "scheduler monitoring interrupted")
        self.warnings = []
        self.check_affinity_dropins()
        self.safe_mode = self.store.meta("safe_mode") or None  # persists until an explicit release
        self.detect_unclean_end()
        self.started_mono = time.monotonic()  # after the start-up checks: reading the journal may take 20 s
        self.sampler_thread = threading.Thread(target=self.sampler, daemon=True, name="noona-telemetry")
        self.sampler_thread.start()
        with self.condition:
            self.request_sample()

    def check_affinity_dropins(self):
        """G5: warn if a drop-in gives jobs the watchdogd CPU back. Nothing is changed: the files are the owner's."""
        if self.watchdog_cpu is None:
            return
        try:
            cpus, files = dropin_affinity(USER_UNITS)
        except (OSError, ValueError) as exc:
            text = f"cannot check the CPUAffinity drop-ins of job units: {exc}"
        else:
            if self.watchdog_cpu not in cpus:
                return
            text = (f"jobs may run on CPU {self.watchdog_cpu}, which feeds the hardware watchdog: {', '.join(files)} "
                    f"allows it, and systemd adds that to the daemon's own CPU list. Update or remove that file")
        self.warnings.append(dict(time=time.time(), warning=text))
        print(text, flush=True)

    def detect_unclean_end(self):
        """B6, owner decision 5. Unclean REBOOT with a job running: safe mode. A daemon that died
        within the same boot: warning only. Unclean = no clean-shutdown record from the last stop,
        or a kernel crash record dated after the last daemon start (guide Q5)."""
        previous_start = self.store.meta("daemon_started")
        marker = self.home / CLEAN_MARKER
        clean = marker.exists()
        try:
            record = json.loads(marker.read_text()) if clean else None
        except (OSError, ValueError):
            record = "unreadable"
        marker.unlink(missing_ok=True)
        self.store.meta("daemon_started", time.time())
        active = [j for j in self.store.unfinished() if j["state"] in ACTIVE]
        rebooted = [j for j in active if j.get("boot") != self.boot]
        previous_boot = self.store.meta("daemon_boot")
        # Nothing ran, but heavy jobs waited: after a crash those must not start by themselves either.
        waiting = previous_boot not in (None, self.boot) and any(
            j["state"] == "queued" and (j["gpu"] > 0 or j["gb"] > self.big_gb()) for j in self.store.unfinished())
        if rebooted or waiting:
            since = previous_start or min((j.get("started") or 0 for j in rebooted), default=0)
            crashes = self.crash_records_after(since)
            why = [] if clean else ["the daemon left no clean-shutdown record"]
            if clean and not crashes:
                stale = self.marker_not_at_boot_end(record)  # X3
                if stale:
                    why.append(stale)
            if crashes:
                why.append(f"kernel crash record(s) {crashes} in {PSTORE_DIR}")
            if why:
                self.enter_safe_mode(rebooted, "; ".join(why))
        elif active and not clean:
            text = "daemon restarted without a clean shutdown within the same boot; no hold"
            self.warnings.append(dict(time=time.time(), warning=text, jobs=[j["id"] for j in active]))
            for job in active:
                self.store.update(job, "warning")
        self.store.meta("daemon_boot", self.boot)  # last: if the daemon dies before the hold is stored, the next start sees the reboot

    def marker_not_at_boot_end(self, record):
        """X3. None if the clean-shutdown record was written within CLEAN_MARKER_MAX_AGE_SECONDS of
        the last journal entry of its boot (the daemon was stopped as that boot ended), otherwise
        why it does not count. Fails closed: a journal that cannot be read means unclean."""
        if not isinstance(record, dict) or not isinstance(record.get("time"), (int, float)) \
                or not isinstance(record.get("boot"), str):
            return f"the clean-shutdown record is unreadable ({record!r:.100})"
        try:
            ends = journal_boot_ends()
        except OSError as exc:
            return (f"cannot tell whether the clean-shutdown record was written as the previous boot ended: "
                    f"journal unreadable ({exc}); treated as unclean")
        boot = record["boot"].replace("-", "")
        if boot not in ends:
            return (f"the clean-shutdown record names boot {record['boot']}, which the journal does not list; "
                    f"treated as unclean")
        gap = ends[boot] - record["time"]
        if gap > CLEAN_MARKER_MAX_AGE_SECONDS:
            return (f"the daemon was stopped {gap:.0f} s before its boot's last journal entry (limit "
                    f"{CLEAN_MARKER_MAX_AGE_SECONDS:g} s): stopped by hand while its jobs ran on, then the host "
                    f"went down without stopping it")
        return None

    def crash_records_after(self, since):
        try:
            names = os.listdir(PSTORE_DIR)
        except FileNotFoundError:
            return []
        except OSError as exc:
            self.warnings.append(dict(time=time.time(), warning=f"cannot list {PSTORE_DIR}: {exc}"))
            return []
        return sorted(n for n in names if n.isdigit() and int(n) > since)

    def enter_safe_mode(self, crashed, why):
        keys = sorted({workload_key(j["cwd"], j["argv"]) for j in crashed})
        self.safe_mode = dict(since=time.time(), release=RELEASE_HOW, workload_keys=keys,
                              crashed=[j["id"] for j in crashed],
                              reason=f"unclean reboot with {len(crashed)} job(s) running: {why}. GPU jobs, jobs "
                                     f"over {self.big_gb():g} GiB and jobs sharing a crashed job's workload "
                                     f"are held; small CPU jobs run")
        self.store.meta("safe_mode", self.safe_mode)
        for job in crashed:
            self.store.update(job, "quarantined", quarantined=True,
                              quarantine_reason="running when the host went down uncleanly; not restarted")
        for job in self.store.unfinished():
            if job["state"] == "queued" and workload_key(job["cwd"], job["argv"]) in keys:
                self.quarantine(job)

    def quarantine(self, job):
        if not job.get("quarantined"):
            self.store.update(job, "quarantined", quarantined=True,
                              quarantine_reason="same workload (cwd + argv) as a job running at the unclean reboot")

    def big_gb(self):
        # "Big" is the owner's gb > 16, the same line as the session rule (decisions 5 and 7).
        threshold = self.limits["limits"]["session_required_over_gb"]
        return 16.0 if threshold is None else threshold

    def safe_mode_hold(self, job):
        """Returns why a queued job is held in safe mode, or None if it may run."""
        if workload_key(job["cwd"], job["argv"]) in self.safe_mode["workload_keys"]:
            self.quarantine(job)
            return "quarantined: " + self.store.get(job["id"])["quarantine_reason"] + f"; {RELEASE_HOW}"
        if job["gpu"] > 0 or job["gb"] > self.big_gb():
            return f"safe mode after an unclean reboot: GPU and big jobs held. {RELEASE_HOW}"
        return None

    def release_safe_mode(self, peer=None):
        """X4: under one account the release cannot be restricted, but it is recorded: who sent it
        (SO_PEERCRED pid/uid/gid and the sender's command line), on every released job, in the
        store (meta "releases", kept across restarts) and in status (last_release)."""
        by = sender(peer)
        released = []
        for job in self.store.unfinished():
            if job.get("quarantined"):
                self.store.update(job, "released", quarantined=False, quarantine_released=time.time(),
                                  released_by=by)
                released.append(job["id"])
        was = self.safe_mode
        self.safe_mode = None
        self.store.meta("safe_mode", False)
        entry = dict(time=time.time(), released_by=by, released=released, safe_mode_was=was)
        self.store.meta("releases", ((self.store.meta("releases") or []) + [entry])[-50:])
        print(f"safe mode released by {json.dumps(by)}; jobs {released}", flush=True)
        self.condition.notify_all()
        return dict(released=released, safe_mode_was=was, released_by=by)

    def quarantined_jobs(self):
        crashed = set((self.safe_mode or {}).get("crashed", []))
        return [dict(id=j["id"], name=j["name"], state=j["state"], why=j.get("quarantine_reason"))
                for j in self.store.all() if j.get("quarantined") and (j["id"] in crashed or j["state"] == "queued")]

    def mark_clean_shutdown(self):
        atomic_json(self.home / CLEAN_MARKER, dict(boot=self.boot, time=time.time()))

    def admission_capacity(self):
        """Host capacity (on paper, no readings) combined with the owner's totals."""
        limit = self.limits["limits"]
        capacity = dict(self.capacity, mem=self.capacity["gb"])  # mem = gb + gpu_gb of every job
        if limit["max_total_gb"] is not None:
            capacity["gb"] = min(capacity["gb"], limit["max_total_gb"])
        if limit["max_total_gpu_gb"] is not None:
            capacity["gpu_gb"] = limit["max_total_gpu_gb"]
        if self.separate_memory:
            del capacity["mem"]
            if self.gpu_usable is not None:  # unknown: gate() holds GPU jobs and says why
                room = max(0.0, self.gpu_usable - max(self.config["reserve_gpu_gb"], self.gpu_outside))
                capacity["gpu_gb"] = min(capacity.get("gpu_gb", math.inf), room)
                capacity["gpu_covered"] = max(0.0, self.config["reserve_gpu_gb"] - self.gpu_outside)
        return capacity

    def gpu_room(self):
        return max(0.0, self.gpu_usable - self.config["reserve_gpu_gb"])

    def explain(self, job, reason):
        """Why a queued job waits. Written only when it changed: a write is synced to disk, and with hundreds of waiting
        jobs one per job and tick would leave the daemon no time for anything else."""
        if job.get("reason") != reason:
            self.store.update(job, reason=reason)

    def too_big_for_card(self, job):
        """Why a queued job cannot start even with no other job on the card, or None. Only for a GPU with its own
        memory. Such a job must not become the reserved head: it would hold up every other job, CPU jobs too."""
        if not self.separate_memory:
            return None
        if job["isolation"] != "shared" and self.sample["gpu_ok"] and self.sample["gpu_util"] is None:
            return ("held: this GPU does not report how busy it is, so noona cannot promise an undisturbed measurement. "
                    "Cancel it and submit it again with --isolation shared")
        if not job["gpu"] or self.gpu_usable is None or self.capacity is None:
            return None
        room = min(self.gpu_room(), self.limits["limits"]["max_total_gpu_gb"] or math.inf)
        if job["gpu_gb"] > room + 1e-8:
            return (f"held: it asks for {job['gpu_gb']:g} GiB of GPU memory and {room:.2f} GiB is the most a job can get "
                    "here now. Cancel it and submit it again with a smaller --gpu-gb")
        if not gpu_memory_fits(job, [], self.gpu_usable, self.gpu_outside, self.config["reserve_gpu_gb"]):
            return (f"held: it asks for {job['gpu_gb']:g} of the card's {self.gpu_usable:.1f} GiB, but {self.gpu_outside:.1f} GiB is "
                    "used outside noona (a display, for example). It starts when that is free; other jobs go on")
        return None

    def check_limits(self, spec):
        limit, source = self.limits["limits"], self.limits["source"]

        def over(key, value, what):
            if limit[key] is not None and value > limit[key] + 1e-9:
                raise ValueError(f"{what} {value:g} GiB exceeds {key}={limit[key]:g} ({source[key]} policy); "
                                 f"request at most {limit[key]:g}, or ask the owner to change the limit")
        over("max_job_gb", spec["gb"], "gb")
        over("max_total_gb", spec["gb"], "gb")
        if spec["gpu"] > 0:
            over("max_gpu_job_cpu_gb", spec["gb"], "gb (CPU + cache) of a GPU job")
            over("max_job_gpu_gb", spec["gpu_gb"], "gpu_gb")
            over("max_total_gpu_gb", spec["gpu_gb"], "gpu_gb")

    def poll_for_limits(self):
        """X1: a poll_seconds raised above the default must not stretch the staleness limits."""
        return min(self.config["poll_seconds"], DEFAULTS["poll_seconds"])

    def stale_seconds(self):
        return max(5.0, 3 * self.poll_for_limits())

    def read_host(self):
        """Fresh /proc reading (MemTotal, MemAvailable, CPU), or None if the telemetry has no host()."""
        host = getattr(self.telemetry, "host", None)
        return host() if host else None

    def gpu_call(self):
        # The real Telemetry's gpu() makes only the two nvidia-smi queries. A telemetry without gpu()
        # (the tests' fakes) is sampled whole; host() then replaces its host fields in the tick.
        return getattr(self.telemetry, "gpu", None) or self.telemetry.sample

    def request_sample(self):
        """Under the lock. Returns the call's number, or None while a call is outstanding."""
        if self.sample_requested > self.sample_done or not self.sampler_thread.is_alive():
            return None
        self.sample_requested += 1
        self.sample_wake.set()
        return self.sample_requested

    def sampler(self):
        """Never dies: any error is recorded and the bookkeeping that frees the next call always runs."""
        while True:
            try:
                self.sample_wake.wait()
                self.sample_wake.clear()
                if self.closing:
                    return
                with self.condition:
                    number, groups = self.sample_requested, list(self.sample_groups)
                    self.call_mono, self.call_wall, self.call_real = self.clock(), time.time(), time.monotonic()
                    self.last_call_real = self.call_real
                try:
                    sample, error = self.gpu_call()(groups), None
                except Exception as exc:
                    sample, error = None, f"{type(exc).__name__}: {exc}"
                with self.condition:
                    try:
                        if sample is not None:
                            # Age counts from the call's start, so a late answer is not taken as fresh.
                            self.latest_sample, self.sample_mono = sample, self.call_mono
                            self.gpu_usable = sample.get("gpu_usable_gb", self.gpu_usable)
                            if self.capacity is None:
                                error = self.set_capacity(sample) or error
                    except Exception as exc:
                        error = f"telemetry sample rejected: {type(exc).__name__}: {exc}"
                    finally:
                        self.sample_error = error
                        self.sample_done = number
                        self.call_mono = self.call_wall = self.call_real = None
                        self.condition.notify_all()
            except Exception as exc:  # last resort; the line above already covers the expected paths
                with self.condition:
                    self.sample_error = f"sampler error: {type(exc).__name__}: {exc}"
                    self.sample_done = self.sample_requested
                    self.call_mono = self.call_wall = self.call_real = None
                    self.condition.notify_all()
                time.sleep(1)

    def set_capacity(self, sample):
        capacity = dict(gb=sample["total_gb"] - self.config["reserve_gb"],
                        cpus=sample["cpus"] - self.config["reserve_cpus"], gpu=100)
        if min(capacity.values()) <= 0:
            return "host reserves leave no capacity"
        self.capacity = capacity
        return None

    def refresh_telemetry(self, min_call_gap=0.0):
        """First thing in a regular tick: ask for a sample (or keep the one outstanding) and wait
        for it with the lock released, at most TELEMETRY_WAIT_SECONDS from the call's start, so a
        call stuck for longer costs no further waiting. An explicit operation arriving meanwhile
        ends the wait at once: a cancel must never wait on telemetry (N3). Nothing has been read
        yet, so no job record read before the wait can go stale. min_call_gap: start no new call
        sooner than this after the previous call started (the loop passes poll_seconds)."""
        recent = self.last_call_real is not None and time.monotonic() - self.last_call_real < min_call_gap
        number = (None if recent else self.request_sample()) or self.sample_requested
        pending_for = 0.0 if self.call_real is None else time.monotonic() - self.call_real
        deadline = time.monotonic() + max(0.0, TELEMETRY_WAIT_SECONDS - pending_for)
        requests = self.tick_requests
        while (self.sample_done < number and self.tick_requests == requests and not self.closing
               and time.monotonic() < deadline):
            self.condition.wait(max(0.0, deadline - time.monotonic()))

    def request_tick(self):
        """Under the lock: an explicit operation wants a tick now (N3)."""
        self.tick_requests += 1
        self.condition.notify_all()

    def close(self):
        """Stop the loop and the sampler (serve() on exit, tests). Waits on no telemetry call:
        a sampler inside a call ends when the call returns."""
        self.closing = True
        self.sample_wake.set()
        if self.condition.acquire(timeout=1):
            try:
                self.condition.notify_all()
            finally:
                self.condition.release()
        self.write_heartbeat("stopped")

    def telemetry_health(self):
        """GPU telemetry health. Host data (/proc) is read fresh in every tick: host_fresh."""
        age = None if self.sample_mono is None else self.clock() - self.sample_mono
        alive = self.sampler_thread.is_alive()
        error = self.sample_error if alive else "sampler dead: " + (self.sample_error or "thread ended")
        return dict(healthy=alive and age is not None and age <= self.stale_seconds(), age_seconds=age,
                    stale_after_seconds=self.stale_seconds(), sampler_alive=alive,
                    call_outstanding_since=self.call_wall if alive else None, error=error,
                    host_fresh=self.host_fresh)

    def settle_late_bases(self, active):
        """N2: a GPU job that started while some job's memory was unreadable has no base for
        policy.gpu_outstanding(). Set it at the first tick where the value is known and the host
        reading is fresh (base_late=True). A fall measured from that later point sees only what
        was allocated after it, so it credits at most that: the job is held longer, never admitted
        early. Until then the job, and every job started after it, is credited nothing."""
        pending = [j for j in active if j.get("unmanaged_available_pending")]
        if not pending or not self.host_fresh:
            return
        value = unmanaged_available(active, self.sample["available_gb"])
        if value is None:
            return
        for job in pending:
            self.store.update(job, unmanaged_available_at_start=value, unmanaged_available_pending=False,
                              base_late=True)

    def settle_leftovers(self, active):
        """Only where GPU memory is host RAM. A job can leave memory behind (/dev/shm files): its cgroup is gone, the
        memory is not back, and policy.gpu_left() would take the fall for another job's GPU allocation and admit too
        much. So what is missing when a job ended is never credited: at most that job's gb, and nothing when its
        memory came back, as it nearly always does. (A job that ended while the daemon was down counts whole: safe.)"""
        value = unmanaged_available(active, self.sample["available_gb"]) if self.host_fresh else None
        if self.separate_memory or value is None:
            return
        if self.unsettled:
            ended = sum(j["gb"] for j in self.unsettled)
            missing = ended if self.last_unmanaged is None else min(ended, self.last_unmanaged - value)
            for job in active:
                if missing > 0 and job["gpu"] and job.get("unmanaged_available_at_start") is not None:
                    self.store.update(job, unmanaged_available_at_start=job["unmanaged_available_at_start"] - missing)
            while self.unsettled:  # after the correction: a crash in between repeats it, which only counts too much
                self.store.update(self.unsettled.pop(), leftover_pending=False)
        self.last_unmanaged = value

    def settled(self, loading, now):
        """Drops the jobs that have taken some memory and then no more for a while: they are done loading, they only
        declared too much. Without this one such job kept every other GPU job waiting for LOADING_SECONDS. What it has
        not taken stays reserved (gpu_left_gb is stored when the next one starts), so growing later is still covered."""
        seen = {}
        for job, left in loading:
            taken = gpu_memory_gb(job) - left
            most, since = self.load_seen.get(job["id"], (0.0, now))
            seen[job["id"]] = (taken, now) if taken > most + 0.25 else (most, since)
        self.load_seen = seen
        return [(job, left) for job, left in loading if seen[job["id"]][0] < PLATEAU_GB
                or now - seen[job["id"]][1] < PLATEAU_SECONDS]

    def size_hint(self, job):
        """A smaller --gpu-gb that covers every recent run with room to spare, or None. Only a suggestion: a job that
        then takes more could cost its neighbour its memory, so noona never lowers a declaration by itself."""
        if not self.separate_memory or not job["gpu"]:
            return None
        peaks = self.store.past_gpu_peaks(job["workload_key"])
        if len(peaks) < HISTORY_RUNS:
            return None
        enough = math.ceil(10 * max(1.2 * max(peaks), max(peaks) + 1)) / 10
        return dict(gpu_gb=enough, runs=len(peaks), highest_gb=max(peaks)) if job["gpu_gb"] > enough + 1 else None

    def pass_blocked(self, head, queued, active, now):
        """(job, reason) that may start although the head cannot, or None. The head fits beside our own jobs but
        something else stops it: a program outside noona, or RAM in use elsewhere. That can last for days.
        A CPU job that leaves the head's place free may always pass. Any other shared job only if its time limit ends
        inside the current window; at the end of each window all of them are gone and the head has the first turn.
        So the head waits at most one window longer than it must, and is never overtaken for ever."""
        if head["isolation"] != "shared":  # an exclusive job waits for quiet: nothing new may disturb that
            return None
        if self.blocked is None or self.blocked[0] != head["id"]:
            self.blocked = (head["id"], now, 0)
        _, start, number = self.blocked
        if now >= start + BYPASS_WINDOWS[number]:
            start, number = now, min(number + 1, len(BYPASS_WINDOWS) - 1)
            self.blocked = (head["id"], start, number)
        capacity, most = self.admission_capacity(), self.config["max_jobs"]
        for job in rank(queued, active, capacity, time.time(), self.config["aging_seconds"]):
            if (job["id"] == head["id"] or job["isolation"] != "shared" or not fits(job, active, capacity, most)
                    or self.gate(job, active, now)):
                continue
            both = active + [job]
            if (not job["gpu"] and fits(head, both, capacity, most) and memory_fits(
                    head, both, self.sample["available_gb"], self.config["reserve_gb"], self.separate_memory)):
                return job, f"started before blocked job {head['id']}: leaves its place free"
            if job["max_seconds"] > 0 and (now + job["max_seconds"] + self.config["cleanup_seconds"]
                                           <= start + BYPASS_WINDOWS[number]):
                return job, f"started before blocked job {head['id']}: ends within its waiting window"
        return None

    def exclusive_aside(self, queued, active, now):
        """(exclusive job, end of the pause) while the exclusive job that is next is set aside, or None. It lets nothing
        new start while it waits for quiet. If a program outside noona or a job that will not stop keeps breaking that
        quiet, nobody would ever start again. So after QUIET_TRY of that, others get a turn, only jobs that end
        within ASIDE; then it is tried again. Waiting for running jobs to end in their time is not counted."""
        head = next((j for j in queued if j["id"] == (self.aside or (self.reserved,))[0]), None)
        if head is None or head["isolation"] == "shared":
            self.aside = None
            return None
        if self.aside is None:
            self.aside = (head["id"], now)
        elapsed = (now - self.aside[1]) % (QUIET_TRY + ASIDE)
        if elapsed < QUIET_TRY:
            self.reserved = head["id"]  # its turn again, whoever was next meanwhile
            if active and all(j["max_seconds"] > 0 and not j.get("ending") for j in active):
                self.aside = (head["id"], now)  # still draining: the clock starts when that is done
            return None
        return head, now - elapsed + QUIET_TRY + ASIDE

    def flag_undeclared_gpu_use(self, active):
        """B12, flag only: a GPU process inside a job submitted without a GPU share. The job is
        never stopped. Uses only the sample's pid -> cgroup map, never the workload's content."""
        for job in active:
            group = job.get("cgroup")
            if job["gpu"] or not group:
                continue
            pids = sorted(pid for pid, owner in (self.sample.get("gpu_pids") or {}).items()
                          if owner == group or owner.startswith(group + "/"))
            if pids and not any(f.startswith("GPU in use") for f in job.get("flags") or []):
                note = (f"GPU in use without a GPU share: GPU process(es) {pids} inside this gpu=0 job; "
                        "its GPU memory is not budgeted. Resubmit with --gpu-share N --gpu-gb G. Not stopped.")
                self.store.update(job, "flagged", flags=(job.get("flags") or []) + [note])

    def read_gpu_use(self, active):
        """A GPU with its own memory: what each job's processes hold (gpu_seen_gb; not reported = 0, and then part of
        the sample's gpu_unlisted_gb), the most seen so far (gpu_peak_gb, a sample every poll, so a short peak can be
        missed), and a flag on a job that takes more than it declared."""
        if not self.separate_memory:
            return
        if self.sample["gpu_ok"]:
            # Memory of no listed process is outside noona only if it cannot be a job's: every process reported its
            # own, or no job runs and the reading began after the last one ended.
            certain = self.sample.get("gpu_memory_complete", True) or (not active and self.sample_mono > self.last_end_mono)
            self.gpu_outside = self.sample["gpu_unlisted_low_gb"] if certain else 0.0
        owners, memory = self.sample.get("gpu_pids") or {}, self.sample.get("gpu_pid_gb") or {}
        for job in active:
            group = job.get("cgroup")
            seen = sum(memory.get(pid) or 0 for pid, owner in owners.items()
                       if group and (owner == group or owner.startswith(group + "/")))
            job["gpu_seen_gb"] = seen
            if seen > (job.get("gpu_peak_gb") or 0) + 0.05:
                self.store.update(job, gpu_peak_gb=round(seen, 2), gpu_peak_mono=time.monotonic())
            declared = gpu_memory_gb(job)
            if (job["gpu"] and seen > declared + 0.05
                    and not any(f.startswith("GPU memory over") for f in job.get("flags") or [])):
                note = (f"GPU memory over the declared {declared:g} GiB: {seen:.1f} GiB seen. Declare more with --gpu-gb "
                        "next time (PyTorch's own numbers leave out the 0.3-0.6 GiB of the CUDA context).")
                self.store.update(job, "flagged", flags=(job.get("flags") or []) + [note])

    def shared_gpu_use(self, active):
        """GPU memory is host RAM: {job id: GiB its processes hold}, or None when some process does not say (then
        nothing is concluded). Flags a job that holds more than it declared. The numbers are for stopping and flagging
        only: admission keeps counting declarations and what the host has left."""
        owners, memory = self.sample.get("gpu_pids") or {}, self.sample.get("gpu_pid_gb") or {}
        if not self.sample["gpu_ok"] or any(memory.get(pid) is None for pid in owners):
            return None
        seen = {}
        for job in active:
            group = job.get("cgroup")
            seen[job["id"]] = sum(memory[pid] for pid, owner in owners.items()
                                  if group and (owner == group or owner.startswith(group + "/")))
            declared = gpu_memory_gb(job)
            if (job["gpu"] and seen[job["id"]] > declared + max(OVER_GB, OVER_PART * declared)
                    and not any(f.startswith("GPU memory over") for f in job.get("flags") or [])):
                note = (f"GPU memory over the declared {declared:g} GiB: {seen[job['id']]:.1f} GiB seen. Declare more "
                        "with --gpu-gb next time.")
                self.store.update(job, "flagged", flags=(job.get("flags") or []) + [note])
        return seen

    def stop_memory_taker(self, active):
        """policy.job_to_stop, on readings that account for every process. config stop_over_gpu=0: only flag it.
        Two GPU calls make one reading, and a job that grows between them looks short of what it already has: so only
        a job found on two readings in a row is stopped."""
        if self.sample_mono == self.taker_seen[1]:  # still the same reading
            return
        found = seen = None
        if not self.separate_memory:
            seen = self.shared_gpu_use(active) if self.config["stop_over_gpu"] else None
            if seen is not None:
                found = shared_job_to_stop(active, seen, self.sample["available_gb"], self.config["reserve_gb"])
        elif (self.config["stop_over_gpu"] and self.sample["gpu_ok"]
                and self.sample.get("gpu_memory_complete", True)):
            memory = self.sample.get("gpu_pid_gb") or {}
            outside = sum(memory.get(pid) or 0 for pid in self.sample["external_pids"])  # programs not run by noona
            found = job_to_stop(active, self.sample["gpu_usable_gb"], self.sample["gpu_unlisted_low_gb"] + outside)
        before, self.taker_seen = self.taker_seen[0], (found and found[0]["id"], self.sample_mono)
        if not found or found[0]["id"] != before:
            return
        job, missing = found
        if (self.home / "jobs" / job["id"] / "result.json").exists():  # it has just ended by itself
            return
        declared = gpu_memory_gb(job)
        if seen is None:
            held, most = job["gpu_seen_gb"], max(job["gpu_seen_gb"], job.get("gpu_peak_gb") or 0)
            room, short = self.gpu_room(), f"other running jobs were {missing:.1f} GiB short of what they declared"
        else:
            held = most = seen[job["id"]]
            room = self.limits["limits"]["max_job_gpu_gb"] or self.capacity["gb"]
            short = (f"the machine was {missing:.1f} GiB short of what other running jobs declared plus the "
                     f"{self.config['reserve_gb']:g} GiB kept free")
        ask = min(math.ceil(most + 0.5), math.floor(10 * room) / 10)
        why = (f"stopped by noona: it held {held:.1f} GiB of GPU memory but declared {declared:g}, and {short}. "
               "Submit it again with "
               + ("" if job["gpu"] else "--gpu-share N ") + f"--gpu-gb {ask:g}")
        print(f"job {job['id']} {why}", flush=True)
        self.store.update(job, "stopping", state="stopping", reason=why, stop_reason=why)
        self.request_tick()

    def current_sample(self, groups):
        health = self.telemetry_health()
        sample = dict(self.latest_sample or no_sample())
        host = self.read_host()
        # Without host() the host fields come from the GPU sample and are only as fresh as it is.
        self.host_fresh = host is not None or health["healthy"]
        if host is not None:
            sample.update(host)
        if "gpu_pids" in sample:
            # The sampler ran with the previous tick's cgroups; classify against the current ones.
            # A job that just ended has left that list, so its pids count as external for one tick:
            # GPU admission is held that tick (fails closed).
            sample["external_pids"] = [pid for pid, group in sample["gpu_pids"].items() if not any(
                group == g or group.startswith(g + "/") for g in groups if g)]
        if not health["healthy"]:
            stuck = health["call_outstanding_since"]
            sample.update(gpu_ok=False, gpu_error="GPU telemetry stale or missing" + (
                f"; call outstanding since {time.ctime(stuck)}" if stuck else ""))
        return sample

    def taint(self, job, reason):
        if reason not in job["interference"]:
            self.store.update(job, "interference", measurement_valid=False,
                              interference=job["interference"] + [reason])

    def finish(self, job, state, code, reason, **details):
        self.last_end_mono = self.clock()
        unsettled = job["state"] in ACTIVE and not self.separate_memory and job.get("boot") == self.boot
        if unsettled:
            details["leftover_pending"] = True  # settle_leftovers
        self.store.update(job, "completed", state=state, exit_code=code,
                          reason=reason, ended=time.time(), **details)
        if unsettled:
            self.unsettled.append(job)
        (self.home / "jobs" / job["id"] / "manifest.json").unlink(missing_ok=True)
        self.condition.notify_all()

    def hand_over_gpu_left(self, gone, jobs):
        """G2: what an ending GPU job still had left may in truth have been taken, and credited to a job that was
        loading at the time. While both ran the sum was right; from now on that part stays with the later ones.
        Called before finish(): if the tick fails in between, the retry repeats it, which can only count too much
        (never more than declared). `jobs` are the dicts reconcile() works on, so none is written back stale."""
        if not gone.get("gpu_left_gb"):
            return
        for job in jobs:
            if (job is not gone and job["state"] in ACTIVE and job.get("gpu_left_gb") is not None
                    and (job.get("started_mono") or 0) >= (gone.get("started_mono") or 0)):
                self.store.update(job, gpu_left_gb=min(gpu_memory_gb(job), job["gpu_left_gb"] + gone["gpu_left_gb"]))

    def reconcile(self):
        """The active jobs with their memory. A job that cannot be checked, stopped or closed (its service, or a full
        disk) keeps its whole reservation, with its memory unknown, and is tried again; the others go on. Only if the
        service manager does not answer at all is nothing decided in this tick."""
        active, infos, failed, self.stopped_any = [], [], [], False
        jobs = self.store.unfinished()
        for job in jobs:
            if job["state"] not in ACTIVE:
                continue
            try:
                info = self.reconcile_one(job, jobs)
            except Exception as exc:
                failed.append(exc)
                job, info = self.store.get(job["id"]), {}  # as stored: a write that failed has changed the dict
                job["ending"] = True
                print(f"job {job['id']} cannot be checked: {type(exc).__name__}: {exc}", flush=True)
            if info is not None:
                infos.append(info)
                active.append(job)
        if failed and len(failed) == len(active):
            self.backend.inspect(dict(id="none"))  # raises if the service manager itself does not answer
        self.job_error = f"{type(failed[0]).__name__}: {failed[0]}" if failed else None
        stopped = self.stopped_any
        # G4: memory is read after every stop() above, just before tick() reads MemAvailable. A stop can
        # take 20 s; memory a job took meanwhile, missing from its reading but gone from MemAvailable,
        # would look like GPU memory it had allocated.
        for job, info in zip(active, infos):
            if stopped and info:  # {}: could not be checked just now
                try:
                    info = self.backend.inspect(job)
                except Exception as exc:  # as in reconcile above: its memory is unknown, the others go on
                    self.job_error, info = f"{type(exc).__name__}: {exc}", {}
            # N2: an unreadable MemoryCurrent ("[not set]", empty, or systemd's UINT64_MAX) is unknown,
            # not 0; policy then credits no GPU fall and counts the job's whole gb.
            memory = info.get("MemoryCurrent", "")
            memory = int(memory) if memory.isdigit() and int(memory) < 2 ** 63 else None
            job["memory_gb"] = None if memory is None else memory / GIB
            job["cgroup"] = info.get("ControlGroup", "")
            # N1/G3: only non-reclaimable memory counts as held: the cgroup's page cache and reclaimable
            # slab are in MemAvailable already. memory.stat is read just after MemoryCurrent; cache that
            # changes between the two reads shifts the value by that change only.
            free = None if memory is None else self.backend.reclaimable_bytes(job["cgroup"])
            job["memory_held_gb"] = None if free is None else max(0, memory - free) / GIB
            if job["state"] == "starting" and info:
                self.store.update(job, "started", state="running", started=job.get("started") or time.time())
        return active

    def reconcile_one(self, job, jobs):
        """Its service's state if the job still holds resources, None if it has been closed."""
        if job.get("boot") != self.boot:
            try:  # the command may have ended before the reboot, with only its service still to be stopped
                result = json.loads((self.home / "jobs" / job["id"] / "result.json").read_text())
                code = result["exit_code"]
            except (OSError, ValueError, KeyError):
                self.finish(job, "lost", 125, "host rebooted; job not replayed")
            else:
                self.finish(job, "succeeded" if code == 0 else "failed", code,
                            result.get("error") or "command exited; the host rebooted afterwards")
            return None
        info = self.backend.inspect(job)
        root = self.home / "jobs" / job["id"]
        result_path = root / "result.json"
        ending = (job["state"] == "stopping" or result_path.exists() or info.get("LoadState") == "not-found"
                  or info.get("ActiveState") in ("failed", "inactive"))
        if ending:
            self.stopped_any = True
            if self.backend.stop(job) is False:  # it keeps its memory until its last process is gone
                job["ending"] = True  # for policy.choose
                since = self.ending_since.setdefault(job["id"], time.monotonic())
                job["stuck"] = time.monotonic() - since > STUCK_SECONDS  # for policy.job_to_stop
                self.explain(job, "waiting for its last programs to end")
                return info
            self.ending_since.pop(job["id"], None)
        if job["state"] == "stopping":
            self.hand_over_gpu_left(job, jobs)
            if job.get("stop_reason"):
                try:  # it may have ended by itself in the same moment: then that is its result
                    code = json.loads(result_path.read_text())["exit_code"]
                except (OSError, ValueError, KeyError):
                    code = None
                self.finish(job, "succeeded" if code == 0 else "failed", 125 if code is None else code,
                            job["stop_reason"] if code in (None, -15, -9, 143, 137) else "command exited")
            else:
                self.finish(job, "cancelled", 130, "cancelled by request")
            return None
        if result_path.exists():
            result = json.loads(result_path.read_text())
            peak = info.get("MemoryPeak", "0")
            self.hand_over_gpu_left(job, jobs)
            code = result["exit_code"]
            self.finish(job, "succeeded" if code == 0 else "failed", code,
                        result.get("error") or "command exited",
                        peak_memory_gb=int(peak) / GIB if peak.isdigit() else None,
                        log_truncated=result.get("log_truncated", False),
                        **{k: result[k] for k in ("left_running", "log_error") if result.get(k)})
            return None
        if info.get("LoadState") == "not-found" or info.get("ActiveState") in ("failed", "inactive"):
            reason = info.get("Result", "service missing")
            self.hand_over_gpu_left(job, jobs)
            state = "lost" if info.get("LoadState") == "not-found" else "failed"
            self.finish(job, state, 124 if reason == "timeout" else 125,
                        f"service ended without receipt: {reason}; never automatically replayed")
            return None
        return info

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

    def note_disturbance(self, active, quiet_gpu, quiet_host, now):
        """What keeps an exclusive job waiting: without it the job only said that it waits for quiet. The time is given
        to the minute, so that the reason is not written to disk again at every poll."""
        s, busy, idle = self.sample, self.sample["cpu_busy_percent"], self.config["host_idle_percent"]
        when = time.strftime("%H:%M", time.localtime(now))
        if not quiet_gpu:
            cause = ("a job in the legacy queue" if self.legacy
                     else "GPU telemetry being unavailable" if not s["gpu_ok"]
                     else "a GPU program outside noona" if s["external_pids"]
                     else "a running GPU job" if any(j["gpu"] for j in active)
                     else "GPU use over 5 % or not reported")
            self.disturbed["gpu"] = self.disturbed["host"] = (cause, when)
        elif not quiet_host:
            self.disturbed["host"] = ("a running job" if active else "CPU use not being known yet" if busy is None
                                      else f"CPU use over the {idle:g} % limit", when)

    def gate(self, job, active, now):
        if not self.host_fresh:
            return "host telemetry stale or missing; admission held"
        if self.legacy:
            return "waiting for legacy queue to drain"
        if not memory_fits(job, active, self.sample["available_gb"], self.config["reserve_gb"], self.separate_memory):
            return "available RAM minus unallocated reservations is too low"
        if job["gpu"] or job["isolation"] == "host":
            if not self.telemetry_health()["healthy"]:
                return "GPU telemetry stale or missing; GPU admission held"
            if not self.sample["gpu_ok"]:
                return f"GPU telemetry unavailable; admission held ({self.sample.get('gpu_error')})"
            if self.sample["external_pids"]:
                return "unmanaged GPU processes present"
            if self.separate_memory and not gpu_memory_fits(job, active, self.sample["gpu_usable_gb"],
                                                            self.sample["gpu_unlisted_gb"], self.config["reserve_gpu_gb"]):
                return (f"GPU memory too low: {gpu_memory_gb(job):g} GiB asked, {self.sample['gpu_usable_gb']:.1f} GiB on "
                        f"the card, {self.sample['gpu_unlisted_gb']:.1f} GiB used outside any listed process; running "
                        "jobs count with what they declared, or hold if that is more")
        if job["isolation"] != "shared":
            since = self.host_quiet_since if job["isolation"] == "host" else self.gpu_quiet_since
            if since is None or now - since < self.config["quiet_seconds"]:
                cause = self.disturbed.get(job["isolation"])
                return f"waiting for {self.config['quiet_seconds']:g}s {job['isolation']} quiet window" + (
                    f"; last broken at {cause[1]} by {cause[0]}" if cause else "")
        return None

    def tick(self, regular=True, min_call_gap=0.0):
        """regular=False: a tick an explicit operation asked for. It starts no GPU call and waits
        on none; it uses the latest sample (GPU fields stale-checked as always, host fields fresh)."""
        if regular:
            self.refresh_telemetry(min_call_gap)
        # Every operation that arrived up to here is handled by this tick (the rest runs under the lock).
        self.tick_requests_seen = self.tick_requests
        monitor_gap = time.monotonic() - self.last_monitor_mono > max(10, 3 * self.poll_for_limits())
        if monitor_gap:
            self.gpu_quiet_since = self.host_quiet_since = None
            for job in self.store.unfinished():
                if job["state"] in ACTIVE and job["isolation"] != "shared":
                    self.taint(job, "scheduler observation gap")
        # Keep reconcile() (job MemoryCurrent) before current_sample()'s host() (MemAvailable): memory a
        # job gains between the two reads is then counted twice, which errs on the safe side.
        active = self.reconcile()
        self.sample_groups = [j.get("cgroup") for j in active]
        self.sample = self.current_sample(self.sample_groups)
        self.settle_late_bases(active)
        self.settle_leftovers(active)
        self.flag_undeclared_gpu_use(active)
        self.read_gpu_use(active)
        self.stop_memory_taker(active)
        self.legacy = self.legacy_jobs()
        now = time.time()
        monotonic_now = time.monotonic()
        self.last_monitor_mono = monotonic_now
        quiet_gpu = (self.sample["gpu_ok"] and not self.sample["external_pids"] and
                     self.sample["gpu_util"] is not None and self.sample["gpu_util"] <= 5 and not any(j["gpu"] for j in active) and not self.legacy)
        self.gpu_quiet_since = (self.gpu_quiet_since or monotonic_now) if quiet_gpu else None
        quiet_host = (quiet_gpu and not active and self.sample["cpu_busy_percent"] is not None and
                      self.sample["cpu_busy_percent"] <= self.config["host_idle_percent"])
        self.host_quiet_since = (self.host_quiet_since or monotonic_now) if quiet_host else None
        self.note_disturbance(active, quiet_gpu, quiet_host, now)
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
                self.explain(job, "waiting for dependencies")
        if self.paused:
            for job in queued:
                self.explain(job, "admissions paused")
            return
        if self.safe_mode:
            eligible = []
            for job in queued:
                held = self.safe_mode_hold(job)
                if held:
                    self.explain(job, held)
                else:
                    eligible.append(job)
            queued = eligible
        eligible = []
        for job in queued:  # never eligible, so it cannot become the reserved head and block the queue
            if undeclared_gpu(job):
                self.explain(job, "held: queued by an older gpuq release without its GPU memory. "
                                              "Cancel it and submit it again with --gpu-gb")
            elif self.too_big_for_card(job):
                self.explain(job, self.too_big_for_card(job))
            else:
                eligible.append(job)
        queued = eligible
        unknown = [j["id"] for j in active if undeclared_gpu(j)]
        if unknown:  # policy.gpu_memory_gb() refuses these too; this gives the reason in plain words
            for job in queued:
                self.explain(job, f"admissions held: GPU job(s) {', '.join(unknown)} started by an older "
                                              "noona release run without a declared GPU memory; waiting for them to end")
            return
        # G2: shared GPU jobs load one at a time, for a limited time. The others are left out rather than
        # reserved, so CPU jobs still run meanwhile; but a job that already is the reserved head keeps its place.
        # A GPU with its own memory needs none of this: its jobs' memory is read, not worked out. There only a job
        # that has just outgrown its declaration keeps other GPU jobs waiting: nobody knows where it will stop.
        loading = [] if self.separate_memory else self.settled(
            gpu_loading(active, self.sample["available_gb"], monotonic_now), monotonic_now)
        growing = [j["id"] for j in active if self.separate_memory
                   and (j.get("gpu_peak_gb") or 0) > gpu_memory_gb(j) + 0.05
                   and monotonic_now - (j.get("gpu_peak_mono") or 0) < GROWING_SECONDS]
        waiting = [j for j in queued if (loading or growing) and j["gpu"] and j["isolation"] == "shared"]
        if growing:
            for job in waiting:
                self.explain(job, f"GPU job(s) {', '.join(growing)} took more GPU memory than declared and may still "
                                  f"grow; waiting until that has not happened for {GROWING_SECONDS:g} s")
        elif waiting:
            seen = "; ".join(f"{j['id']} seen to hold {gpu_memory_gb(j) - left:.0f} of the {gpu_memory_gb(j):g} GiB "
                             "it declared" for j, left in loading)
            for job in waiting:
                self.explain(job, f"waiting for a GPU job to finish loading ({seen}); GPU jobs load "
                                              "one at a time")
        if waiting:
            queued = [j for j in queued if j not in waiting]
            if self.reserved and any(j["id"] == self.reserved for j in waiting):
                for job in queued:
                    self.explain(job, f"waiting behind GPU job {self.reserved}, which is next and waits for "
                                                  "another GPU job to finish loading or growing")
                return
        if self.capacity is None or self.limits_error:
            why = (f"owner policy invalid, admissions held: {self.limits_error}" if self.limits_error
                   else "waiting for the first telemetry sample (host capacity unknown)")
            for job in queued:
                self.explain(job, why)
            return
        aside = self.exclusive_aside(queued, active, monotonic_now)
        if aside:
            head, until = aside
            queued = [j for j in queued if j["isolation"] == "shared" and j["max_seconds"] > 0
                      and monotonic_now + j["max_seconds"] + self.config["cleanup_seconds"] <= until]
            self.explain(head, "set aside: it could not get the quiet it needs for "
                         f"{QUIET_TRY / 60:g} minutes; tried again at " + time.strftime("%H:%M", time.localtime(now + until - monotonic_now)))
            self.reserved = None if self.reserved == head["id"] else self.reserved
        # External conditions do not justify bypassing a reserved head.
        selected, self.reserved, reason = choose(queued, active, self.admission_capacity(), self.config, now,
                                                 self.reserved, monotonic_now)
        self.store.meta("reserved", self.reserved or "")
        for job in queued:
            self.explain(job, reason if job["id"] == self.reserved else "waiting for fair admission")
        if not selected:
            return
        blocked = self.gate(selected, active, monotonic_now)
        if blocked:
            self.reserved = self.reserved or selected["id"]
            self.store.meta("reserved", self.reserved)
            self.explain(selected, blocked)
            passing = selected["id"] == self.reserved and self.pass_blocked(selected, queued, active, monotonic_now)
            if not passing:
                return
            selected, reason = passing
        elif self.blocked and self.blocked[0] == selected["id"]:
            self.blocked = None
        root = self.home / "jobs" / selected["id"]
        try:
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["gpu_uuid"] = self.sample.get("gpu_uuid", "")
            atomic_json(root / "manifest.json", manifest)
        except (OSError, ValueError) as exc:
            self.finish(selected, "failed", 125, f"submission manifest unavailable: {exc}")
            return
        # X2: the host's unmanaged availability at the start; policy.gpu_outstanding() counts this job's
        # gpu_gb until the host is seen to lose it, for the job's whole life. N2: unknown when some
        # job's memory is unreadable now; settle_late_bases() sets it at the first tick it is known.
        base = unmanaged_available(active, self.sample["available_gb"])
        if selected["gpu"] and not self.separate_memory:  # from here on a fall is the new job's: settle what the earlier ones have left
            for job, left in gpu_left(active, self.sample["available_gb"]):
                if job.get("gpu_left_gb") is None:
                    self.store.update(job, gpu_left_gb=left)
        self.store.update(selected, "starting", state="starting", started=now, started_mono=monotonic_now, boot=self.boot,
                          reason=reason, unmanaged_available_at_start=base,
                          unmanaged_available_pending=base is None)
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
        if self.separate_memory:
            self.request_tick()  # the next job that fits starts at once, not a poll later; that tick makes no GPU call
        else:  # where GPU memory is host RAM, jobs start at most one per poll
            self.condition.notify_all()

    def submit(self, request):
        spec = {key: request[key] for key in ("name", "owner", "session", "project", "cwd", "argv",
                                              "gb", "cpus", "gpu", "isolation", "max_seconds", "after")}
        deadline = time.monotonic() + SUBMIT_WAIT_SECONDS
        needs_gpu_size = self.separate_memory and spec["gpu"]
        while ((self.capacity is None or (needs_gpu_size and self.gpu_usable is None))
               and time.monotonic() < deadline):
            self.condition.wait(max(0.0, deadline - time.monotonic()))
        if self.capacity is None:
            raise ValueError("host capacity unknown: no telemetry sample yet "
                             "(see telemetry_health in noona status --json); retry")
        if self.limits_error:
            raise ValueError(f"owner policy invalid, submissions refused: {self.limits_error}")
        if spec["cpus"] is None:  # not asked for: 4, or what a smaller machine has
            spec["cpus"] = min(4, self.capacity["cpus"])  # int: the same fingerprint as before
        validate(spec, self.capacity)
        gpu_gb = request.get("gpu_gb")
        if spec["gpu"] > 0:
            if gpu_gb is None:
                most = self.limits["limits"]["max_job_gpu_gb"]
                raise ValueError("a GPU job must declare its GPU memory: gpu_gb (CLI --gpu-gb GiB)"
                                 + ("" if most is None else f", at most max_job_gpu_gb={most}"))
            if isinstance(gpu_gb, bool) or not isinstance(gpu_gb, (int, float)) or not math.isfinite(gpu_gb) \
                    or gpu_gb <= 0:
                raise ValueError("gpu_gb must be a positive number of GiB")
        elif gpu_gb not in (None, 0):
            raise ValueError("gpu_gb needs a GPU job: add --gpu-share N")
        spec["gpu_gb"] = float(gpu_gb or 0)
        if self.separate_memory:
            if spec["gpu"] and self.gpu_usable is None:
                why = self.sample_error or (self.latest_sample or {}).get("gpu_error") or "no telemetry sample yet; retry"
                raise ValueError(f"the GPU's memory size is unknown: {why}")
            if spec["gpu"] and spec["gpu_gb"] > self.gpu_room() + 1e-9:
                raise ValueError(f"gpu_gb = {spec['gpu_gb']:g} GiB exceeds the GPU's {self.gpu_room():.2f} "
                                 f"({self.gpu_usable:.2f} usable minus {self.config['reserve_gpu_gb']:g} kept free)")
        elif spec["gb"] + spec["gpu_gb"] > self.capacity["gb"] + 1e-9:
            raise ValueError(f"gb + gpu_gb = {spec['gb'] + spec['gpu_gb']:g} GiB exceeds host capacity "
                             f"{self.capacity['gb']:.2f} (MemTotal minus reserve; GPU memory is host RAM here)")
        self.check_limits(spec)
        for key in ("name", "owner", "session", "project", "cwd"):
            if not isinstance(spec[key], str) or len(spec[key]) > 4096 or "\0" in spec[key]:
                raise ValueError(f"invalid {key}")
        threshold = self.limits["limits"]["session_required_over_gb"]
        if not spec["session"].strip() and (spec["gpu"] > 0 or (threshold is not None and spec["gb"] > threshold)):
            raise ValueError(f"this job needs a session id (GPU jobs and jobs over {threshold:g} GiB must carry one): "
                             f"set NOONA_SESSION=<id> in the environment or pass --session <id>")
        if not Path(spec["cwd"]).is_dir() or not Path(spec["cwd"]).is_absolute():
            raise ValueError("working directory must be an existing absolute directory")
        if not spec["argv"] or not all(isinstance(x, str) and "\0" not in x for x in spec["argv"]):
            raise ValueError("command must be a nonempty argument array")
        env = request["env"]
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                              and k and "=" not in k and "\0" not in k + v for k, v in env.items()):
            raise ValueError("invalid environment")
        notices = request.get("notices") or []
        if not isinstance(notices, list) or len(notices) > 8 or not all(
                isinstance(n, str) and 0 < len(n) <= 1000 and "\0" not in n for n in notices):
            raise ValueError("notices must be a list of at most 8 short strings")
        spec["after"] = [self.store.get(identifier)["id"] for identifier in spec["after"]]
        fingerprint = hashlib.sha256(json.dumps(dict(spec, env=env), sort_keys=True).encode()).hexdigest()
        key = request.get("key")
        existing = self.store.keyed(key)
        if existing:
            if existing.get("fingerprint") != fingerprint:
                raise ValueError("idempotency key already used for a different submission")
            return dict(existing, repeated=True)
        spec["fingerprint"] = fingerprint
        spec["notices"] = notices  # what the client told the submitter (B13 rule 5), kept on the record
        # "Same workload again" (B7): cwd + argv only; name, owner, session and env are left out, and no
        # file is read (policy: hints never inspect workload content). A false match only holds a job.
        spec["workload_key"] = workload_key(spec["cwd"], spec["argv"])
        if self.separate_memory and spec["gpu"]:
            peaks = self.store.past_gpu_peaks(spec["workload_key"])
            # A sampled peak can miss the real one, so only several runs with room to spare count as proof.
            proven = len(peaks) >= HISTORY_RUNS and max(peaks) + CONTEXT_GB <= spec["gpu_gb"]
            spec["gpu_context_gb"] = 0.0 if proven else CONTEXT_GB
        # The files first: on a full disk this submission is refused and leaves no job behind that nobody knows of.
        identifier = uuid.uuid4().hex
        root = self.home / "jobs" / identifier
        try:
            root.mkdir(parents=True, mode=0o700)
            atomic_json(root / "manifest.json", dict(argv=spec["argv"], cwd=spec["cwd"], env=env,
                        gpu=spec["gpu"], gpu_gb=spec["gpu_gb"], log_bytes=int(self.config["log_mb"] * 1024 ** 2)))
            sync_directory(root.parent)
            job = self.store.insert(spec, key, identifier)
        except Exception:
            shutil.rmtree(root, ignore_errors=True)
            raise
        if self.safe_mode and spec["workload_key"] in self.safe_mode["workload_keys"]:
            self.quarantine(job)
            job = self.store.get(job["id"])
        self.condition.notify_all()
        hint = self.size_hint(job)
        return dict(job, size_hint=hint) if hint else job

    def handle(self, request, peer=None):
        with self.condition:
            op = request["op"]
            if op == "submit":
                job = self.submit(request)
                self.request_tick()
                return job
            if op == "status":
                return dict(jobs=self.store.history(request.get("limit", 20)) if request.get("history") else self.store.unfinished(),
                            telemetry=self.sample, telemetry_health=self.telemetry_health(),
                            capacity=self.capacity, separate_gpu_memory=self.separate_memory,
                            gpu_usable_gb=self.gpu_usable, limits=self.limits, limits_error=self.limits_error,
                            config_ignored=self.config_ignored,
                            watchdog_cpu=self.watchdog_cpu, job_cpu_affinity=self.backend.cpu_affinity,
                            last_release=(self.store.meta("releases") or [None])[-1],
                            last_queue_control=(self.store.meta("queue_controls") or [None])[-1],
                            safe_mode=self.safe_mode, quarantined=self.quarantined_jobs() if self.safe_mode else [],
                            warnings=self.warnings,
                            config=self.config, paused=self.paused, reserved=self.reserved,
                            legacy=self.legacy, error=self.last_error or self.job_error, loop_alive=self.loop_alive(),
                            last_tick_age_seconds=None if self.last_tick_mono is None
                            else round(time.monotonic() - self.last_tick_mono, 3))
            if op == "get":
                return self.store.get(request["id"])
            if op == "cancel":
                job = self.store.get(request["id"])
                by = sender(peer)  # N5
                if job["state"] == "queued":
                    self.finish(job, "cancelled", 130, "cancelled before start", cancelled_by=by)
                    print(f"job {job['id']} cancelled by {json.dumps(by)}", flush=True)
                elif job["state"] == "stopping":  # G6: the first cancel stands, with its sender
                    print(f"job {job['id']} is already being cancelled; asked again by {json.dumps(by)}", flush=True)
                elif job["state"] in ACTIVE and (self.home / "jobs" / job["id"] / "result.json").exists():
                    print(f"job {job['id']} had already ended when {json.dumps(by)} cancelled it: its result stands", flush=True)
                elif job["state"] in ACTIVE:
                    self.store.update(job, "cancelling", state="stopping", reason="cancellation requested",
                                      cancelled_by=by)
                    print(f"job {job['id']} cancellation requested by {json.dumps(by)}", flush=True)
                self.request_tick()
                return job
            if op == "release":
                released = self.release_safe_mode(peer)
                self.request_tick()
                return released
            if op in ("pause", "resume"):
                # N5: who paused or resumed is kept (meta "queue_controls", last 50), logged and shown
                # in status (last_queue_control).
                by = sender(peer)
                entry = dict(time=time.time(), op=op, by=by, paused_was=self.paused)
                self.paused = op == "pause"
                self.store.meta("paused", self.paused)
                self.store.meta("queue_controls", ((self.store.meta("queue_controls") or []) + [entry])[-50:])
                print(f"queue {op}d by {json.dumps(by)}", flush=True)
                self.request_tick()
                return dict(paused=self.paused, by=by)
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

    def loop_alive(self):
        """None while no loop runs (a test ticking by hand); False once the tick thread has died."""
        return None if self.loop_thread is None else self.loop_thread.is_alive()

    def loop(self):
        with self.condition:
            self.loop_thread = threading.current_thread()
        self.write_heartbeat()  # before the first tick: a first tick that hangs must read as stalled
        next_regular = time.monotonic()
        while not self.closing:
            with self.condition:
                regular = time.monotonic() >= next_regular
                try:
                    self.tick(regular=regular, min_call_gap=self.config["poll_seconds"])
                    self.last_error = None
                    self.last_tick_mono = time.monotonic()
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                    print(self.last_error, flush=True)
                    self.tick_requests_seen = self.tick_requests
                    # Fail closed on any reconciliation or telemetry error. The store may be what
                    # failed: an error here must not end the thread, or no cancel acts again (N4).
                    try:
                        for job in self.store.unfinished():
                            if job["state"] in ACTIVE and job["isolation"] != "shared":
                                self.taint(job, "scheduler monitoring error")
                    except Exception as again:
                        self.last_error += f"; marking jobs failed too: {type(again).__name__}: {again}"
                        print(self.last_error, flush=True)
                if regular:
                    # Only a regular tick starts a GPU call, and the next one is due a full poll
                    # interval after this one ended, so neither a finished call's notify (A4) nor a
                    # storm of operations can raise the nvidia-smi rate (N3).
                    next_regular = time.monotonic() + self.config["poll_seconds"]
            self.write_heartbeat()  # outside the lock: a slow disk must not block status or cancel
            with self.condition:
                while (self.tick_requests == self.tick_requests_seen and not self.closing
                       and time.monotonic() < next_regular):
                    self.condition.wait(max(0.0, next_regular - time.monotonic()))

    def write_heartbeat(self, state="running"):
        """<home>/heartbeat.json, read by the black box (blackbox.Heartbeat): {boot, mono, state,
        loop_alive, last_tick_age, stall_after}. last_tick_age counts from the daemon's start until the
        first tick has finished. stall_after follows the configured poll_seconds, which is also how
        often this file is written, so a slow poll does not read as a stall. close() writes
        state="stopped" last; a loop still ending cannot overwrite it. Replaced atomically, no fsync
        (a heartbeat only matters while the host is up). Never raises an OSError."""
        # A loop write stuck on a hung disk must not hold up close() for ever.
        if not self.heartbeat_lock.acquire(timeout=1 if state == "stopped" else -1):
            print("heartbeat not written: an earlier write is still stuck", flush=True)
            return
        try:
            if self.heartbeat_stopped:
                return
            self.heartbeat_stopped = state == "stopped"
            now = time.monotonic()
            last = self.started_mono if self.last_tick_mono is None else self.last_tick_mono
            beat = dict(boot=self.boot, mono=now, state=state, loop_alive=state == "running",
                        last_tick_age=round(max(0.0, now - last), 3),
                        stall_after=max(10.0, 3 * self.config["poll_seconds"]))
            tmp = self.home / "heartbeat.json.tmp"
            try:
                tmp.write_text(json.dumps(beat))
                tmp.chmod(0o600)
                os.replace(tmp, self.home / "heartbeat.json")
                return
            except OSError as exc:
                error = f"heartbeat not written: {type(exc).__name__}: {exc}"
        finally:
            self.heartbeat_lock.release()
        if state == "stopped":  # closing: a tick may hold the main lock for long, so do not wait for it
            print(error, flush=True)
            return
        with self.condition:
            self.last_error = error


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(35)
        try:
            data = self.rfile.readline(1024 * 1024 + 1)
            if len(data) > 1024 * 1024 or not data.endswith(b"\n"):
                raise ValueError("request too large or incomplete")
            request = json.loads(data)
            # X4/N5: release, pause, resume and cancel are attributed; the peer is read while the client
            # waits for the answer.
            peer = (peer_of(self.request) if isinstance(request, dict) and request.get("op") in ATTRIBUTED_OPS
                    else None)
            result = {"ok": True, "data": self.server.scheduler.handle(request, peer=peer)}
        except Exception as exc:
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            self.wfile.write(json.dumps(result).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 1024  # the default of 5 refuses callers when a script or many agents submit at once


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

            def stop(signum, frame):
                # systemd stops the unit with SIGTERM, also at an orderly reboot: record it as clean.
                scheduler.mark_clean_shutdown()
                raise SystemExit(0)
            if threading.current_thread() is threading.main_thread():  # tests run serve() in a thread
                signal.signal(signal.SIGTERM, stop)
            threading.Thread(target=scheduler.loop, daemon=True, name="noona-tick").start()
            try:
                server.serve_forever()
            finally:
                scheduler.close()
