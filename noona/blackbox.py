"""Record-only black box: 1 Hz host samples from /proc and cgroup files, in a fixed-size ring file that
survives a hard reset. No GPU or driver calls, no /dev access, no subprocesses.

Ring file: N slots of SLOT bytes. Each slot is one plain-text line (readable with tail/grep):
    bb1 seq=<n> t=<epoch> at=<HH:MM:SS.mmm> boot=<boot_id> key=value ... crc=<crc32 hex><spaces>\n
Slot = seq % N. The ring is pre-written with real bytes and fsync'ed when created, so overwriting a slot never
changes the file's size or extents and fdatasync needs no journal commit. A slot torn by a reset mid-write fails
its CRC and is skipped by the reader. A writer thread does the pwrite + fdatasync; the sampling loop only hands
lines over and never waits on IO. If the writer falls more than MAX_PENDING lines behind, the oldest pending
lines are dropped and counted (drop=). A failed write is retried with backoff and counted in every later record
(werr=); writes failing for WRITE_GIVE_UP_SECONDS end the process with exit 1, so Restart= starts a new one.
Every key and value is printable ASCII, so a line is always exactly one slot. One recorder per ring (flock).
The writer never ends silently: any exception in it sets `fatal`, and run() also stops if the writer thread is gone.
A ring that cannot be read at start (an I/O error) is moved to .old and a fresh one is created (ring=unreadable_moved);
a ring that cannot be created (a full disk) ends the process with exit 1 and a clear message.

Each record also carries the kernel's watchdogd thread (it pings the 10 s SBSA hardware watchdog about every 5 s, one
voluntary context switch per ping): wd=<pid>,<cpu>,<voluntary switches>,<seconds the count has not moved>, and
wd_stall=<seconds> once that passes WD_STALL_SECONDS, i.e. a ping held off its CPU.

Optional: --heartbeat FILE records the daemon's heartbeat (a file read on its own thread, never a socket call;
a sample waits at most EXTRA_WAIT_SECONDS for it) and marks daemon=stalled past the file's stall_after;
--mlock locks the recorder's memory (mlockall) so its pages are not reclaimed or swapped in a memory stall;
a failure is recorded and the recorder keeps running.
"""
import argparse
import collections
import ctypes
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import stat as stat_module
import sys
import threading
import time
import zlib

SLOT = 4096
SLOTS = 3600
MAX_PENDING = 64
MAGIC = "bb1"
EMPTY = "# empty"
SLOW_SYNC_SECONDS = 1.0
KEEP_SNAPSHOTS = 5
STALL_SECONDS = 10.0  # the daemon's own observation-gap threshold: max(10, 3 x poll_seconds)
MLOCK_STACK_BYTES = 512 * 1024  # with MCL_FUTURE a default 8 MiB thread stack would be locked whole
DEFAULT_RING = Path.home() / ".local/state/noona/blackbox.ring"
WRITE_GIVE_UP_SECONDS = 30.0  # writes failing this long without one success: exit 1, so Restart= fires
WRITE_BACKOFF_MAX = 5.0
EXTRA_WAIT_SECONDS = 0.1  # a sample waits at most this long for the heartbeat read, then records read_stuck
HEARTBEAT_MAX_BYTES = 4096
SYNC_HISTORY = 1000  # sync latencies kept for --stats (bounded)
CHUNK = 256 * SLOT  # ring files are streamed in 1 MiB pieces, never loaded whole
WD_COMM = "watchdogd"  # the kernel kthread that pings /dev/watchdog's hardware timer (SBSA, 10 s here)
WD_STALL_SECONDS = 5.0  # it pings about every 5 s (one voluntary switch each): flat for longer = a ping held off
WD_RESCAN_SECONDS = 60.0  # when it cannot be found, look again at most this often (a /proc/*/comm scan)

MEMINFO = ("MemAvailable", "MemFree", "Cached", "Buffers", "Active(file)", "Inactive(file)", "Mapped", "Dirty",
           "Writeback", "AnonPages", "Shmem", "Mlocked", "Unevictable", "SwapFree")
VMSTAT = ("nr_free_pages", "allocstall_normal", "allocstall_movable", "pgscan_direct", "pgscan_kswapd",
          "pgsteal_direct", "pgsteal_kswapd", "compact_stall", "compact_fail", "pswpin", "pswpout", "pgmajfault",
          "workingset_refault_file", "oom_kill")
STAT = ("procs_running", "procs_blocked", "processes", "ctxt")
# file_mapped / unevictable / active_file / inactive_file: whether a job's file pages are only cache (reclaimable) or
# mapped and held (the CPU-memory-ceiling question).
CG_STAT = ("anon", "file", "shmem", "kernel", "file_mapped", "unevictable", "active_file", "inactive_file",
           "pgscan", "pgsteal", "workingset_refault_file")
CG_EVENTS = ("high", "max", "oom", "oom_kill")


def read(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        return os.read(fd, 1 << 16).decode("ascii", "replace")
    finally:
        os.close(fd)


def pairs(text, wanted, sep=None):
    found = {}
    for line in text.splitlines():
        parts = line.split(sep, 1) if sep else line.split(None, 1)
        if len(parts) == 2 and parts[0].rstrip(":") in wanted:
            found[parts[0].rstrip(":")] = parts[1].split()[0]
    return found


def safe_key(text):
    return "".join(c if (c.isascii() and c.isalnum()) or c in "-_." else "_" for c in text)[:40] or "_"


def clean(text, key=False):
    """Printable ASCII without spaces (and without '=' in a key): one character is one byte, so a line is
    exactly one slot, and every token stays key=value."""
    return "".join(c if " " < c <= "~" and not (key and c == "=") else "_" for c in str(text)) or "_"


def read_boot(proc="/proc"):
    return read(os.path.join(proc, "sys/kernel/random/boot_id")).strip().replace("-", "").lower()


class Watchdogd:
    """The kernel's watchdogd kthread pings the hardware watchdog about every 5 s; each ping is one voluntary
    context switch. Per sample it reads two files, /proc/<pid>/stat (comm, and the CPU it last ran on: field 39) and
    /proc/<pid>/status (voluntary_ctxt_switches), and returns wd=<pid>,<cpu>,<switches>,<seconds the count has not
    moved>, plus wd_stall=<seconds> past WD_STALL_SECONDS. The pid is found by comm (/proc/*/comm, lowest pid first)
    at start, and again when the pid is gone or no longer watchdogd; while none is found, at most every
    WD_RESCAN_SECONDS."""

    def __init__(self, proc="/proc", clock=time.monotonic):
        self.proc, self.clock = proc, clock
        self.pid = self.count = self.changed_at = self.scanned_at = None
        self.find()

    def find(self):
        self.scanned_at = self.clock()
        self.pid = self.count = self.changed_at = None
        try:
            names = [n for n in os.listdir(self.proc) if n.isdigit()]
        except OSError:
            return
        for name in sorted(names, key=int):
            try:
                if read(os.path.join(self.proc, name, "comm")).strip() == WD_COMM:
                    self.pid = name
                    return
            except OSError:
                continue  # a process that ended during the scan

    def read_pid(self):
        """(cpu, switches) of self.pid, or None if it is gone or is no longer watchdogd."""
        try:
            stat = read(os.path.join(self.proc, self.pid, "stat"))
            status = read(os.path.join(self.proc, self.pid, "status"))
        except OSError:
            return None
        if stat[stat.index("(") + 1:stat.rindex(")")] != WD_COMM:
            return None
        rest = stat[stat.rindex(")") + 2:].split()  # field 3 onward; comm may hold spaces and parentheses
        return rest[39 - 3], int(pairs(status, ("voluntary_ctxt_switches",))["voluntary_ctxt_switches"])

    def __call__(self):
        now = self.clock()
        got = self.read_pid() if self.pid is not None else None
        if got is None:
            if self.pid is not None or now - self.scanned_at >= WD_RESCAN_SECONDS:
                self.find()  # gone or replaced: look again now; never found: look again after the rescan interval
                got = self.read_pid() if self.pid is not None else None
            if got is None:
                return [("wd", "none")]
        cpu, count = got
        if count != self.count:
            self.count, self.changed_at = count, now
        flat = now - self.changed_at
        fields = [("wd", f"{self.pid},{cpu},{count},{flat:.1f}")]
        if flat > WD_STALL_SECONDS:
            fields.append(("wd_stall", f"{flat:.1f}"))
        return fields


class Sampler:
    """Reads named files only: /proc/{meminfo,stat,vmstat,uptime}, /proc/pressure/{memory,cpu,io},
    /proc/sys/kernel/random/boot_id, /proc/<watchdogd>/{stat,status} (its pid found once by /proc/*/comm), and
    memory.{current,stat,events} under each cgroup passed in."""

    def __init__(self, root="/", clock=time.monotonic):
        self.proc = os.path.join(root, "proc")
        try:
            self.boot = read_boot(self.proc)
        except OSError:
            self.boot = "unknown"  # record anyway; the reader cannot tell boots apart for these records
        self.watchdog = Watchdogd(self.proc, clock)

    def sample(self, cgroups=None):
        """cgroups: {name: directory}. Returns a list of (key, value) strings; a file that can't be read gives
        err.<file>=<errno name> instead of failing the sample."""
        out = []

        def guarded(label, fn):
            try:
                fn()
            except Exception as exc:  # L3: one odd /proc file must never end the recording
                out.append((f"err.{label}", type(exc).__name__))

        def uptime():
            out.append(("up", read(os.path.join(self.proc, "uptime")).split()[0]))

        def meminfo():
            found = pairs(read(os.path.join(self.proc, "meminfo")), MEMINFO)
            out.extend((k, found[k]) for k in MEMINFO if k in found)

        def pressure(kind):
            def run():
                some = full = None
                for line in read(os.path.join(self.proc, "pressure", kind)).splitlines():
                    fields = dict(f.split("=") for f in line.split()[1:])
                    if line.startswith("some"):
                        some = fields
                    elif line.startswith("full"):
                        full = fields
                # some avg10 (%), some total (us), full total (us); totals give 1 s deltas at read time
                out.append((f"psi.{kind}", f"{some['avg10']},{some['total']},{full['total'] if full else ''}"))
            return run

        def stat():
            text = read(os.path.join(self.proc, "stat"))
            cpu = text.split("\n", 1)[0].split()
            if cpu[0] != "cpu":
                raise ValueError("no cpu line")
            ticks = [int(x) for x in cpu[1:]]
            idle, iowait = ticks[3], ticks[4] if len(ticks) > 4 else 0
            out.append(("cpu", f"{sum(ticks[:8]) - idle - iowait},{idle},{iowait}"))  # busy,idle,iowait jiffies
            found = pairs(text, STAT)
            out.extend((k, found[k]) for k in STAT if k in found)

        def vmstat():
            found = pairs(read(os.path.join(self.proc, "vmstat")), VMSTAT)
            out.extend((k, found[k]) for k in VMSTAT if k in found)

        guarded("uptime", uptime)
        guarded("meminfo", meminfo)
        for kind in ("memory", "cpu", "io"):
            guarded(f"psi_{kind}", pressure(kind))
        guarded("stat", stat)
        guarded("vmstat", vmstat)
        guarded("wd", lambda: out.extend(self.watchdog()))
        for name, directory in (cgroups or {}).items():
            name = safe_key(name)
            if not os.path.isdir(directory):
                out.append((f"cg.{name}", "gone"))
                continue

            def cgroup(name=name, directory=directory):
                out.append((f"cg.{name}.current", read(os.path.join(directory, "memory.current")).strip()))
                found = pairs(read(os.path.join(directory, "memory.stat")), CG_STAT)
                out.extend((f"cg.{name}.{k}", found[k]) for k in CG_STAT if k in found)
                found = pairs(read(os.path.join(directory, "memory.events")), CG_EVENTS)
                out.append((f"cg.{name}.events", ",".join(found.get(k, "") for k in CG_EVENTS)))
                for optional, key in (("memory.peak", "peak"), ("memory.pressure", "psi")):
                    try:
                        text = read(os.path.join(directory, optional))
                    except FileNotFoundError:
                        continue
                    if key == "peak":
                        out.append((f"cg.{name}.peak", text.strip()))
                    else:
                        lines = {l.split()[0]: dict(f.split("=") for f in l.split()[1:]) for l in text.splitlines()}
                        out.append((f"cg.{name}.psi", f"{lines['some']['avg10']},{lines['some']['total']},"
                                                      f"{lines.get('full', {}).get('total', '')}"))
            guarded(f"cg.{name}", cgroup)
        return out


class Heartbeat:
    """Reads the daemon's heartbeat file: JSON {"boot": <boot_id>, "mono": <time.monotonic() when written>,
    "loop_alive": bool, "last_tick_age": seconds since the last finished tick (before the first one: since the
    daemon started), "stall_after": seconds, "state": "running" | "stopped"}. CLOCK_MONOTONIC is system-wide
    within one boot, so the ages compare only when the boot matches. A file from another boot, or from a
    stopped daemon, never reads 'ok'; a missing, NaN or negative field reads 'unreadable'.
    The open never blocks on a FIFO or device (O_NONBLOCK, regular files only, at most HEARTBEAT_MAX_BYTES);
    a read that blocks on the disk is bounded by the Recorder, which runs it on its own thread."""

    STATES = ("running", "stopped")

    def __init__(self, path, stall_seconds=STALL_SECONDS, clock=time.monotonic, boot=None, proc="/proc"):
        self.path, self.stall_seconds, self.clock = str(path), stall_seconds, clock
        self.boot = boot if boot is not None else read_boot(proc)

    def read(self):
        fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            info = os.fstat(fd)
            if not stat_module.S_ISREG(info.st_mode) or info.st_size > HEARTBEAT_MAX_BYTES:
                raise ValueError("not a small regular file")
            return os.read(fd, HEARTBEAT_MAX_BYTES + 1)
        finally:
            os.close(fd)

    @staticmethod
    def number(data, key, positive=False):
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                or value < 0 or (positive and value == 0):
            raise ValueError(key)
        return float(value)

    def __call__(self):
        try:
            data = json.loads(self.read())
        except FileNotFoundError:
            return [("daemon", "missing")]
        except (OSError, ValueError):
            return [("daemon", "unreadable")]
        try:
            boot = data["boot"]
            if not isinstance(boot, str) or not boot or not isinstance(data["loop_alive"], bool) \
                    or data["state"] not in self.STATES:
                raise ValueError("boot, loop_alive or state")
            mono = self.number(data, "mono")
            tick = self.number(data, "last_tick_age")
            stall = self.number(data, "stall_after", positive=True)
        except (KeyError, TypeError, ValueError, AttributeError):
            return [("daemon", "unreadable")]
        alive = data["loop_alive"]
        age = self.clock() - mono
        fields = [("hb", f"{age:.1f},{int(alive)},{tick:.1f},{stall:g}")]
        if boot.replace("-", "").lower() != self.boot:
            state = "other_boot"
        elif data["state"] == "stopped":
            state = "stopped"
        elif age < -1.0:  # written "in the future" within this boot: not a time this clock can have shown
            state = "unreadable"
        elif not alive:
            state = "loop_dead"
        elif age + tick > max(stall, self.stall_seconds):
            state = "stalled"  # time since the daemon's last finished tick, as of now
        else:
            state = "ok"
        return fields + [("daemon", state)]


def lock_memory():
    """mlockall(MCL_CURRENT | MCL_FUTURE). Returns "ok" or "failed:<reason>"; never raises."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.mlockall(1 | 2) == 0:
            return "ok"
        code = ctypes.get_errno()
        return f"failed:{errno.errorcode.get(code, code)}"
    except (OSError, AttributeError) as exc:
        return f"failed:{type(exc).__name__}"


def self_memory(proc="/proc"):
    """The recorder's own VmRSS and VmLck in kB, from /proc/self/status."""
    found = pairs(read(os.path.join(proc, "self/status")), ("VmRSS", "VmLck"))
    return f"{found.get('VmRSS', '')},{found.get('VmLck', '')}"


def format_line(seq, wall, boot, fields, slot=SLOT):
    """One slot: fixed length, ends in crc + spaces + newline. Cgroup fields are dropped first if it is too long."""
    head = f"{MAGIC} seq={seq} t={wall:.3f} at={time.strftime('%H:%M:%S', time.localtime(wall))}" \
           f".{int(wall * 1000) % 1000:03d} boot={clean(boot)}"
    room = slot - 1 - len(" crc=00000000")
    body, kept = head, 0
    for key, value in fields:
        piece = f" {clean(key, key=True)}={clean(value)}"
        if len(body) + len(piece) + len(" trunc=9999") > room:
            body += f" trunc={len(fields) - kept}"
            break
        body += piece
        kept += 1
    line = f"{body} crc={zlib.crc32(body.encode()):08x}"
    encoded = (line.ljust(slot - 1) + "\n").encode("ascii")
    if len(encoded) != slot:  # unreachable after clean(); a longer line would run into the next slot
        raise ValueError(f"line is {len(encoded)} bytes, not {slot}")
    return encoded


def parse_line(raw):
    """Returns a dict for a valid record, None for an empty slot, or raises ValueError for a torn/corrupt one."""
    text = raw.decode("ascii", "replace").rstrip(" \n\0")
    if not text or text.startswith("#"):
        return None
    body, sep, crc = text.rpartition(" crc=")
    if not sep or not body.startswith(MAGIC + " ") or f"{zlib.crc32(body.encode()):08x}" != crc:
        raise ValueError("bad crc")
    record = dict(token.split("=", 1) for token in body.split()[1:] if "=" in token)
    record["seq"], record["t"] = int(record["seq"]), float(record["t"])
    record["_line"] = body
    return record


TORN = object()


def iter_records(path):
    """Each valid record, or TORN for a torn/corrupt slot, streaming the file CHUNK bytes at a time. Splits on
    newlines, so a short (truncated) file or a slot torn across its newline costs only the slots it touches.
    A piece with no newline for more than two slots is not a ring line: it is cut and counted as torn."""
    with open(path, "rb", buffering=0) as stream:
        carry = b""
        while True:
            chunk = stream.read(CHUNK)
            pieces = (carry + chunk).split(b"\n") if chunk else [carry]
            carry = pieces.pop() if chunk else b""
            if len(carry) > 2 * SLOT:
                pieces.append(carry)
                carry = b""
            for raw in pieces:
                if not raw.strip(b" \0"):
                    continue
                try:
                    record = parse_line(raw)
                except (ValueError, KeyError):
                    yield TORN
                    continue
                if record is not None:
                    yield record
            if not chunk:
                return


def read_ring(path):
    """All valid records sorted by seq, and the number of torn/corrupt slots (the readers' view; the recorder
    itself only streams)."""
    records, torn = [], 0
    for item in iter_records(path):
        if item is TORN:
            torn += 1
        else:
            records.append(item)
    records.sort(key=lambda r: r["seq"])
    return records, torn


def snapshots(path):
    """Saved previous-boot files, oldest first; never a half-written .new."""
    def mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0
    found = [p for p in Path(path).parent.glob(Path(path).name + ".boot-*") if not p.name.endswith(".new")]
    return sorted(found, key=mtime)


def snapshot_path(path, boot):
    """Where preserve_previous_boot() saves that boot's records."""
    return Path(path).with_name(f"{Path(path).name}.boot-{safe_key(boot)[:12]}")


def looks_like_ring(path, slot=SLOT):
    """A regular file whose first slots hold ring lines or empty slots (checked before overwriting it)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        if not stat_module.S_ISREG(os.fstat(fd).st_mode):
            return False
        head = os.read(fd, 4 * slot)
    finally:
        os.close(fd)
    slots = [head[i:i + slot] for i in range(0, len(head) - slot + 1, slot)]
    return any(s.endswith(b"\n") and (s.startswith(MAGIC.encode() + b" ") or s.startswith(EMPTY.encode()))
               for s in slots)


def write_all(fd, data):
    view = memoryview(data)
    while view:
        done = os.write(fd, view)
        if done <= 0:
            raise OSError(errno.EIO, "write returned 0")
        view = view[done:]


def create_ring(path, slots=SLOTS, slot=SLOT):
    """Pre-write every slot with real bytes and fsync file and directory, so later overwrites are in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    empty = (EMPTY.ljust(slot - 1) + "\n").encode()
    tmp.unlink(missing_ok=True)  # a symlink planted here is removed, never followed
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        chunk = empty * 256
        for start in range(0, slots, 256):
            write_all(fd, chunk if start + 256 <= slots else empty * (slots - start))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _up(record):
    try:
        return float(record["up"])
    except (KeyError, ValueError):
        return None


def previous_boot(path, seconds=120.0, current_boot=None, proc="/proc", boot=None):
    """The newest boot that is not the current one: its records within `seconds` of its last record (measured
    on `up`, the boot's own clock, so a wall-clock step does not move the window), the torn count, and when the
    boot after it started (t - uptime of that boot's first record), with where that came from. Falls back to
    the newest snapshot file if the ring holds no other boot. While the new boot is still overwriting the old
    one's slots, the ring holds only part of it, so that boot's snapshot is merged in; if that file cannot be
    read or was never saved, the ring's part is returned and `snapshot_error` says why. `boot` (an id or a
    prefix) selects that boot instead of the previous one; if it is the current boot, `current` is True and no
    next start is given."""
    if current_boot is None:
        current_boot = read_boot(proc)
    records, torn = read_ring(path)
    ring_records = records
    # L5: an old ring that could not be read, or was not a ring, was moved away: its boot may be missing here.
    moved = any(f"ring={why}" in r.get("rec", "") for r in ring_records
                for why in ("unreadable_moved", "foreign_moved"))
    notes = [f"the ring file found at a start of the recorder could not be used and was moved to {path}.old; "
             f"records in it are not shown here"] if moved else []
    def pick(rows):
        return [r for r in rows if r.get("boot", "").startswith(boot)] if boot else \
            [r for r in rows if r.get("boot") != current_boot]
    other = pick(records)
    records_from_ring = bool(other)
    snapshot_error = None
    if not other:
        for snap in reversed(snapshots(path)):
            try:
                records, torn = read_ring(snap)
            except OSError as exc:  # go on to the next one, but say so
                snapshot_error = f"{snap}: {exc.strerror or exc}"
                continue
            other = pick(records)
            if other:
                break
    if not other:
        return dict(records=[], torn=torn, next_start=None, next_source=None, current=False,
                    snapshot_error=snapshot_error, notes=notes)
    boot = other[-1]["boot"]  # highest seq among the candidates = the boot that ended last
    mine = [r for r in other if r["boot"] == boot]
    snap = snapshot_path(path, boot)
    if records_from_ring and os.path.lexists(snap):
        try:
            saved, snap_torn = read_ring(snap)
        except OSError as exc:
            saved, snap_torn, snapshot_error = [], 0, f"{snap}: {exc.strerror or exc}"
        have = {r["_line"] for r in mine}
        mine += [r for r in saved if r["boot"] == boot and r["_line"] not in have]
        mine.sort(key=lambda r: r["seq"])
        torn += snap_torn
    last = mine[-1]
    end_up, end = _up(last), last["t"]

    def inside(r):
        up = _up(r)
        return up >= end_up - seconds if up is not None and end_up is not None else r["t"] >= end - seconds
    window = [r for r in mine if inside(r)]
    if (records_from_ring and boot != current_boot and not os.path.lexists(snap) and window[0] is mine[0]
            and records[-1]["boot"] != boot and records[-1]["seq"] >= os.path.getsize(path) // SLOT):
        snapshot_error = f"{snap}: not there, and newer records may have overwritten the start of this window"
    if boot == current_boot:
        return dict(records=window, torn=torn, next_start=None, next_source=None, current=True,
                    snapshot_error=snapshot_error, notes=notes)
    # The next boot is the one with the lowest seq after this boot's last. If the ring no longer holds the record
    # right after it, a later boot's snapshot may (L4: not simply the current boot).
    after = next((r for r in ring_records if r["seq"] > last["seq"] and r["boot"] != boot and _up(r) is not None), None)
    if after is None or after["seq"] != last["seq"] + 1:
        for other_snap in snapshots(path):
            try:
                for r in iter_records(other_snap):
                    if (r is not TORN and r["boot"] != boot and r["seq"] > last["seq"] and r["t"] > last["t"]
                            and _up(r) is not None and (after is None or r["seq"] < after["seq"])):
                        after = r
            except OSError as exc:
                snapshot_error = snapshot_error or f"{other_snap}: {exc.strerror or exc}"
    next_start, source = None, None
    if after:
        next_start, source = after["t"] - _up(after), "the next boot's first record"
    elif os.path.exists(os.path.join(proc, "uptime")):
        uptime = float(read(os.path.join(proc, "uptime")).split()[0])
        next_start, source = time.time() - uptime, "the current boot's /proc/uptime"
    return dict(records=window, torn=torn, next_start=next_start, next_source=source, current=False,
                snapshot_error=snapshot_error, notes=notes)


def last_boot(path, seconds=120.0, current_boot=None, proc="/proc"):
    info = previous_boot(path, seconds, current_boot, proc)
    return info["records"], info["torn"]


def _num(record, key, index=None):
    value = record.get(key)
    if value is None:
        return None
    try:
        return float(value.split(",")[index] if index is not None else value)
    except (ValueError, IndexError):
        return None


def _when(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) + f".{int(t * 10) % 10}"


def _gib(kb):
    return f"{kb / 1048576:.1f} GiB"


def _elapsed(a, b):
    """Seconds from record a to record b: on `up` (the boot's own clock) within one boot, else on wall time."""
    if a.get("boot") == b.get("boot") and _up(a) is not None and _up(b) is not None:
        return _up(b) - _up(a)
    return b["t"] - a["t"]


def summarize(records, torn=0, next_start=None, next_source=None, current=False):
    """Plain-language facts about a run of records. Facts only: no causes. Intervals and rates use `up` within
    a boot, so a wall-clock step is reported as a step, not as a gap; counters are compared only within a boot."""
    if not records:
        return ["No records."]
    first, last = records[0], records[-1]
    boots = list(dict.fromkeys(r.get("boot", "?") for r in records))
    span = sum(_elapsed(a, b) for a, b in zip(records, records[1:]) if a.get("boot") == b.get("boot"))
    which = f"boot {boots[-1][:12]}" if len(boots) == 1 else f"{len(boots)} boots (last {boots[-1][:12]})"
    out = [f"Window: {len(records)} records from {_when(first['t'])} to {_when(last['t'])} "
           f"({span:.0f} s of recording), {which}; {torn} torn slots skipped."]
    every_pair = list(zip(records, records[1:]))
    pairs_ = [(a, b) for a, b in every_pair if a.get("boot") == b.get("boot")]

    def lowest(key):
        rows = [(v, r) for r in records if (v := _num(r, key)) is not None]
        return min(rows, key=lambda x: x[0]) if rows else None

    low = lowest("MemAvailable")
    if low:
        start = _num(first, "MemAvailable")
        out.append(f"Lowest MemAvailable: {_gib(low[0])} at {_when(low[1]['t'])}"
                   + (f" (window start: {_gib(start)})." if start is not None else "."))
    low = lowest("MemFree")
    if low:
        start = _num(first, "MemFree")
        out.append(f"Lowest MemFree: {_gib(low[0])} at {_when(low[1]['t'])}"
                   + (f" (window start: {_gib(start)})." if start is not None else "."))
    rows = [(v, r) for r in records if (v := _num(r, "psi.memory", 0)) is not None]
    if rows:
        v, r = max(rows, key=lambda x: x[0])
        out.append(f"Peak memory pressure (some, avg10): {v:.2f}% at {_when(r['t'])}.")
    for label, index in (("some", 1), ("full", 2)):
        rates = []
        for a, b in pairs_:
            x, y, dt = _num(a, "psi.memory", index), _num(b, "psi.memory", index), _elapsed(a, b)
            if x is not None and y is not None and dt > 0 and y >= x:
                rates.append(((y - x) / dt / 1e4, b))
        if rates:
            v, r = max(rates, key=lambda x: x[0])
            out.append(f"Largest share of one interval stalled on memory ({label}): {v:.1f}% at {_when(r['t'])}.")
    rates = []
    for a, b in pairs_:
        x, y, dt = _num(a, "processes"), _num(b, "processes"), _elapsed(a, b)
        if x is not None and y is not None and dt > 0 and y >= x:
            rates.append(((y - x) / dt, b))
    if rates:
        v, r = max(rates, key=lambda x: x[0])
        out.append(f"Peak fork rate: {v:,.0f} new processes/s at {_when(r['t'])}.")
    for label, keys in (("allocstall (direct reclaim stalls)", ("allocstall_normal", "allocstall_movable")),
                        ("compact_stall", ("compact_stall",))):
        def total(r):
            vals = [_num(r, k) for k in keys]
            return None if any(v is None for v in vals) else sum(vals)
        first_up, rise = None, 0
        for a, b in pairs_:
            x, y = total(a), total(b)
            if x is not None and y is not None and y > x:
                first_up = first_up or (b, y - x)
                rise += y - x
        out.append(f"{label}: first increase in this window at {_when(first_up[0]['t'])} (+{first_up[1]:.0f}); "
                   f"+{rise:.0f} in the window." if first_up else f"{label}: no increase in the window.")
    if pairs_:
        gap, r = max(((_elapsed(a, b), b) for a, b in pairs_), key=lambda x: x[0])
        out.append(f"Largest gap between records: {gap:.1f} s, ending {_when(r['t'])}.")
    steps = [((b["t"] - a["t"]) - (_up(b) - _up(a)), a, b) for a, b in pairs_
             if _up(a) is not None and _up(b) is not None]
    steps = [x for x in steps if abs(x[0]) > 2.0]
    if steps:
        step, a, b = max(steps, key=lambda x: abs(x[0]))
        out.append(f"Wall clock stepped by {step:+.0f} s between {_when(a['t'])} and {_when(b['t'])} "
                   f"({len(steps)} step(s)); intervals here are measured on uptime.")
    if len(boots) > 1:
        out.append(f"The window spans {len(boots)} boots; counters are compared only within a boot.")
    # L2: the thread that feeds the hardware watchdog, and sources that could not be read.
    wd = [r for r in records if r.get("wd")]
    stalls = [(v, r) for r in wd if (v := _num(r, "wd_stall")) is not None]
    if stalls:
        v, r = max(stalls, key=lambda x: x[0])
        out.append(f"Hardware watchdog ping: held off for up to {v:.1f} s at {_when(r['t'])} (normal is about 5 s), "
                   f"first seen at {_when(stalls[0][1]['t'])}"
                   + ("; still held off in the last record." if last.get("wd_stall") else "."))
    missing = sum(1 for r in wd if r["wd"] == "none")
    if missing:
        out.append(f"Hardware watchdog ping: its kernel thread was not found in {missing} of {len(wd)} records.")
    if wd and not stalls and missing < len(wd):
        out.append(f"Hardware watchdog ping: never held off for more than {WD_STALL_SECONDS:g} s"
                   + (" in the other records." if missing else "."))
    errors = {}
    for r in records:
        for key, value in r.items():
            if key.startswith("err."):
                errors.setdefault((key[4:], value), []).append(r)
    for (name, value), rows in sorted(errors.items()):
        out.append(f"Could not read {name} ({value}) in {len(rows)} of {len(records)} records, "
                   f"first at {_when(rows[0]['t'])}.")
    states = [(r.get("daemon"), r) for r in records if r.get("daemon")]
    if states:
        bad = [(s, r) for s, r in states if s != "ok"]
        out.append(f"Daemon heartbeat: first '{bad[0][0]}' at {_when(bad[0][1]['t'])}; last state '{states[-1][0]}'."
                   if bad else "Daemon heartbeat: ok in every record.")
    if last.get("rec"):
        out.append(f"Recorder counters in the last record: {last['rec']}.")
    if current:
        out.append(f"Last record {_when(last['t'])}; this is the current boot, still running.")
    elif next_start is not None and next_start < last["t"]:
        out.append(f"Last record {_when(last['t'])}; the next boot's start from {next_source} ({_when(next_start)}) "
                   f"is EARLIER than that: the clock or the boot ids are inconsistent.")
    elif next_start is not None:
        out.append(f"Last record {_when(last['t'])}; the next boot started at {_when(next_start)} "
                   f"(from {next_source}): {next_start - last['t']:.1f} s later. A boot in between with "
                   f"no records left would not show here.")
    else:
        out.append(f"Last record {_when(last['t'])}; when the next boot started is unknown.")
    return out


class RingCreateFailed(RuntimeError):
    """The ring file cannot be created (a full disk): main() exits 1 with this message."""


class RingBusy(RuntimeError):
    pass


class Recorder:
    """Sampling loop in the caller's thread; pwrite + fdatasync in a writer thread; optional extra sources
    (the heartbeat) in their own thread, so a read that blocks never stops sampling."""

    def __init__(self, path, interval=1.0, cgroups=None, slots=SLOTS, slot=SLOT, sampler=None, extra=None,
                 max_pending=None, fdatasync=None, clock=time.monotonic, wall=time.time, mlock="off",
                 give_up_seconds=None):
        max_pending = min(MAX_PENDING, slots // 2) if max_pending is None else max_pending
        if max_pending >= slots:
            raise ValueError("max_pending must be smaller than the ring")
        self.path, self.interval, self.slots, self.slot = Path(path), interval, slots, slot
        self.cgroups = cgroups if callable(cgroups) else (lambda: cgroups or {})
        self.sampler = sampler or Sampler()
        # Callables returning lists of (key, value): the heartbeat now, the daemon's GPU health later.
        self.extra = [extra] if callable(extra) else list(extra or [])
        self.mlock = mlock
        self.max_pending, self.clock, self.wall = max_pending, clock, wall
        self.fdatasync = fdatasync or os.fdatasync
        self.give_up_seconds = WRITE_GIVE_UP_SECONDS if give_up_seconds is None else give_up_seconds
        self.snapshot_error = None
        self.ring_note = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_fd = self.take_lock()
        try:
            try:
                base_seq = self.prepare_ring()
                newest, self.torn_at_start = self.scan(self.path)
            except OSError as exc:  # the old ring cannot be read: never let it stop every start
                base_seq, newest, self.torn_at_start = self.move_unreadable(exc), None, 0
            self.seq = max(base_seq, newest["seq"] + 1 if newest else 0)
            self.snapshot = self.preserve_previous_boot(self.path, newest)
            self.fd = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        except BaseException:
            os.close(self.lock_fd)
            raise
        self.lock = threading.Condition()
        self.pending = collections.deque()
        self.dropped = self.written = self.slow_syncs = self.late = self.samples = 0
        self.write_errors, self.last_write_error, self.fatal = 0, None, None
        self.last_sync_ms = self.max_sync_ms = 0.0
        self.write_began = self.stuck_reported = None  # time.monotonic() of the write now in progress
        self.sync_ms = collections.deque(maxlen=SYNC_HISTORY)  # the newest write+sync batches, for --stats
        self.stopping = threading.Event()
        self.extra_lock = threading.Lock()
        self.extra_wake, self.extra_ready = threading.Event(), threading.Event()
        self.extra_gen = self.extra_result_gen = 0
        self.extra_result, self.extra_busy_since = None, None
        self.writer = threading.Thread(target=self.write_loop, daemon=True, name="noona-blackbox-writer")
        self.writer.start()
        self.reader = None
        if self.extra:
            self.reader = threading.Thread(target=self.extra_loop, daemon=True, name="noona-blackbox-extra")
            self.reader.start()

    # ---- start-up: one recorder per ring, a ring that really is one, the previous boot saved -------------
    def take_lock(self):
        lock = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise RingBusy(f"another recorder is writing {self.path} (lock {lock})")
        return fd

    def prepare_ring(self):
        """Creates the ring if needed. A symlink or a file that is not a ring is moved to .old, never
        written through; a ring of another size has its previous boot saved first, then is moved to .old.
        Returns the seq to continue from (the old ring's newest + 1, or 0)."""
        try:
            info = os.lstat(self.path)
        except FileNotFoundError:
            self.create()
            return 0
        base = 0
        if not stat_module.S_ISREG(info.st_mode) or not looks_like_ring(self.path, self.slot):
            self.ring_note = "foreign_moved"
        elif info.st_size != self.slots * self.slot:
            newest, _ = self.scan(self.path)
            self.preserve_previous_boot(self.path, newest)
            base = newest["seq"] + 1 if newest else 0
            self.ring_note = "resized"
        else:
            return 0
        os.replace(self.path, self.path.with_name(self.path.name + ".old"))
        self.create()
        return base

    def create(self):
        try:
            create_ring(self.path, self.slots, self.slot)
        except OSError as exc:
            name = errno.errorcode.get(exc.errno, type(exc).__name__)
            raise RingCreateFailed(f"cannot create the ring {self.path}: {name} ({exc.strerror or exc})") from exc

    def move_unreadable(self, exc):
        """An I/O error reading the old ring (a bad block) would fail every start, and a unit restarting into it
        would soon be stopped by systemd's start limit. Move it to .old, note it in every record and start fresh.
        Returns the seq to start from."""
        if os.path.lexists(self.path):
            os.replace(self.path, self.path.with_name(self.path.name + ".old"))
        self.create()
        self.ring_note = f"unreadable_moved:{errno.errorcode.get(exc.errno, type(exc).__name__)}"
        return 0

    @staticmethod
    def scan(path):
        """Newest valid record and torn count, streaming: memory does not grow with the ring."""
        newest, torn = None, 0
        for item in iter_records(path):
            if item is TORN:
                torn += 1
            elif newest is None or item["seq"] > newest["seq"]:
                newest = item
        return newest, torn

    def preserve_previous_boot(self, source, newest):
        """The ring overwrites itself in slots*interval seconds; copy the previous boot's records out first,
        streaming. A failure (a full disk) is recorded in every record (snap=failed:...) and recording goes on."""
        for leftover in self.path.parent.glob(self.path.name + ".boot-*.new"):
            leftover.unlink(missing_ok=True)  # we hold the lock: no snapshot is being written
        if newest is None or newest.get("boot") == self.sampler.boot:
            return None
        boot = newest["boot"]
        snap = snapshot_path(self.path, boot)
        if not os.path.lexists(snap):
            tmp = snap.with_name(snap.name + ".new")
            try:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
                try:
                    buffer = bytearray()
                    for item in iter_records(source):
                        if item is not TORN and item.get("boot") == boot:
                            buffer += (item["_line"] + f" crc={zlib.crc32(item['_line'].encode()):08x}\n").encode()
                            if len(buffer) >= CHUNK:
                                write_all(fd, buffer)
                                buffer.clear()
                    write_all(fd, buffer)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.replace(tmp, snap)
            except OSError as exc:
                tmp.unlink(missing_ok=True)
                self.snapshot_error = f"failed:{errno.errorcode.get(exc.errno, type(exc).__name__)}"
                return None
        for extra in snapshots(self.path)[:-KEEP_SNAPSHOTS]:
            extra.unlink(missing_ok=True)
        return snap

    # ---- sampling ----------------------------------------------------------------------------------------------
    def extra_loop(self):
        while True:
            self.extra_wake.wait()
            self.extra_wake.clear()
            if self.stopping.is_set():
                return
            with self.extra_lock:
                generation, self.extra_busy_since = self.extra_gen, time.monotonic()
            fields = []
            for source in self.extra:
                try:
                    fields.extend(source())
                except Exception as exc:  # an optional source must never stop the recording
                    fields.append(("err.extra", type(exc).__name__))
            with self.extra_lock:
                self.extra_result, self.extra_result_gen, self.extra_busy_since = fields, generation, None
            self.extra_ready.set()

    def extra_fields(self):
        """This sample's extra fields: a fresh read if it finishes within EXTRA_WAIT_SECONDS, else
        daemon=read_stuck. An older result is never reused, so a stuck read cannot repeat a stale 'ok'."""
        with self.extra_lock:
            wanted = None
            if self.extra_busy_since is None:
                self.extra_gen += 1
                wanted = self.extra_gen
                self.extra_ready.clear()
                self.extra_wake.set()
        if wanted is not None:
            self.extra_ready.wait(EXTRA_WAIT_SECONDS)
        with self.extra_lock:
            if wanted is not None and self.extra_result_gen == wanted:
                return list(self.extra_result)
            busy = self.extra_busy_since
        stuck = 0.0 if busy is None else time.monotonic() - busy
        return [("daemon", "read_stuck"), ("extra_stuck", f"{stuck:.1f}")]

    def record_once(self):
        """Take one sample and hand it to the writer. Never waits on IO longer than EXTRA_WAIT_SECONDS."""
        start = time.thread_time()
        fields = self.sampler.sample(self.cgroups())
        if self.extra:
            fields.extend(self.extra_fields())
        try:
            fields.append(("me", self_memory()))
        except OSError:
            pass
        stuck = self.stuck_seconds()
        read_us = (time.thread_time() - start) * 1e6
        with self.lock:
            werr = f"{self.write_errors}" + (f":{self.last_write_error}" if self.write_errors else "")
            notes = "".join(f",{k}={v}" for k, v in (("snap", self.snapshot_error), ("ring", self.ring_note)) if v)
            fields.insert(0, ("rec", f"drop={self.dropped},pending={len(self.pending)},sync_ms={self.last_sync_ms:.1f},"
                                  f"slow={self.slow_syncs},late={self.late},cpu_us={read_us:.0f},mlock={self.mlock},"
                                  f"werr={werr}{f',stuck={stuck:.0f}' if stuck > SLOW_SYNC_SECONDS else ''}{notes}"))
            line = format_line(self.seq, self.wall(), self.sampler.boot, fields, self.slot)
            self.pending.append((self.seq, line))
            self.seq += 1
            self.samples += 1
            self.trim_pending()
            self.lock.notify()

    def stuck_seconds(self):
        """How long the write now in progress has taken; 0 when none is."""
        began = self.write_began
        return 0.0 if began is None else time.monotonic() - began

    def report_stuck_write(self):
        """L6: a write that never returns raises nothing, so it would look healthy. Said once per write, on stderr.
        The recorder does not exit: a thread stuck in the kernel would keep the lock and block the next start, while
        this process writes its newest records as soon as the disk answers (stuck=, drop= show the hole)."""
        began, seconds = self.write_began, self.stuck_seconds()
        if began is not None and seconds >= self.give_up_seconds and self.stuck_reported != began:
            self.stuck_reported = began
            print(f"blackbox: a write to {self.path} has not returned for {seconds:.0f} s; nothing is being saved",
                  file=sys.stderr, flush=True)

    def trim_pending(self):
        while len(self.pending) > self.max_pending:
            self.pending.popleft()  # keep the newest: the last seconds before a crash matter most
            self.dropped += 1

    def write_loop(self):
        """The writer thread. Any exception that escapes the batch loop sets `fatal` and stops the recorder, so
        main() exits 1 and systemd restarts it; run() also stops if this thread is gone for any other reason."""
        try:
            self.write_batches()
        except BaseException as exc:
            self.fatal = self.fatal or f"writer thread died: {type(exc).__name__}: {exc}"
            self.stopping.set()
            raise  # the traceback goes to stderr (the journal)

    def write_batches(self):
        """Never ends silently: a failed batch goes back to the queue (newest kept, the rest counted as drops),
        is retried with backoff and counted in every later record; after give_up_seconds without a success the
        recorder stops with `fatal` set, and main() exits 1 so systemd's Restart= starts a fresh process."""
        failing_since, backoff = None, 0.1
        while True:
            with self.lock:
                while not self.pending and not self.stopping.is_set():
                    self.lock.wait()
                if not self.pending:
                    return
                batch = list(self.pending)
                self.pending.clear()
            start = self.write_began = time.monotonic()
            try:
                for seq, line in batch:
                    done = os.pwrite(self.fd, line, (seq % self.slots) * self.slot)
                    if done != len(line):
                        raise OSError(errno.EIO, f"short write: {done} of {len(line)} bytes")
                self.fdatasync(self.fd)
            except OSError as exc:
                self.write_began = None
                now = time.monotonic()
                failing_since = failing_since if failing_since is not None else now
                name = errno.errorcode.get(exc.errno, type(exc).__name__)
                with self.lock:
                    self.write_errors += 1
                    self.last_write_error = name
                    self.pending.extendleft(reversed(batch))
                    self.trim_pending()
                if now - failing_since >= self.give_up_seconds:
                    self.fatal = (f"writes to {self.path} failed for {now - failing_since:.0f} s "
                                  f"({self.write_errors} errors, last {name})")
                    self.stopping.set()
                    return
                if self.stopping.is_set():
                    return  # closing: the pending lines cannot be written
                self.stopping.wait(backoff)
                backoff = min(backoff * 2, WRITE_BACKOFF_MAX)
                continue
            self.write_began = None
            failing_since, backoff = None, 0.1
            took = time.monotonic() - start
            with self.lock:
                self.written += len(batch)
                self.last_sync_ms = took * 1000
                self.max_sync_ms = max(self.max_sync_ms, took * 1000)
                self.sync_ms.append(took * 1000)
                if took > SLOW_SYNC_SECONDS:
                    self.slow_syncs += 1
                self.lock.notify_all()

    def run(self, duration=None):
        """Samples every `interval` on a fixed schedule; a sample that would start late skips to the next slot."""
        start = self.clock()
        next_at = start
        while not self.stopping.is_set():
            if not self.writer.is_alive():
                self.fatal = self.fatal or "writer thread ended while recording"
                break
            if duration is not None and next_at - start >= duration:
                break
            delay = next_at - self.clock()
            if delay > 0 and self.stopping.wait(delay):
                break
            self.record_once()
            self.report_stuck_write()
            next_at += self.interval
            now = self.clock()
            if now > next_at:
                skipped = int((now - next_at) / self.interval) + 1
                self.late += skipped
                next_at += skipped * self.interval

    def close(self, timeout=5.0):
        self.stopping.set()
        self.extra_wake.set()
        with self.lock:
            self.lock.notify_all()
        self.writer.join(timeout)
        if not self.writer.is_alive() and self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.lock_fd is not None:
            os.close(self.lock_fd)  # releases the flock
            self.lock_fd = None

    def stats(self):
        with self.lock:
            return dict(samples=self.samples, written=self.written, dropped=self.dropped, late=self.late,
                        slow_syncs=self.slow_syncs, pending=len(self.pending), torn_at_start=self.torn_at_start,
                        write_errors=self.write_errors, last_write_error=self.last_write_error,
                        max_sync_ms=self.max_sync_ms, fatal=self.fatal)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="noona blackbox", description=__doc__.split("\n")[0])
    parser.add_argument("--ring", default=str(DEFAULT_RING))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="sample into the ring until stopped")
    mode.add_argument("--last-boot", action="store_true", help="print the end of the previous boot")
    mode.add_argument("--tail", type=int, metavar="N", help="print the newest N records")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--slots", type=int, default=SLOTS)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--cgroup", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--stats", help="write recorder stats and sync latencies as JSON here at exit")
    parser.add_argument("--heartbeat", help="the daemon's heartbeat file (read only)")
    parser.add_argument("--stall-seconds", type=float, default=STALL_SECONDS)
    parser.add_argument("--mlock", action="store_true", help="mlockall the recorder; failure is recorded, not fatal")
    parser.add_argument("--summary", action="store_true", help="with --tail: print the summary first")
    parser.add_argument("--boot", help="with --last-boot: this boot id (or prefix) instead of the previous boot")
    args = parser.parse_args(argv)
    if args.tail is not None and args.tail <= 0:
        parser.error("--tail needs a positive number of records")
    if not args.record:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # `... | head` ends quietly
    if args.last_boot:
        info = previous_boot(args.ring, args.seconds, boot=args.boot)
        print(f"Summary of the end of {'boot ' + args.boot if args.boot else 'the previous recorded boot'} "
              f"(facts from the recorder, no interpretation):")
        for line in summarize(info["records"], info["torn"], info["next_start"], info["next_source"],
                              info.get("current", False)):
            print("  " + line)
        for note in info["notes"]:
            print(f"  NOTE: {note}.")
        if info.get("snapshot_error"):
            print(f"  INCOMPLETE: a saved copy of an earlier boot could not be used ({info['snapshot_error']}); "
                  f"records may be missing here.")
        print("Records:")
        for r in info["records"]:
            print(r["_line"])
        return 0 if info["records"] else 1
    if args.tail is not None:
        records, torn = read_ring(args.ring)
        records = records[-args.tail:]
        if args.summary:
            print("Summary (facts from the recorder, no interpretation):")
            for line in summarize(records, torn):
                print("  " + line)
            print("Records:")
        for r in records:
            print(r["_line"])
        print(f"# {torn} torn slots skipped", file=sys.stderr)
        return 0
    mlock = "off"
    if args.mlock:
        threading.stack_size(MLOCK_STACK_BYTES)  # before the writer thread exists
        mlock = lock_memory()
        print(f"blackbox: mlockall {mlock}", file=sys.stderr, flush=True)
    cgroups = dict(item.split("=", 1) for item in args.cgroup)
    sampler = Sampler()
    extra = [Heartbeat(args.heartbeat, args.stall_seconds, boot=sampler.boot)] if args.heartbeat else []
    try:
        recorder = Recorder(args.ring, args.interval, cgroups, slots=args.slots, sampler=sampler, extra=extra,
                            mlock=mlock)
    except RingBusy as exc:
        print(f"blackbox: {exc}", file=sys.stderr)
        return 2
    except RingCreateFailed as exc:
        print(f"blackbox: {exc}; exiting 1 so systemd's Restart= tries again", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"blackbox: cannot start: {exc}; exiting 1 so systemd's Restart= tries again", file=sys.stderr)
        return 1
    # systemd stops units with SIGTERM: finish the pending writes, then exit.
    signal.signal(signal.SIGTERM, lambda signum, frame: recorder.stopping.set())
    try:
        recorder.run(args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        recorder.close()
        if args.stats:
            Path(args.stats).write_text(json.dumps(dict(recorder.stats(), sync_ms=list(recorder.sync_ms))))
    if recorder.fatal:
        print(f"blackbox: giving up so systemd can restart the recorder: {recorder.fatal}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
