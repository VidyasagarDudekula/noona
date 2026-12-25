import contextlib
import ctypes
import errno
import io
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from gpuqueue import blackbox
from gpuqueue.blackbox import Recorder, Sampler, format_line, last_boot, parse_line, read_ring

A, B = "a" * 32, "b" * 32


class FakeSampler:
    def __init__(self, boot=A):
        self.boot = boot

    def sample(self, cgroups=None):
        return [("MemAvailable", "1000"), ("psi.memory", "0.00,1,1")]


class Wall:
    """Wall clock that advances 1 s per call, so record t values are known."""
    def __init__(self, start=1000.0):
        self.now = start - 1

    def __call__(self):
        self.now += 1
        return self.now


def drain(recorder, limit=5.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        stats = recorder.stats()
        if stats["pending"] == 0 and stats["written"] + stats["dropped"] == stats["samples"]:
            return
        time.sleep(0.005)
    raise AssertionError(f"writer did not drain: {recorder.stats()}")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ring = self.dir / "bb.ring"
        self.recorders = []

    def tearDown(self):
        for r in self.recorders:
            r.close()
        self.tmp.cleanup()

    def recorder(self, **kw):
        kw.setdefault("sampler", FakeSampler())
        kw.setdefault("slots", 8)
        r = Recorder(self.ring, **kw)
        self.recorders.append(r)
        return r

    def record(self, r, n):
        for _ in range(n):
            r.record_once()
            drain(r)  # one at a time: these tests are about the ring, not about backlog drops


class RingTests(Base):
    def test_wrap_around_keeps_newest_in_seq_order(self):
        r = self.recorder(slots=5, max_pending=2)
        self.record(r, 12)
        records, torn = read_ring(self.ring)
        self.assertEqual([x["seq"] for x in records], [7, 8, 9, 10, 11],
                         "wrap: the ring must hold the newest 5 records in seq order")
        self.assertEqual(torn, 0)
        self.assertEqual(self.ring.stat().st_size, 5 * blackbox.SLOT, "the ring must never grow")
        for line in self.ring.read_bytes().split(b"\n")[:-1]:
            self.assertEqual(len(line), blackbox.SLOT - 1, "every slot is one fixed-length line")

    def test_torn_slot_and_truncated_file_are_skipped(self):
        r = self.recorder(slots=8)
        self.record(r, 6)
        r.close()
        # A reset mid-write: the first 100 bytes of seq 5's slot hold the start of a newer line, the rest is old.
        newer = format_line(13, 2000.0, A, [("MemAvailable", "7")])
        with open(self.ring, "r+b") as f:
            f.seek(5 * blackbox.SLOT)
            f.write(newer[:100])
        records, torn = read_ring(self.ring)
        self.assertEqual([x["seq"] for x in records], [0, 1, 2, 3, 4], "torn slot (seq 5) must be skipped")
        self.assertEqual(torn, 1, "the torn slot must be counted")
        # Truncated mid-slot (e.g. a ring file cut short): the partial slot is skipped, earlier ones survive.
        os.truncate(self.ring, 3 * blackbox.SLOT + 50)  # cut inside seq 3's text, before its crc
        records, torn = read_ring(self.ring)
        self.assertEqual([x["seq"] for x in records], [0, 1, 2])
        self.assertEqual(torn, 1)

    def test_restart_after_torn_slot_continues_after_newest_valid_record(self):
        r = self.recorder(slots=8)
        self.record(r, 6)
        r.close()
        with open(self.ring, "r+b") as f:
            f.seek(5 * blackbox.SLOT + 40)
            f.write(b"\0" * 50)
        r2 = self.recorder(slots=8)
        self.assertEqual(r2.seq, 5, "restart must resume after the newest valid record")
        self.assertEqual(r2.torn_at_start, 1)
        self.record(r2, 2)
        self.assertEqual([x["seq"] for x in read_ring(self.ring)[0]], [0, 1, 2, 3, 4, 5, 6])

    def test_line_is_fixed_length_and_truncates_cgroups_not_its_own_counters(self):
        fields = [("rec", "drop=3")] + [(f"cg.job{i}.current", "1" * 20) for i in range(400)]
        line = format_line(1, 1000.0, A, fields)
        self.assertEqual(len(line), blackbox.SLOT)
        self.assertTrue(line.endswith(b"\n"))
        record = parse_line(line)
        self.assertEqual(record["rec"], "drop=3")
        self.assertIn("trunc", record)


class SlowSyncTests(Base):
    def test_slow_fsync_does_not_slow_sampling_and_is_counted(self):
        def slow(fd):
            time.sleep(0.4)
        with patch.object(blackbox, "SLOW_SYNC_SECONDS", 0.2):
            r = self.recorder(slots=200, max_pending=3, fdatasync=slow, interval=0.02)
            started = time.monotonic()
            r.run(duration=1.0)  # 50 samples
            took = time.monotonic() - started
        r.close()
        stats = r.stats()
        self.assertLess(took, 1.3, f"sampling took {took:.2f} s for 1 s of samples")
        self.assertGreaterEqual(stats["samples"], 45, f"slow fsync slowed sampling: {stats}")
        self.assertEqual(stats["late"], 0, f"no sample may start late: {stats}")
        self.assertGreater(stats["dropped"], 0, f"backlog overflow must be counted: {stats}")
        self.assertGreater(stats["slow_syncs"], 0, f"slow syncs must be counted: {stats}")
        records, _ = read_ring(self.ring)
        self.assertTrue(any("drop=0" not in x["rec"] for x in records), "the ring itself must carry the drop count")


class BootTests(Base):
    def test_last_boot_returns_previous_boot_only_across_wrap_and_snapshot(self):
        a = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall(1000))
        self.record(a, 10)  # A: seq 0-9, t 1000-1009; ring holds seq 2-9
        a.close()
        b = self.recorder(sampler=FakeSampler(B), slots=8, wall=Wall(5000))
        self.assertEqual(b.seq, 10, "a new boot continues the seq, so it never overwrites the old boot's tail first")
        self.assertIsNotNone(b.snapshot, "the previous boot's records must be copied out on a boot change")
        self.record(b, 3)  # B: seq 10-12 overwrite A's seq 2-4
        records, _ = last_boot(self.ring, seconds=4, current_boot=B)
        self.assertEqual([(x["boot"], x["seq"]) for x in records], [(A, s) for s in (5, 6, 7, 8, 9)],
                         "last 4 s of boot A (t 1005-1009), and nothing from boot B")
        self.record(b, 8)  # B now fills the ring: A is gone from it, only the snapshot has it
        self.assertFalse([x for x in read_ring(self.ring)[0] if x["boot"] == A])
        records, _ = last_boot(self.ring, seconds=100, current_boot=B)
        self.assertEqual([x["seq"] for x in records], list(range(2, 10)), "the snapshot must keep boot A")

    def test_last_boot_is_whole_at_every_point_of_the_overwrite(self):
        """L1: while the new boot overwrote the old one's slots, only what was left in the ring was shown."""
        a = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall(1000))
        self.record(a, 10)  # the ring holds seq 2-9
        a.close()
        b = self.recorder(sampler=FakeSampler(B), slots=8, wall=Wall(5000))
        for written in range(1, 11):
            self.record(b, 1)
            for boot in (None, A[:6]):
                with self.subTest(new_records=written, boot=boot):
                    info = blackbox.previous_boot(self.ring, 100, current_boot=B, boot=boot)
                    self.assertEqual([(x["boot"], x["seq"]) for x in info["records"]], [(A, s) for s in range(2, 10)])
                    self.assertEqual(info["torn"], 0)

    def test_last_boot_counts_a_torn_snapshot_line_once_and_works_without_a_snapshot(self):
        a = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall(1000))
        self.record(a, 8)
        a.close()
        b = self.recorder(sampler=FakeSampler(B), slots=8, wall=Wall(5000))
        self.record(b, 3)  # the ring holds A's seq 3-7
        lines = b.snapshot.read_bytes().split(b"\n")
        lines[1] = lines[1][:-3] + b"zzz"  # seq 1 exists only here
        b.snapshot.write_bytes(b"\n".join(lines))
        info = blackbox.previous_boot(self.ring, 100, current_boot=B)
        self.assertEqual(([x["seq"] for x in info["records"]], info["torn"]), ([0, 2, 3, 4, 5, 6, 7], 1))
        self.record(b, 8)  # A is gone from the ring: the snapshot alone, its torn line still counted once
        info = blackbox.previous_boot(self.ring, 100, current_boot=B)
        self.assertEqual(([x["seq"] for x in info["records"]], info["torn"]), ([0, 2, 3, 4, 5, 6, 7], 1))
        b.snapshot.unlink()
        self.assertEqual(blackbox.previous_boot(self.ring, 100, current_boot=B)["records"], [])

    def test_an_unreadable_snapshot_still_shows_the_ring_and_says_so(self):
        a = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall(1000))
        self.record(a, 8)
        a.close()
        b = self.recorder(sampler=FakeSampler(B), slots=8, wall=Wall(5000))
        self.record(b, 3)
        b.snapshot.unlink()
        b.snapshot.mkdir()  # reading it fails with an OSError
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(blackbox.signal, "signal"):
            self.assertEqual(blackbox.main(["--last-boot", "--ring", str(self.ring), "--boot", A[:6]]), 0)
        self.assertIn("INCOMPLETE", out.getvalue())
        self.assertEqual([x["seq"] for x in blackbox.previous_boot(self.ring, 100, current_boot=B)["records"]],
                         [3, 4, 5, 6, 7])
        self.record(b, 8)  # A is gone from the ring too: no records, but no crash and a reason
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(blackbox.signal, "signal"):
            self.assertEqual(blackbox.main(["--last-boot", "--ring", str(self.ring), "--boot", A[:6]]), 1)
        self.assertIn("INCOMPLETE", out.getvalue())

    def test_a_missing_snapshot_is_reported_only_when_records_may_be_lost(self):
        a = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall(1000))
        self.record(a, 6)
        a.close()
        b = self.recorder(sampler=FakeSampler(B), slots=8, wall=Wall(5000))
        b.snapshot.unlink()

        def info(seconds=100):
            return blackbox.previous_boot(self.ring, seconds, current_boot=B)
        self.record(b, 2)  # seq 6-7 fill empty slots: nothing of A is lost
        self.assertIsNone(info()["snapshot_error"])
        self.record(b, 2)  # seq 8-9 overwrite A's seq 0-1
        self.assertEqual([x["seq"] for x in info()["records"]], [2, 3, 4, 5])
        self.assertIn("overwritten", info()["snapshot_error"])
        self.assertIsNone(info(seconds=1)["snapshot_error"], "the asked-for window is whole")

    def test_the_next_boot_is_the_next_one_not_the_current_one(self):
        """L4: an older boot, read from its snapshot, was given the current boot's start as "the next boot"."""
        C = "c" * 32
        for boot, start in ((A, 1000), (B, 5000), (C, 9000)):
            sampler, ups = FakeSampler(boot), iter(range(100, 200))
            sampler.sample = lambda cgroups=None, ups=ups: [("up", str(next(ups)))]
            r = self.recorder(sampler=sampler, slots=8, wall=Wall(start))
            self.record(r, 9)  # each boot overwrites the whole ring
            r.close()
        info = blackbox.previous_boot(self.ring, 100, current_boot=C, boot=A[:6])
        self.assertEqual({x["boot"] for x in info["records"]}, {A})
        self.assertLess(info["next_start"], 5010)
        self.assertGreater(info["next_start"], 4000)
        self.assertGreater(blackbox.previous_boot(self.ring, 100, current_boot=C)["next_start"], 8000, "B's next is C")

    def test_no_previous_boot(self):
        r = self.recorder(sampler=FakeSampler(A))
        self.record(r, 3)
        self.assertEqual(last_boot(self.ring, current_boot=A)[0], [])


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)  # registered first, so it runs after the os.open spy is removed
        root = Path(self.tmp.name)
        self.root, self.cg = root, root / "cg" / "job1"
        files = {
            "proc/sys/kernel/random/boot_id": "12345678-1234-1234-1234-123456789abc\n",
            "proc/uptime": "100.5 2000.0\n",
            "proc/meminfo": "MemTotal: 100 kB\nMemFree: 10 kB\nMemAvailable: 50 kB\nCached: 5 kB\nDirty: 1 kB\n",
            "proc/pressure/memory": "some avg10=6.23 avg60=1 avg300=0 total=77\nfull avg10=6 avg60=1 avg300=0 total=66\n",
            "proc/pressure/cpu": "some avg10=0.00 avg60=0 avg300=0 total=5\nfull avg10=0 avg60=0 avg300=0 total=0\n",
            "proc/stat": "cpu  10 0 5 100 2 0 1 0 0 0\ncpu0 1 0 0 0 0 0 0 0 0 0\nctxt 9\nprocesses 42\n"
                         "procs_running 3\nprocs_blocked 1\n",
            "proc/vmstat": "nr_free_pages 7\nallocstall_normal 4\ncompact_stall 2\nunrelated 1\n",
            "cg/job1/memory.current": "4096\n",
            "cg/job1/memory.stat": "anon 1000\nfile 2000\nshmem 0\nkernel 5\npgscan 3\n",
            "cg/job1/memory.events": "low 0\nhigh 1\nmax 2\noom 0\noom_kill 0\n",
            "cg/job1/memory.peak": "8192\n",
            "cg/job1/memory.pressure": "some avg10=1.50 avg60=0 avg300=0 total=11\nfull avg10=1 avg60=0 avg300=0 total=9\n",
        }  # no proc/pressure/io: a missing file must give err.*, not a failed sample
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        self.opened = []
        real_open = os.open

        def spy(path, flags, *args, **kw):
            path = os.fspath(path)
            self.opened.append(path)
            if not path.startswith(str(root) + "/"):
                raise PermissionError(f"refused outside the fake root: {path}")
            return real_open(path, flags, *args, **kw)
        for p in (patch("gpuqueue.blackbox.os.open", spy),
                  patch.object(subprocess, "Popen", side_effect=AssertionError("subprocess started")),
                  patch.object(os, "fork", side_effect=AssertionError("fork"), create=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_reads_only_named_proc_and_cgroup_files(self):
        sampler = Sampler(str(self.root))
        fields = dict(sampler.sample({"job1": str(self.cg), "ended": str(self.root / "cg" / "gone")}))
        self.assertEqual(sampler.boot, "12345678123412341234123456789abc")
        self.assertEqual(fields["MemAvailable"], "50")
        self.assertEqual(fields["psi.memory"], "6.23,77,66")
        self.assertEqual(fields["cpu"], "16,100,2")
        self.assertEqual((fields["processes"], fields["procs_blocked"]), ("42", "1"))
        self.assertEqual((fields["allocstall_normal"], fields["compact_stall"]), ("4", "2"))
        self.assertNotIn("unrelated", fields)
        self.assertEqual((fields["cg.job1.current"], fields["cg.job1.anon"]), ("4096", "1000"))
        self.assertEqual(fields["cg.job1.events"], "1,2,0,0")
        self.assertEqual((fields["cg.job1.peak"], fields["cg.job1.psi"]), ("8192", "1.50,11,9"))
        self.assertEqual(fields["cg.ended"], "gone")
        self.assertEqual(fields["err.psi_io"], "FileNotFoundError")
        allowed = {f"proc/{n}" for n in ("sys/kernel/random/boot_id", "uptime", "meminfo", "pressure/memory",
                                         "pressure/cpu", "pressure/io", "stat", "vmstat")}
        allowed |= {f"cg/job1/memory.{n}" for n in ("current", "stat", "events", "peak", "pressure")}
        relative = {os.path.relpath(p, self.root) for p in self.opened}
        self.assertEqual(relative - allowed, set(), "read a file outside the named list")


class HeartbeatTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "heartbeat.json"
        self.now = 1000.0
        self.hb = blackbox.Heartbeat(self.path, stall_seconds=10, clock=lambda: self.now, boot=A)

    def write(self, **data):
        # The format approved by the guide on 2026-12-19 (builder 1 changed this test to it).
        self.path.write_text(json.dumps(dict(dict(boot=A, stall_after=10, state="running"), **data)))

    def test_states(self):
        self.assertEqual(self.hb(), [("daemon", "missing")])
        self.path.write_text("{not json")
        self.assertEqual(self.hb(), [("daemon", "unreadable")])
        self.write(mono=998.0, loop_alive=True, last_tick_age=1.0)
        self.assertEqual(dict(self.hb()), {"hb": "2.0,1,1.0,10", "daemon": "ok"})
        self.now = 1009.5  # file 11.5 s old: the daemon stopped writing it
        self.assertEqual(dict(self.hb())["daemon"], "stalled")
        self.now = 1000.0
        self.write(mono=999.0, loop_alive=True, last_tick_age=12.0)  # fresh file, but no tick for 13 s (N4)
        self.assertEqual(dict(self.hb())["daemon"], "stalled", "a fresh file must not hide a tick that stopped")
        self.write(mono=999.0, loop_alive=False, last_tick_age=0.5)
        self.assertEqual(dict(self.hb())["daemon"], "loop_dead")

    def test_recorder_keeps_sampling_when_an_extra_source_fails(self):
        def broken():
            raise RuntimeError("boom")
        with tempfile.TemporaryDirectory() as d:
            r = Recorder(Path(d) / "r.ring", sampler=FakeSampler(), slots=8, extra=[broken, self.hb])
            try:
                r.record_once()
                drain(r)
            finally:
                r.close()
            record = read_ring(Path(d) / "r.ring")[0][-1]
        self.assertEqual(record["err.extra"], "RuntimeError")
        self.assertEqual(record["daemon"], "missing")
        self.assertIn("mlock=off", record["rec"])
        self.assertRegex(record["me"], r"^\d+,\d*$")


class MlockTests(unittest.TestCase):
    def test_failure_is_reported_not_raised(self):
        class Libc:
            def mlockall(self, flags):
                ctypes.set_errno(errno.ENOMEM)
                return -1
        with patch.object(blackbox.ctypes, "CDLL", lambda *a, **k: Libc()):
            self.assertEqual(blackbox.lock_memory(), "failed:ENOMEM")
        with patch.object(blackbox.ctypes, "CDLL", side_effect=OSError("no libc")):
            self.assertEqual(blackbox.lock_memory(), "failed:OSError")

    def test_process_with_mlock_refused_keeps_recording_and_stops_cleanly_on_sigterm(self):
        """A real recorder process with RLIMIT_MEMLOCK lowered to 64 KiB, so mlockall really fails."""
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"

            def low_memlock():
                resource.setrlimit(resource.RLIMIT_MEMLOCK, (65536, 65536))
            proc = subprocess.Popen(
                [sys.executable, "-m", "gpuqueue.blackbox", "--record", "--mlock", "--ring", str(ring),
                 "--slots", "16", "--interval", "0.1"], cwd=Path(__file__).resolve().parents[1],
                preexec_fn=low_memlock, stderr=subprocess.PIPE, text=True)
            try:
                end = time.monotonic() + 10
                while time.monotonic() < end and (not ring.exists() or len(read_ring(ring)[0]) < 3):
                    time.sleep(0.05)
            finally:
                proc.send_signal(signal.SIGTERM)
                _, err = proc.communicate(timeout=10)
            records = read_ring(ring)[0]
        self.assertEqual(proc.returncode, 0, err)
        self.assertGreaterEqual(len(records), 3, err)
        self.assertIn("mlock=failed:", records[-1]["rec"], "the failure must be in every record")
        self.assertIn("mlockall failed", err)


def synthetic(n=11, boot=A):
    """t = 0..n-1 s. MemAvailable falls 10 -> 1 GiB, lowest at t=8; fork rate peaks 3000/s into t=5; memory
    PSI some total grows 0.5 s in the second ending at t=7; allocstall first rises at t=6, compact at t=9."""
    rows = []
    for i in range(n):
        avail = [10, 9, 8, 7, 6, 5, 4, 3, 1, 2, 2][i] * 1048576
        procs = 1000 + 100 * i + (2900 if i >= 5 else 0)
        some = 1_000_000 + (500_000 if i >= 7 else 0)
        alloc = 5 + (3 if i >= 6 else 0) + (2 if i >= 8 else 0)
        compact = 7 + (1 if i >= 9 else 0)
        fields = [("rec", "drop=0,late=0"), ("up", str(100 + i)), ("MemAvailable", str(avail)),
                  ("MemFree", str(avail // 2)), ("psi.memory", f"{1.5 * i:.2f},{some},{some // 2}"),
                  ("processes", str(procs)), ("allocstall_normal", str(alloc)), ("allocstall_movable", "0"),
                  ("compact_stall", str(compact))]
        rows.append(parse_line(format_line(i, 5000.0 + i, boot, fields)))
    return rows


class SummaryTests(unittest.TestCase):
    def test_facts(self):
        lines = blackbox.summarize(synthetic(), torn=2, next_start=5040.0, next_source="test")
        text = "\n".join(lines)
        at = lambda i: blackbox._when(5000.0 + i)
        self.assertIn(f"Lowest MemAvailable: 1.0 GiB at {at(8)} (window start: 10.0 GiB).", text)
        self.assertIn(f"Peak memory pressure (some, avg10): 15.00% at {at(10)}.", text)
        self.assertIn(f"Largest share of one interval stalled on memory (some): 50.0% at {at(7)}.", text)
        self.assertIn(f"Peak fork rate: 3,000 new processes/s at {at(5)}.", text)
        self.assertIn(f"allocstall (direct reclaim stalls): first increase in this window at {at(6)} (+3); +5 in the window.", text)
        self.assertIn(f"compact_stall: first increase in this window at {at(9)} (+1); +1 in the window.", text)
        self.assertIn("2 torn slots skipped", text)
        self.assertIn(f"the next boot started at {blackbox._when(5040.0)} (from test): 30.0 s later.", text)

    def test_next_boot_start_comes_from_the_next_boots_first_record(self):
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            blackbox.create_ring(ring, 32)
            rows = synthetic(boot=A)
            nxt = format_line(11, 5100.0, B, [("up", "25.0")])
            with open(ring, "r+b") as f:
                for r in rows:
                    f.seek(r["seq"] * blackbox.SLOT)
                    f.write(format_line(r["seq"], r["t"], A, [(k, v) for k, v in r.items()
                                                               if k not in ("seq", "t", "boot", "at", "_line")]))
                f.seek(11 * blackbox.SLOT)
                f.write(nxt)
            info = blackbox.previous_boot(ring, seconds=4, current_boot=B)
        self.assertEqual([r["seq"] for r in info["records"]], [6, 7, 8, 9, 10])
        self.assertEqual(info["next_start"], 5075.0)
        self.assertEqual(info["next_source"], "the next boot's first record")
        # Three boots in the ring (A, then B, then the current C): "previous" is B; --boot selects A.
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            blackbox.create_ring(ring, 8)
            with open(ring, "r+b") as f:
                for seq, (boot, t, up) in enumerate([(A, 100.0, "50"), (A, 101.0, "51"), (B, 300.0, "20"),
                                                     ("c" * 32, 900.0, "30")]):
                    f.seek(seq * blackbox.SLOT)
                    f.write(format_line(seq, t, boot, [("up", up)]))
            prev = blackbox.previous_boot(ring, current_boot="c" * 32)
            older = blackbox.previous_boot(ring, current_boot="c" * 32, boot="aaaa")
        self.assertEqual({r["boot"] for r in prev["records"]}, {B})
        self.assertEqual(prev["next_start"], 870.0)
        self.assertEqual([r["seq"] for r in older["records"]], [0, 1])
        self.assertEqual(older["next_start"], 280.0)

    def test_inconsistent_next_boot_is_flagged_not_printed_as_negative(self):
        text = "\n".join(blackbox.summarize(synthetic(), next_start=4000.0, next_source="x"))
        self.assertIn("is EARLIER than that", text)
        self.assertNotIn("s later", text)



# =================================================================================================================
# Attacks by builder 1 (adversarial review of the black box, 2026-12-19), with their assertions unchanged,
# except X8 (the fix refuses the second writer; see the test). Each one failed on blackbox.py df5a1c03 for the reason in its message.
import random
import threading

from gpuqueue.blackbox import Heartbeat, previous_boot, summarize

REPO = str(Path(__file__).resolve().parents[1])
C = "c" * 32

class AttackBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bb-attack-")
        self.dir = Path(self.tmp.name)
        self.ring = self.dir / "bb.ring"
        self.recorders = []

    def tearDown(self):
        for r in self.recorders:
            r.close()
        self.tmp.cleanup()

    def recorder(self, path=None, **kw):
        kw.setdefault("sampler", FakeSampler())
        kw.setdefault("slots", 8)
        r = Recorder(path or self.ring, **kw)
        self.recorders.append(r)
        return r

    def fill(self, r, n):
        for _ in range(n):
            r.record_once()
            drain(r)


class Fields(FakeSampler):
    def __init__(self, fields, boot=A):
        super().__init__(boot)
        self.fields = fields

    def sample(self, cgroups=None):
        return list(self.fields)


# ---- X1: a non-ASCII key makes the slot longer than SLOT bytes ----------------------------------------
class NonAscii(AttackBase):
    def test_x1a_safe_key_lets_non_ascii_through_and_slot_overflows(self):
        key = blackbox.safe_key("jöb-ü")
        line = format_line(0, 1000.0, A, [(f"cg.{key}.{k}", "1") for k in blackbox.CG_STAT])
        self.assertEqual(len(line), blackbox.SLOT, f"X1: safe_key kept {key!r}; slot is {len(line)} bytes, not "
                                                   f"{blackbox.SLOT}: pwrite runs into the next slot")

    def test_x1b_record_with_non_ascii_key_is_rejected_by_its_own_reader(self):
        r = self.recorder(sampler=Fields([("cg.jöb.current", "4096")]))
        self.fill(r, 1)
        records, torn = read_ring(self.ring)
        self.assertEqual((len(records), torn), (1, 0), "X1: the reader decodes ASCII-with-replace, so the CRC of "
                                                       "a UTF-8 record never matches: the record is counted torn")

    def test_x1c_last_slot_overflow_grows_the_ring_and_the_next_start_discards_it(self):
        r = self.recorder(sampler=Fields([(f"cg.{'ü' * 40}.{k}", "1") for k in blackbox.CG_STAT]), slots=4)
        self.fill(r, 4)  # slot 3 is the last one
        size = self.ring.stat().st_size
        r.close()
        self.recorders.remove(r)
        self.assertEqual(size, 4 * blackbox.SLOT, f"X1: ring grew to {size} bytes; the next start sees the wrong "
                                                  f"size and moves the whole ring to .old")


# ---- X2: sync_ms grows by one float per written batch, for ever -----------------------------------------
class Growth(AttackBase):
    def test_x2_sync_ms_list_is_unbounded(self):
        r = self.recorder(slots=16, fdatasync=lambda fd: None)
        for _ in range(3000):
            r.record_once()
            drain(r)
        self.assertLessEqual(len(r.sync_ms), 1000, f"X2: sync_ms holds {len(r.sync_ms)} entries after 3000 samples "
                                                   f"(one per batch, never trimmed): ~86 400 a day at 1 Hz")


# ---- X3: an error in the writer thread ends it silently -------------------------------------------------
class WriterErrors(AttackBase):
    def test_x3_one_eio_from_fdatasync_kills_the_writer_and_nothing_is_written_again(self):
        calls = [0]

        def flaky(fd):
            calls[0] += 1
            if calls[0] == 2:
                raise OSError(errno.EIO, "Input/output error")
        r = self.recorder(fdatasync=flaky)
        self.fill(r, 1)
        r.record_once()  # this batch's fdatasync fails
        time.sleep(0.2)
        for _ in range(5):
            r.record_once()
        time.sleep(0.3)
        stats = r.stats()
        self.assertTrue(r.writer.is_alive(), f"X3: writer thread died on one EIO; samples keep coming, nothing is "
                                             f"written or counted on disk any more: {stats}")


# ---- X4: a full disk while saving the previous boot stops the recorder from starting -------------------
class FullDisk(AttackBase):
    def test_x4_enospc_on_snapshot_prevents_start(self):
        old = self.recorder(sampler=FakeSampler(A))
        self.fill(old, 3)
        old.close()
        self.recorders.remove(old)
        real = os.write

        def full(fd, data):
            if len(data) > 0 and os.readlink(f"/proc/self/fd/{fd}").endswith(".new"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, data)
        try:
            with patch("gpuqueue.blackbox.os.write", full):
                self.recorder(sampler=FakeSampler(B))
        except OSError as exc:
            self.fail(f"X4: Recorder() raised {exc!r} while saving the previous boot: on a full disk the recorder "
                      f"does not start at all (the ring itself is preallocated and would have worked)")
        leftovers = sorted(p.name for p in self.dir.glob("bb.ring.boot-*"))
        self.assertEqual([n for n in leftovers if n.endswith(".new")], [], f"leftover partial snapshot {leftovers}")


# ---- X5: heartbeat states that read as 'ok' when they should not ----------------------------------------
class HeartbeatFooled(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "heartbeat.json"

    def state(self, now=100.0, **change):
        """The state of a heartbeat that is healthy at t=100 but for `change`: one fault at a time."""
        data = dict(boot=A, mono=99.5, state="running", loop_alive=True, last_tick_age=0.2, stall_after=10.0)
        data.update(change)
        self.path.write_text(json.dumps(data))
        return dict(Heartbeat(self.path, 10, clock=lambda: now, boot=A)())["daemon"]

    def test_x5_control_the_unchanged_heartbeat_is_ok(self):
        self.assertEqual(self.state(), "ok", "without this the tests below would prove nothing")

    def test_x5a_previous_boot_file_reads_ok(self):
        # After a reboot the daemon has not written yet: the file is from the last boot, whose clock ran to 6 days.
        self.assertEqual(self.state(now=30.0, boot=B, mono=518400.0), "other_boot")
        self.assertEqual(self.state(now=30.0, mono=518400.0), "unreadable", "a time from the future of this boot")

    def test_x5b_no_tick_ever_finished_reads_ok(self):
        self.assertEqual(self.state(last_tick_age=None), "unreadable")
        self.assertEqual(self.state(last_tick_age=60.0), "stalled")  # what the daemon writes now

    def test_x5c_nan_mono_reads_ok(self):
        self.assertEqual(self.state(mono=float("nan")), "unreadable", "NaN compares false, so it could read as ok")

    def test_x5d_blocking_heartbeat_read_stalls_sampling(self):
        # A read that really blocks (a page-cache miss during an IO stall). A FIFO would not: the open refuses it.
        entered, let_go = threading.Event(), threading.Event()

        def blocks(heartbeat):
            entered.set()
            let_go.wait(10)
            return b"{}"
        ring = Path(self.tmp.name) / "r.ring"
        with patch.object(Heartbeat, "read", blocks):
            r = Recorder(ring, sampler=FakeSampler(), slots=8, extra=[Heartbeat(self.path, 10, boot=A)])
            try:
                began = time.monotonic()
                r.record_once()
                took = time.monotonic() - began
                self.assertTrue(entered.is_set())
                drain(r)
                self.assertEqual(read_ring(ring)[0][-1]["daemon"], "read_stuck")
            finally:
                let_go.set()
                r.close()
        self.assertLess(took, 2.0, "X5d: a heartbeat read that blocks stops the whole sampling loop")


# ---- X6: wall-clock steps inside one boot become 'facts' -------------------------------------------------
def rows(n, boot=A, step_at=None, step=0.0):
    out = []
    for i in range(n):
        t = 5000.0 + i + (step if step_at is not None and i >= step_at else 0.0)
        fields = [("up", str(100 + i)), ("MemAvailable", str(1048576 * 10)), ("MemFree", str(1048576 * 5)),
                  ("processes", str(1000 + 10 * i))]
        out.append(parse_line(format_line(i, t, boot, fields)))
    return out


class ClockSteps(unittest.TestCase):
    def test_x6a_forward_step_is_reported_as_a_gap(self):
        text = "\n".join(summarize(rows(60, step_at=30, step=3600.0)))
        self.assertNotIn("Largest gap between records: 3601", text,
                         "X6a: an NTP step forward is stated as a 1-hour gap; `up` shows 1 s steps throughout")

    def test_x6b_backward_step_breaks_the_window(self):
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            blackbox.create_ring(ring, 400)
            fd = os.open(ring, os.O_RDWR)
            for i, r in enumerate(rows(300, boot=A, step_at=200, step=-3600.0)):
                os.pwrite(fd, format_line(i, r["t"], A, [(k, r[k]) for k in ("up", "MemAvailable", "MemFree")]),
                          i * blackbox.SLOT)
            os.close(fd)
            info = previous_boot(ring, 120.0, current_boot=B, proc=d)
        span = int(info["records"][-1]["up"]) - int(info["records"][0]["up"])
        self.assertLessEqual(span, 120, f"X6b: --last-boot --seconds 120 returned {len(info['records'])} records "
                                        f"spanning {span} s of uptime after a 1 h backward wall step")


# ---- X7: the summary crashes on a record without meminfo -------------------------------------------------
class SummaryCrash(unittest.TestCase):
    def test_x7_first_record_without_meminfo(self):
        first = parse_line(format_line(0, 5000.0, A, [("up", "100"), ("err.meminfo", "OSError")]))
        second = parse_line(format_line(1, 5001.0, A, [("up", "101"), ("MemAvailable", "1048576"),
                                                       ("MemFree", "524288")]))
        try:
            summarize([first, second])
        except TypeError as exc:
            self.fail(f"X7: summarize() raised {exc!r}: --last-boot prints a traceback instead of the summary")


# ---- X8: two recorders on one ring ------------------------------------------------------------------------
class TwoWriters(AttackBase):
    def test_x8_second_recorder_on_same_ring_is_refused(self):
        # Changed by builder 1 with the fix: the original test let two recorders write and found 3 of 6 samples
        # kept. A second recorder is now refused (flock), so nothing is overwritten.
        a = self.recorder()
        with self.assertRaises(blackbox.RingBusy):
            self.recorder()  # e.g. a manual `blackbox --record` while the service runs
        for _ in range(6):
            a.record_once(); drain(a)
        seqs = [r["seq"] for r in read_ring(self.ring)[0]]
        self.assertEqual(len(seqs), len(set(seqs)), f"X8: duplicate seqs {seqs}")
        self.assertEqual(len(seqs), 6, f"X8: 6 samples taken, {len(seqs)} kept (seqs {seqs})")


# ---- X9: paths are followed and other files are overwritten ---------------------------------------------
class Paths(AttackBase):
    def test_x9a_symlink_at_ring_tmp_truncates_its_target(self):
        victim = self.dir / "victim.txt"
        victim.write_text("precious\n")
        (self.dir / "bb.ring.new").symlink_to(victim)
        self.recorder()
        self.assertEqual(victim.read_text(), "precious\n", "X9a: create_ring opened ring.new with O_TRUNC through "
                                                           "a symlink and overwrote its target")

    def test_x9b_foreign_file_of_the_right_size_is_overwritten(self):
        self.ring.write_bytes(b"x" * (8 * blackbox.SLOT))  # not a ring, but exactly slots*SLOT bytes
        r = self.recorder()
        self.fill(r, 1)
        # Changed by builder 1 with the fix: the foreign file is moved aside to .old, not left at the ring path.
        self.assertEqual((self.dir / "bb.ring.old").read_bytes(), b"x" * (8 * blackbox.SLOT),
                         "X9b: a non-ring file of the right size is taken as a ring and overwritten slot by slot")


# ---- X10: a ring-size change hides the previous boot from --last-boot -------------------------------------
class SizeChange(AttackBase):
    def test_x10_previous_boot_lost_after_slots_change(self):
        old = self.recorder(sampler=FakeSampler(A), slots=8, wall=Wall())
        self.fill(old, 3)
        old.close()
        self.recorders.remove(old)
        self.recorder(sampler=FakeSampler(B), slots=16)  # new unit default or --slots changed
        info = previous_boot(self.ring, 120.0, current_boot=B, proc=str(self.dir))
        self.assertTrue(info["records"], "X10: boot A's records went to bb.ring.old, which neither the snapshot "
                                         "step nor --last-boot reads")


# ---- X11: --boot <current boot> reports a clock inconsistency that is not there ---------------------------
class CurrentBoot(AttackBase):
    def test_x11_selecting_the_current_boot_flags_false_inconsistency(self):
        r = self.recorder(sampler=Fields([("up", "50")], boot=B), wall=lambda: time.time())
        self.fill(r, 2)
        proc = self.dir / "proc"
        proc.mkdir()
        (proc / "uptime").write_text("50.0 10.0\n")
        info = previous_boot(self.ring, 120.0, current_boot=B, proc=str(proc), boot=B[:8])
        text = "\n".join(summarize(info["records"], info["torn"], info["next_start"], info["next_source"]))
        self.assertNotIn("EARLIER", text, "X11: --last-boot --boot <current> says the clock or boot ids are "
                                          "inconsistent; it is simply the running boot")


# ---- C1: what the recorder process opens, over real /proc (claim 1) ----------------------------------------
class OpenAudit(unittest.TestCase):
    def test_c1_only_named_files_no_process_no_dev(self):
        with tempfile.TemporaryDirectory() as d:
            hb = Path(d) / "heartbeat.json"
            hb.write_text(json.dumps(dict(mono=time.monotonic(), loop_alive=True, last_tick_age=0.1)))
            script = f"""
import sys, json
events = []
def hook(name, args):
    if name in ("open", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty",
                "ctypes.dlopen"):
        events.append((name, str(args[0]) if args else ""))
sys.addaudithook(hook)
from gpuqueue import blackbox
r = blackbox.Recorder({str(Path(d) / 'r.ring')!r}, slots=8, extra=[blackbox.Heartbeat({str(hb)!r})])
events.clear()
for _ in range(3):
    r.record_once()
r.close()
print(json.dumps(events))
"""
            out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30,
                                 env=dict(os.environ, PYTHONPATH=REPO))
        self.assertEqual(out.returncode, 0, out.stderr)
        events = json.loads(out.stdout)
        paths = sorted({p for n, p in events if n == "open"})
        bad = [p for p in paths if not (p.startswith("/proc/") or p == str(hb) or p.startswith(d))]
        other = [e for e in events if e[0] != "open"]
        self.assertEqual((bad, other), ([], []), f"C1: opened {paths}")
        self.assertFalse(any(p.startswith("/dev") or "nvidia" in p for p in paths), paths)


# ---- C6: memory at start with a full ring of the previous boot (claim 6) ------------------------------------
class StartMemory(unittest.TestCase):
    def test_c6_peak_rss_building_the_snapshot(self):
        results = {}
        with tempfile.TemporaryDirectory() as d:
            for slots in (450, 900, 1800):
                ring = Path(d) / f"r{slots}.ring"
                blackbox.create_ring(ring, slots)
                fd = os.open(ring, os.O_RDWR)
                fields = [(f"k{i:02d}", "1234567890") for i in range(110)]  # ~1.9 KB, like a real line
                for i in range(slots):
                    os.pwrite(fd, format_line(i, 5000.0 + i, A, fields), i * blackbox.SLOT)
                os.close(fd)
                script = f"""
import resource, sys
from gpuqueue import blackbox
from test_blackbox import FakeSampler
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r = blackbox.Recorder({str(ring)!r}, slots={slots}, sampler=FakeSampler({B!r}))
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss = int([l for l in open('/proc/self/status') if l.startswith('VmRSS')][0].split()[1])
r.close()
print(base, peak, rss)
"""
                out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                                     env=dict(os.environ, PYTHONPATH=f"{REPO}:{REPO}/tests"))
                self.assertEqual(out.returncode, 0, out.stderr)
                results[slots] = [int(x) // 1024 for x in out.stdout.split()]  # MiB
        print(f"\nC6 start memory (MiB: before, peak, after) by ring slots: {results}", file=sys.stderr)
        base, peak, _ = results[1800]
        per_slot = (results[1800][1] - results[900][1]) / 900
        full = peak + per_slot * 1800
        self.assertLess(full, 128, f"C6: extrapolated start peak for 3600 slots ~{full:.0f} MiB (measured {results})")


class Claim2Tear(unittest.TestCase):
    def test_every_byte_tear_point_gives_old_new_or_rejected(self):
        """A reset mid-pwrite leaves new[:k] + old[k:]. Every k, several line-length pairs."""
        short = [("MemAvailable", "1")]
        long_ = [(f"k{i}", "9" * 30) for i in range(80)]
        empty = (blackbox.EMPTY.ljust(blackbox.SLOT - 1) + "\n").encode()
        pairs = [(empty, format_line(9, 2.0, B, short)), (format_line(1, 1.0, A, long_), format_line(9, 2.0, B, short)),
                 (format_line(1, 1.0, A, short), format_line(9, 2.0, B, long_)),
                 (format_line(1, 1.0, A, long_), format_line(9, 2.0, B, long_))]
        accepted_wrong = []
        for old, new in pairs:
            ok_old, ok_new = parse_line(old), parse_line(new)
            for k in range(len(new) + 1):
                try:
                    got = parse_line(new[:k] + old[k:])
                except (ValueError, KeyError):
                    continue
                if got not in (None, ok_old, ok_new) and got != ok_old and got != ok_new:
                    accepted_wrong.append((k, got.get("seq")))
        self.assertEqual(accepted_wrong, [], "a torn slot was accepted as a record that was never written")

    def test_sigkill_restart_cycles_continue_after_newest(self):
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            rng = random.Random(7)
            starts = []
            for cycle in range(15):
                before = read_ring(ring)[0] if ring.exists() else []
                p = subprocess.Popen([sys.executable, "-m", "gpuqueue.blackbox", "--record", "--ring", str(ring),
                                      "--slots", "64", "--interval", "0.02"], stderr=subprocess.DEVNULL, cwd=REPO)
                time.sleep(0.25 + rng.random() * 0.3)
                p.send_signal(signal.SIGKILL)
                p.wait()
                after, torn = read_ring(ring)
                seqs = [r["seq"] for r in after]
                self.assertEqual(len(seqs), len(set(seqs)), f"cycle {cycle}: duplicate seqs")
                new = [r for r in after if not before or r["seq"] > before[-1]["seq"]]
                if before and new:
                    self.assertEqual(new[0]["seq"], before[-1]["seq"] + 1, f"cycle {cycle}: did not continue at newest+1")
                starts.append((len(new), torn))
            print(f"\nkill cycles (new records, torn): {starts}", file=sys.stderr)


class Claim4Boots(unittest.TestCase):
    def test_three_boots_and_wrap(self):
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            wall = Wall()
            for boot, n in ((A, 6), (B, 5), (C, 3)):
                r = Recorder(ring, slots=8, sampler=type("S", (FakeSampler,), {"sample": lambda self, cg=None: [("up", "10")]})(boot), wall=wall)
                for _ in range(n):
                    r.record_once(); drain(r)
                r.close()
            info = previous_boot(ring, 120.0, current_boot=C, proc=d)
            boots = {x["boot"] for x in info["records"]}
            self.assertEqual(boots, {B}, f"previous boot should be B, got {boots}")
            self.assertEqual(info["next_source"], "the next boot's first record")
            snaps = sorted(p.name for p in Path(d).glob("r.ring.boot-*"))
            self.assertEqual(len(snaps), 2, snaps)




# =================================================================================================================
# Builder 1's tests for the fixes (blackbox-fixes.md), beyond the copied attacks.
class WriterErrorFixes(AttackBase):
    def records(self):
        return read_ring(self.ring)[0]

    def test_eio_once_is_retried_and_counted_in_every_later_record(self):
        calls = [0]

        def once(fd):
            calls[0] += 1
            if calls[0] == 2:
                raise OSError(errno.EIO, "Input/output error")
        r = self.recorder(fdatasync=once)
        for _ in range(4):
            r.record_once()
            drain(r)
        records = self.records()
        self.assertEqual([x["seq"] for x in records], [0, 1, 2, 3], "the failed batch must be written on retry")
        self.assertIn("werr=0", records[0]["rec"])
        for x in records[2:]:
            self.assertIn("werr=1:EIO", x["rec"], "the error and its count belong in every later record")
        self.assertTrue(r.writer.is_alive())

    def test_enospc_from_pwrite_is_retried(self):
        real, calls = os.pwrite, [0]

        def full_once(fd, data, offset):
            calls[0] += 1
            if calls[0] == 1:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, data, offset)
        r = self.recorder()
        with patch("gpuqueue.blackbox.os.pwrite", full_once):
            for _ in range(3):
                r.record_once()
                drain(r)
        self.assertEqual([x["seq"] for x in self.records()], [0, 1, 2])
        self.assertIn("werr=1:ENOSPC", self.records()[-1]["rec"])

    def test_short_write_counts_as_an_error(self):
        real, calls = os.pwrite, [0]

        def short_once(fd, data, offset):
            calls[0] += 1
            return 10 if calls[0] == 1 else real(fd, data, offset)
        r = self.recorder()
        with patch("gpuqueue.blackbox.os.pwrite", short_once):
            for _ in range(2):
                r.record_once()
                drain(r)
        self.assertEqual([x["seq"] for x in self.records()], [0, 1])
        self.assertIn("werr=1:EIO", self.records()[-1]["rec"])

    def test_eio_forever_stops_the_recorder_and_main_exits_1(self):
        def broken(fd):
            raise OSError(errno.EIO, "Input/output error")
        r = self.recorder(fdatasync=broken, give_up_seconds=0.5, interval=0.05)
        began = time.monotonic()
        r.run(duration=10)
        self.assertLess(time.monotonic() - began, 3, "run() must end once the writer gives up")
        self.assertIn("failed for", r.fatal or "")
        self.assertGreater(r.stats()["write_errors"], 1)
        with patch.object(os, "fdatasync", broken), patch.object(blackbox, "WRITE_GIVE_UP_SECONDS", 0.5), \
                patch("sys.stderr", new_callable=lambda: open(os.devnull, "w")):
            code = blackbox.main(["--record", "--ring", str(self.dir / "m.ring"), "--slots", "8",
                                  "--interval", "0.05", "--duration", "10"])
        self.assertEqual(code, 1, "systemd's Restart= needs a non-zero exit")

    def test_second_recorder_process_exits_2(self):
        a = self.recorder()
        with patch("sys.stderr", new_callable=lambda: open(os.devnull, "w")):
            code = blackbox.main(["--record", "--ring", str(self.ring), "--slots", "8", "--duration", "0.1"])
        self.assertEqual(code, 2)
        a.close()
        self.assertIsNotNone(self.recorder(), "the lock is released on close")


class HeartbeatFormat(unittest.TestCase):
    """The format approved by the guide: {boot, mono, loop_alive, last_tick_age, stall_after, state}."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "heartbeat.json"
        self.now = 1000.0

    def state(self, raw=None, **changes):
        data = dict(boot=A, mono=999.0, loop_alive=True, last_tick_age=0.5, stall_after=10, state="running")
        data.update(changes)
        self.path.write_text(raw if raw is not None else json.dumps(data))
        return dict(Heartbeat(self.path, 10, clock=lambda: self.now, boot=A)())["daemon"]

    def test_states(self):
        self.assertEqual(self.state(), "ok")
        self.assertEqual(self.state(boot="A" * 8 + "-" + "a" * 24), "ok", "dashes and case in boot ids are ignored")
        self.assertEqual(self.state(boot=B, mono=1.0), "other_boot", "X5a: a file from another boot")
        self.assertEqual(self.state(state="stopped"), "stopped")
        self.assertEqual(self.state(loop_alive=False), "loop_dead")
        self.assertEqual(self.state(last_tick_age=12.0), "stalled")
        self.assertEqual(self.state(stall_after=30, last_tick_age=12.0), "ok", "the daemon's own stall_after")
        self.assertEqual(self.state(stall_after=3, last_tick_age=5.0), "ok", "--stall-seconds is a floor")
        for bad in (dict(last_tick_age=None), dict(last_tick_age=-1), dict(mono=-5), dict(stall_after=0),
                    dict(state="weird"), dict(loop_alive=1), dict(boot=""), dict(mono=True)):
            with self.subTest(bad=bad):
                self.assertEqual(self.state(**bad), "unreadable")
        self.assertEqual(self.state(raw='{"boot": "%s", "mono": NaN, "loop_alive": true, "last_tick_age": 0, '
                                       '"stall_after": 10, "state": "running"}' % A), "unreadable")
        self.assertEqual(self.state(mono=1005.0), "unreadable", "mono in the future within this boot")
        self.assertEqual(self.state(raw="[1, 2]"), "unreadable")
        for key in ("boot", "mono", "loop_alive", "last_tick_age", "stall_after", "state"):
            data = dict(boot=A, mono=999.0, loop_alive=True, last_tick_age=0.5, stall_after=10, state="running")
            del data[key]
            with self.subTest(missing=key):
                self.assertEqual(self.state(raw=json.dumps(data)), "unreadable")

    def test_fifo_and_oversize_file_do_not_block(self):
        fifo = Path(self.tmp.name) / "hb.fifo"
        os.mkfifo(fifo)
        result = []
        reader = threading.Thread(target=lambda: result.append(dict(Heartbeat(fifo, 10, boot=A)())), daemon=True)
        reader.start()
        reader.join(2.0)
        if reader.is_alive():  # release the blocked open so the thread ends, then fail
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            reader.join(5)
            self.fail("the heartbeat open blocked on a FIFO")
        self.assertEqual(result[0]["daemon"], "unreadable")
        self.path.write_text(" " * (blackbox.HEARTBEAT_MAX_BYTES + 1))
        self.assertEqual(dict(Heartbeat(self.path, 10, boot=A)())["daemon"], "unreadable")

    def test_symlink_is_not_followed(self):
        target = Path(self.tmp.name) / "real.json"
        target.write_text(json.dumps(dict(boot=A, mono=999.0, loop_alive=True, last_tick_age=0.5, stall_after=10,
                                          state="running")))
        self.path.symlink_to(target)
        self.assertEqual(dict(Heartbeat(self.path, 10, clock=lambda: 1000.0, boot=A)())["daemon"], "unreadable")

    def test_stuck_read_records_read_stuck_and_never_a_stale_ok(self):
        release, calls = threading.Event(), [0]

        def source():
            calls[0] += 1
            if calls[0] == 2:
                release.wait(10)  # a read blocked on the disk
            return [("daemon", "ok")]
        with tempfile.TemporaryDirectory() as d:
            r = Recorder(Path(d) / "r.ring", sampler=FakeSampler(), slots=16, extra=[source])
            try:
                timings, states = [], []
                for _ in range(4):
                    began = time.monotonic()
                    r.record_once()
                    timings.append(time.monotonic() - began)
                drain(r)
                states = [x.get("daemon") for x in read_ring(Path(d) / "r.ring")[0]]
                release.set()
                time.sleep(0.05)
                r.record_once()
                drain(r)
                after = read_ring(Path(d) / "r.ring")[0][-1].get("daemon")
            finally:
                release.set()
                r.close()
        self.assertEqual(states, ["ok", "read_stuck", "read_stuck", "read_stuck"])
        self.assertLess(max(timings), 0.5, f"a stuck read delayed sampling: {timings}")
        self.assertEqual(after, "ok", "a fresh read after the stuck one finished")


class OtherFixes(AttackBase):
    def test_snapshot_failure_is_in_every_record(self):
        old = self.recorder(sampler=FakeSampler(A))
        self.fill(old, 2)
        old.close()
        self.recorders.remove(old)
        real = os.write

        def full(fd, data):
            if os.readlink(f"/proc/self/fd/{fd}").endswith(".new"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(fd, data)
        with patch("gpuqueue.blackbox.os.write", full):
            r = self.recorder(sampler=FakeSampler(B))
        self.fill(r, 2)
        self.assertTrue(all("snap=failed:ENOSPC" in x["rec"] for x in read_ring(self.ring)[0] if x["boot"] == B))

    def test_values_with_spaces_or_newlines_keep_one_token_and_one_slot(self):
        line = format_line(0, 1.0, A, [("weird key=x", "two words\nnext"), ("ok", "1")])
        self.assertEqual(len(line), blackbox.SLOT)
        record = parse_line(line)
        self.assertEqual((record["weird_key_x"], record["ok"]), ("two_words_next", "1"))

    def test_wall_step_is_reported_as_a_step(self):
        text = "\n".join(summarize(rows(60, step_at=30, step=3600.0)))
        self.assertIn("Wall clock stepped by +3600 s", text)
        self.assertIn("Largest gap between records: 1.0 s", text)
        self.assertIn("(59 s of recording)", text)

    def test_tail_summary_across_boots_does_not_compare_counters(self):
        recs = rows(5, boot=A) + [parse_line(format_line(5 + i, 9000.0 + i, B, [("up", str(i)),
                                                         ("processes", "5")])) for i in range(3)]
        text = "\n".join(summarize(recs))
        self.assertIn("2 boots", text)
        self.assertNotIn("Largest gap between records: 39", text)

    def test_last_boot_of_the_current_boot_says_so(self):
        r = self.recorder(sampler=Fields([("up", "50")], boot=B), wall=lambda: time.time())
        self.fill(r, 2)
        info = previous_boot(self.ring, 120.0, current_boot=B, proc=str(self.dir), boot=B[:8])
        text = "\n".join(summarize(info["records"], info["torn"], info["next_start"], info["next_source"],
                                   info["current"]))
        self.assertIn("this is the current boot", text)

    def test_tail_zero_is_refused(self):
        with patch("sys.stderr", new_callable=lambda: open(os.devnull, "w")), self.assertRaises(SystemExit):
            blackbox.main(["--tail", "0", "--ring", str(self.ring)])

    def test_unreadable_boot_id_still_records(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "proc").mkdir()
            self.assertEqual(Sampler(d).boot, "unknown")

    def test_start_memory_with_full_4k_lines_does_not_grow_with_the_ring(self):
        with tempfile.TemporaryDirectory() as d:
            ring = Path(d) / "r.ring"
            blackbox.create_ring(ring, 900)
            fd = os.open(ring, os.O_RDWR)
            fields = [(f"cg.job{i:03d}.anon", "123456789012") for i in range(200)]  # truncated to a full slot
            for i in range(900):
                os.pwrite(fd, format_line(i, 5000.0 + i, A, fields), i * blackbox.SLOT)
            os.close(fd)
            script = f"""
import resource
from gpuqueue import blackbox
from test_blackbox import FakeSampler
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
r = blackbox.Recorder({str(ring)!r}, slots=900, sampler=FakeSampler({B!r}))
print(base, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, r.snapshot is not None)
r.close()
"""
            out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                                 env=dict(os.environ, PYTHONPATH=f"{REPO}:{REPO}/tests"))
        self.assertEqual(out.returncode, 0, out.stderr)
        base, peak, snapped = out.stdout.split()
        self.assertEqual(snapped, "True")
        self.assertLess((int(peak) - int(base)) / 1024, 16, f"start-up peak grew {int(peak) - int(base)} KiB "
                                                             f"over the {int(base)} KiB baseline")


# ---- Builder 2, 2026-12-20: R1 (the writer never ends silently), R2 (start-up errors), watchdogd -------------
def swallow_thread_errors(args):
    """The dying writer's traceback is expected in these tests; keep it out of the test output."""


class WriterNeverSilent(AttackBase):
    def test_non_oserror_in_the_writer_sets_fatal_and_ends_run(self):
        calls = [0]

        def boom(fd):
            calls[0] += 1
            if calls[0] == 2:
                raise RuntimeError("not an OSError")
            os.fdatasync(fd)
        with patch("threading.excepthook", swallow_thread_errors):
            r = self.recorder(fdatasync=boom, interval=0.05)
            began = time.monotonic()
            r.run(duration=10)
            r.writer.join(2)
        self.assertLess(time.monotonic() - began, 3, "run() must end when the writer dies")
        self.assertIn("RuntimeError", r.fatal or "", "R1: the writer died without setting fatal")
        self.assertFalse(r.writer.is_alive())

    def test_writer_thread_that_just_ends_is_noticed_by_run(self):
        with patch.object(blackbox.Recorder, "write_batches", lambda self: None):
            r = self.recorder(interval=0.05)
            r.writer.join(2)
            began = time.monotonic()
            r.run(duration=10)
        self.assertLess(time.monotonic() - began, 3, "run() kept sampling with no writer")
        self.assertIn("writer thread ended", r.fatal or "")

    def test_main_exits_1_when_the_writer_dies(self):
        def boom(fd):
            raise RuntimeError("not an OSError")
        with patch.object(os, "fdatasync", boom), patch("threading.excepthook", swallow_thread_errors), \
                patch.object(blackbox, "Sampler", lambda *a, **k: FakeSampler()), \
                patch("sys.stderr", new_callable=lambda: open(os.devnull, "w")):
            began = time.monotonic()
            code = blackbox.main(["--record", "--ring", str(self.dir / "m.ring"), "--slots", "8",
                                  "--interval", "0.05", "--duration", "10"])
        self.assertEqual(code, 1, "systemd's Restart= needs a non-zero exit")
        self.assertLess(time.monotonic() - began, 3)


class StuckWrite(AttackBase):
    def test_a_write_that_never_returns_is_said_once_and_recorded(self):
        let_go, err = threading.Event(), io.StringIO()
        r = self.recorder(fdatasync=lambda fd: let_go.wait(10), give_up_seconds=0.2, interval=0.05)
        try:
            with contextlib.redirect_stderr(err), patch.object(blackbox, "SLOW_SYNC_SECONDS", 0.1):
                r.run(duration=0.8)
        finally:
            let_go.set()
        drain(r)
        self.assertEqual(err.getvalue().count("has not returned"), 1, err.getvalue())
        self.assertTrue(any("stuck=" in x["rec"] for x in read_ring(self.ring)[0]))


class SummaryOfWatchdogAndErrors(unittest.TestCase):
    """L2: what the recorder saw of the watchdog thread and of unreadable files reaches the report."""
    def text(self, *extra):
        rows = [parse_line(format_line(i, 5000.0 + i, A, [("up", str(100 + i))] + list(fields)))
                for i, fields in enumerate(extra)]
        return "\n".join(summarize(rows))

    def test_a_held_ping_is_reported_with_its_peak(self):
        text = self.text([("wd", "166,19,5,0.0")], [("wd", "166,19,5,6.0"), ("wd_stall", "6.0")],
                         [("wd", "166,19,5,9.5"), ("wd_stall", "9.5")])
        self.assertIn("held off for up to 9.5 s", text)
        self.assertIn("still held off in the last record", text)
        self.assertNotIn("never held off", text)

    def test_normal_missing_and_absent(self):
        self.assertIn("never held off", self.text([("wd", "166,19,5,0.0")]))
        text = self.text([("wd", "none")], [("wd", "none")])
        self.assertIn("not found in 2 of 2", text)
        self.assertNotIn("never held off", text)
        self.assertNotIn("watchdog", self.text([]), "an old record without the field says nothing about it")

    def test_unreadable_sources_are_listed(self):
        self.assertIn("Could not read meminfo (PermissionError) in 1 of 2 records",
                      self.text([], [("err.meminfo", "PermissionError")]))


class OddProcFile(unittest.TestCase):
    def test_any_parse_error_costs_one_field_not_the_recording(self):
        """L3: a pressure file without avg10 is a KeyError, which ended the recorder."""
        with tempfile.TemporaryDirectory() as d:
            proc = Path(d) / "proc"
            (proc / "pressure").mkdir(parents=True)
            (proc / "pressure" / "memory").write_text("full total=1\n")
            (proc / "pressure" / "cpu").write_text("some total=1\n")
            (proc / "uptime").write_text("5.0 1.0\n")
            fields = dict(Sampler(d).sample())
        self.assertEqual((fields["err.psi_memory"], fields["err.psi_cpu"]), ("TypeError", "KeyError"))
        self.assertEqual(fields["up"], "5.0")


class StartErrors(AttackBase):
    def ring_with_records(self, n=3):
        r = self.recorder()
        self.fill(r, n)
        r.close()
        self.recorders.remove(r)
        return self.ring.read_bytes()

    def check_moved_and_recording(self, original):
        r = self.recorder()
        self.assertEqual((self.dir / "bb.ring.old").read_bytes(), original, "the unreadable ring must be kept")
        self.assertEqual(self.ring.stat().st_size, 8 * blackbox.SLOT)
        self.fill(r, 2)
        records = read_ring(self.ring)[0]
        self.assertEqual([x["seq"] for x in records], [0, 1])
        for x in records:
            self.assertIn("ring=unreadable_moved:EIO", x["rec"])
        notes = blackbox.previous_boot(self.ring, current_boot="c" * 32)["notes"]
        self.assertTrue(any("bb.ring.old" in n for n in notes), "L5: --last-boot must say a ring was moved away")

    def test_eio_reading_the_ring_moves_it_and_recording_goes_on(self):
        original = self.ring_with_records()
        real, calls = blackbox.iter_records, [0]

        def bad_first(path):
            calls[0] += 1
            if calls[0] == 1:
                raise OSError(errno.EIO, "Input/output error")
            return real(path)
        with patch.object(blackbox, "iter_records", bad_first):
            self.check_moved_and_recording(original)

    def test_eio_reading_the_ring_head_moves_it_and_recording_goes_on(self):
        original = self.ring_with_records()
        with patch.object(blackbox, "looks_like_ring", side_effect=OSError(errno.EIO, "Input/output error")):
            self.check_moved_and_recording(original)

    def test_a_ring_that_cannot_be_created_exits_1_with_a_clear_message(self):
        err = tempfile.TemporaryFile("w+")
        self.addCleanup(err.close)
        with patch.object(blackbox, "create_ring", side_effect=OSError(errno.ENOSPC, "No space left on device")), \
                patch.object(blackbox, "Sampler", lambda *a, **k: FakeSampler()), patch("sys.stderr", err):
            code = blackbox.main(["--record", "--ring", str(self.dir / "new.ring"), "--slots", "8",
                                  "--duration", "0.1"])
        err.seek(0)
        text = err.read()
        self.assertEqual(code, 1)
        self.assertIn("cannot create the ring", text)
        self.assertIn("ENOSPC", text)
        self.assertIn("No space left on device", text)


def fake_stat(pid, comm, cpu, state="S"):
    rest = [state] + [str(i) for i in range(4, 53)]  # fields 3..52
    rest[39 - 3] = str(cpu)
    return f"{pid} ({comm}) " + " ".join(rest) + "\n"


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class WatchdogdTests(unittest.TestCase):
    """Fake /proc only: the reader is never pointed at the real /proc here."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()
        self.clock = Clock()
        self.proc_entry("1", "systemd", 0, 5)
        self.proc_entry("2", "kthreadd", 3, 7)
        self.proc_entry("166", "watchdogd", 19, 100)
        (self.proc / "self").mkdir()  # not a pid: skipped

    def proc_entry(self, pid, comm, cpu, switches):
        d = self.proc / pid
        d.mkdir(exist_ok=True)
        (d / "comm").write_text(comm + "\n")
        (d / "stat").write_text(fake_stat(pid, comm, cpu))
        (d / "status").write_text(f"Name:\t{comm}\nState:\tS (sleeping)\nvoluntary_ctxt_switches:\t{switches}\n"
                                  f"nonvoluntary_ctxt_switches:\t0\n")

    def wd(self):
        return blackbox.Watchdogd(str(self.proc), self.clock)

    def test_finds_the_pid_by_comm_and_reads_cpu_field_39_and_voluntary_switches(self):
        w = self.wd()
        self.assertEqual(w.pid, "166")
        self.assertEqual(w(), [("wd", "166,19,100,0.0")])

    def test_each_sample_reads_two_files(self):
        w = self.wd()
        opened, real_open = [], os.open

        def spy(path, flags, *args, **kw):
            opened.append(os.path.relpath(os.fspath(path), self.proc))
            return real_open(path, flags, *args, **kw)
        with patch("gpuqueue.blackbox.os.open", spy):
            w()
            w()
        self.assertEqual(opened, ["166/stat", "166/status"] * 2)

    def test_a_count_flat_for_more_than_5_s_is_flagged(self):
        w = self.wd()
        seen = []
        for t in range(8):
            self.clock.now = 1000.0 + t
            seen.append(dict(w()).get("wd_stall"))
        self.assertEqual(seen, [None] * 6 + ["6.0", "7.0"], "flat exactly 5 s is still a normal ping interval")
        self.proc_entry("166", "watchdogd", 19, 101)  # the held ping goes through
        self.clock.now = 1008.0
        self.assertEqual(w(), [("wd", "166,19,101,0.0")])

    def test_the_normal_5_s_ping_never_flags(self):
        w = self.wd()
        switches, flags = 100, []
        for k in range(200):  # samples every 1.007 s (the measured recorder period), pings every 5.000 s
            t = k * 1.007
            switches = 100 + int(t // 5.0)
            self.proc_entry("166", "watchdogd", 19, switches)
            self.clock.now = 1000.0 + t
            flags += [v for key, v in w() if key == "wd_stall"]
        self.assertEqual(flags, [])

    def test_a_new_pid_is_found_when_the_old_one_is_gone(self):
        w = self.wd()
        w()
        for name in ("comm", "stat", "status"):
            (self.proc / "166" / name).unlink()
        (self.proc / "166").rmdir()
        self.proc_entry("412", "watchdogd", 7, 3)
        self.assertEqual(w(), [("wd", "412,7,3,0.0")])

    def test_a_reused_pid_is_noticed_from_stat_and_rescanned(self):
        w = self.wd()
        self.proc_entry("166", "bash", 2, 9)
        self.proc_entry("300", "watchdogd", 19, 50)
        self.assertEqual(w(), [("wd", "300,19,50,0.0")])

    def test_no_watchdogd_records_none_and_rescans_at_most_every_60_s(self):
        for name in ("comm", "stat", "status"):
            (self.proc / "166" / name).unlink()
        (self.proc / "166").rmdir()
        scans, real_listdir = [], os.listdir

        def count(path):
            scans.append(path)
            return real_listdir(path)
        with patch("gpuqueue.blackbox.os.listdir", count):
            w = self.wd()
            results = []
            for t in range(61):
                self.clock.now = 1000.0 + t
                results.append(w())
        self.assertEqual(len(scans), 2, "one scan at start and one after 60 s, not one per sample")
        self.assertTrue(all(r == [("wd", "none")] for r in results))

    def test_a_garbled_stat_gives_err_wd_and_the_rest_of_the_sample(self):
        (self.proc / "166" / "stat").write_text("166 watchdogd S 1 2 3\n")
        (self.proc / "sys" / "kernel" / "random").mkdir(parents=True)
        (self.proc / "sys" / "kernel" / "random" / "boot_id").write_text("ab\n")
        (self.proc / "uptime").write_text("5.0 1.0\n")
        fields = dict(Sampler(str(self.root), clock=self.clock).sample())
        self.assertEqual(fields["err.wd"], "ValueError")
        self.assertEqual(fields["up"], "5.0")

    def test_the_sampler_and_recorder_carry_wd_and_wd_stall(self):
        (self.proc / "sys" / "kernel" / "random").mkdir(parents=True)
        (self.proc / "sys" / "kernel" / "random" / "boot_id").write_text("ab\n")
        sampler = Sampler(str(self.root), clock=self.clock)
        r = Recorder(self.root / "r.ring", slots=8, sampler=sampler)
        self.addCleanup(r.close)
        r.record_once()
        self.clock.now += 6
        r.record_once()
        drain(r)
        records = read_ring(self.root / "r.ring")[0]
        self.assertEqual([x.get("wd") for x in records], ["166,19,100,0.0", "166,19,100,6.0"])
        self.assertEqual([x.get("wd_stall") for x in records], [None, "6.0"])

if __name__ == "__main__":
    unittest.main()
