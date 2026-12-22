"""Review of the X1-X4 fixes (2026-12-20), findings N1, N2, N5 and N6. Fakes only: the crash-gate
fixture's fake backend and telemetry, a real Unix socket inside the test's temporary home, and the
real CLI with a captured rpc. Nothing is started, no systemd, no driver.

N1: a job's page cache is in MemAvailable already, so only its non-reclaimable memory
    (memory.current minus LRU file pages and reclaimable slab) counts as held, in the GPU and the CPU term.
N2: a job's memory that cannot be read is unknown, never 0: nothing is credited that tick.
N5: pause, resume and cancel record who sent them.
N6: lifting safe mode is the owner's decision; the refusal does not hand an agent `--yes`."""
import contextlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_crash_gates as gates  # noqa: E402  (module only: its test classes are not re-collected)

from gpuqueue import daemon as daemon_module  # noqa: E402
from gpuqueue.backend import GIB, Systemd  # noqa: E402
from gpuqueue.policy import gpu_outstanding, memory_fits, unmanaged_available  # noqa: E402

request = gates.request


def cpu_job(name, gb, memory_gb, held_gb):
    return dict(id=name, gpu=0, gb=gb, gpu_gb=0, memory_gb=memory_gb, memory_held_gb=held_gb)


def gpu_job(name, gb, gpu_gb, base, memory_gb, held_gb, started=1.0):
    return dict(id=name, gpu=50, gb=gb, gpu_gb=gpu_gb, started_mono=started,
                unmanaged_available_at_start=base, memory_gb=memory_gb, memory_held_gb=held_gb)


class N1PolicyCacheCountedOnce(unittest.TestCase):
    """The reviewer's two reproductions, with held memory instead of MemoryCurrent."""

    def test_bac_other_jobs_cache_leaving_is_not_a_gpu_allocation(self):
        # Before: CPU job B, gb 40, cgroup 35 GiB (30 cache + 5 anon); MemAvailable 90.
        b = cpu_job("B", 40, 35, 5)
        base = unmanaged_available([b], 90)
        self.assertEqual(base, 95, "B's cache is in MemAvailable; only its 5 GiB anon is added")
        # After, B ended (its cache stays cached, so in MemAvailable). A allocated NOTHING on the GPU;
        # its process holds 2 GiB of CPU memory. MemAvailable 95.
        a = gpu_job("A", 8, 80, base, 2, 2)
        self.assertEqual(gpu_outstanding([a], 95), 80, "N1: the cache leaving B was credited as A's allocation")
        c = dict(id="C", gpu=0, gb=20, gpu_gb=0)
        # True need: 20 + (8 - 2) + 80 = 106 against 95 - 12 = 83.
        self.assertFalse(memory_fits(c, [a], 95, 12))

    def test_bac_with_b_alive_and_its_cache_reclaimed(self):
        b = cpu_job("B", 40, 35, 5)
        base = unmanaged_available([b], 90)
        # A's own load makes the kernel reclaim B's 30 GiB of cache: memory.current of B falls to 5,
        # MemAvailable does not change (that cache was counted available); A holds 2 GiB of CPU memory.
        b_after = cpu_job("B", 40, 5, 5)
        a = gpu_job("A", 8, 80, base, 2, 2)
        self.assertEqual(gpu_outstanding([b_after, a], 88), 80)
        self.assertFalse(memory_fits(dict(id="C", gpu=0, gb=20, gpu_gb=0), [b_after, a], 88, 12))

    def test_de_a_cgroup_full_of_cache_has_not_taken_its_gb(self):
        # D: gb 40, cgroup 40 GiB all page cache. It may turn that into anon at any time (MemoryMax 40).
        d = cpu_job("D", 40, 40, 0)
        e = dict(id="E", gpu=0, gb=60, gpu_gb=0)
        # True need: 60 + 40 = 100 against 80 - 12 = 68.
        self.assertFalse(memory_fits(e, [d], 80, 12))

    def test_charged_shmem_stays_neutral(self):
        # A pinned 32 GiB host buffer: shmem, inside file, charged to the job, NOT in MemAvailable.
        job = gpu_job("A", 40, 40, 110, 34, 34)
        self.assertEqual(unmanaged_available([job], 110 - 34), 110)
        self.assertEqual(gpu_outstanding([job], 110 - 34), 40, "the pinned buffer was taken for GPU memory")

    def test_a_real_gpu_allocation_is_still_credited(self):
        # A's process holds 2 GiB of CPU memory (MemAvailable -2, held +2: neutral) and allocates its
        # 80 GiB on the GPU (MemAvailable -80, uncharged).
        a = gpu_job("A", 8, 80, 95, 2, 2)
        self.assertEqual(gpu_outstanding([a], 95 - 2 - 80), 0)
        self.assertEqual(gpu_outstanding([a], 95 - 2 - 50), 30)


class N2PolicyUnknownIsNotZero(unittest.TestCase):
    def test_unknown_memory_gives_no_value_and_no_credit(self):
        unknown = cpu_job("B", 40, None, None)
        a = gpu_job("A", 8, 80, 125, 2, 2)
        self.assertIsNone(unmanaged_available([unknown, a], 10))
        # Before N2 an unreadable value was 0: U fell by B's real memory and that fall was credited.
        self.assertEqual(gpu_outstanding([unknown, a], 10), 80)

    def test_unknown_memory_counts_the_whole_gb(self):
        # MemoryCurrent is known (35), memory.stat is not: falling back to 35 would leave only 5 to come.
        unknown = cpu_job("B", 40, 35, None)
        self.assertFalse(memory_fits(dict(id="C", gpu=0, gb=40, gpu_gb=0), [unknown], 90, 12))
        self.assertTrue(memory_fits(dict(id="C", gpu=0, gb=38, gpu_gb=0), [unknown], 90, 12))

    def test_known_but_stat_unreadable_is_unknown(self):
        job = cpu_job("B", 40, 35, None)  # MemoryCurrent read, memory.stat not
        self.assertIsNone(unmanaged_available([job], 90))


class N1N2BackendReadsMemoryStat(unittest.TestCase):
    def test_reads_only_what_the_kernel_can_reclaim(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            group = Path(root) / "app.slice" / "gpuq-job-x.service"
            group.mkdir(parents=True)
            (group / "memory.stat").write_text("anon 1000\nfile 9000\nkernel 70\nshmem 3000\ninactive_file 1500\nactive_file 500\n"
                                                 "unevictable 4000\nslab_reclaimable 60\nslab_unreclaimable 5\n")
            real = Path

            def rooted(*parts):
                if parts and parts[0] == "/sys/fs/cgroup":
                    return real(root, *parts[1:])
                return real(*parts)
            with patch("gpuqueue.backend.Path", rooted):
                backend = Systemd(root)
                self.assertEqual(backend.reclaimable_bytes("/app.slice/gpuq-job-x.service"), 2060,
                                 "G3: LRU file pages and reclaimable slab; not shmem, not the 4000 mlocked")
                self.assertIsNone(backend.reclaimable_bytes("/app.slice/missing.service"))
                self.assertIsNone(backend.reclaimable_bytes(""))
                (group / "memory.stat").write_text("anon 1000\n")
                self.assertIsNone(backend.reclaimable_bytes("/app.slice/gpuq-job-x.service"))


class DaemonBase(gates.CrashGateBase):
    def setUp(self):
        super().setUp()
        # Per-job cgroups so a test can give one job page cache and not another.
        p = patch("gpuqueue.daemon.Systemd", gates.PerJobCgroupBackend)
        p.start()
        self.patches.append(p)

    def active(self, s):
        with s.condition:
            return {j["id"]: j for j in s.reconcile()}

    def group(self, s, job):
        return s.backend.units[job["id"]]["ControlGroup"]


class N1DaemonHeldMemory(DaemonBase):
    def test_reconcile_counts_only_non_reclaimable_memory(self):
        s = self.scheduler()
        b = s.handle(request(name="B", gb=40))
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)
        s.backend.units[b["id"]]["MemoryCurrent"] = str(35 * GIB)
        s.backend.stats[self.group(s, b)] = 30 * GIB
        job = self.active(s)[b["id"]]
        self.assertAlmostEqual(job["memory_gb"], 35)
        self.assertAlmostEqual(job["memory_held_gb"], 5)
        s.backend.stats[self.group(s, b)] = 0  # all shmem: held
        self.assertAlmostEqual(self.active(s)[b["id"]]["memory_held_gb"], 35)

    def test_cache_reclaimed_from_a_cpu_job_does_not_admit_early(self):
        s = self.scheduler()
        t = s.telemetry
        t.available_gb = 110
        b = s.handle(request(name="B", gb=40))
        self.tick(s)
        s.backend.units[b["id"]]["MemoryCurrent"] = str(35 * GIB)
        s.backend.stats[self.group(s, b)] = 30 * GIB
        t.available_gb = 90
        a = s.handle(request(name="A", gpu=50, gb=8, gpu_gb=30))
        self.tick(s)
        self.tick(s)
        self.assertIn(a["id"], s.backend.starts)
        self.assertAlmostEqual(s.store.get(a["id"])["unmanaged_available_at_start"], 95, places=3)
        # B's cache is reclaimed while B runs; A has allocated nothing on the GPU, holds 2 GiB CPU.
        s.backend.units[b["id"]]["MemoryCurrent"] = str(5 * GIB)
        s.backend.stats[self.group(s, b)] = 0
        s.backend.units[a["id"]]["MemoryCurrent"] = str(2 * GIB)
        t.available_gb = 88
        # Outstanding: CPU (40-5) + (8-2) = 41, GPU 30: 71. Before N1 the GPU term was 0 (a 30 GiB
        # "fall" from 125 to 95) and a 20 GiB job fitted: 20 + 41 <= 88 - 12.
        c = s.handle(request(name="C", gb=20))
        self.tick(s)
        self.tick(s)
        self.assertNotIn(c["id"], s.backend.starts, "N1: reclaimed cache credited as A's GPU allocation")
        s.handle(dict(op="cancel", id=c["id"]))
        # Control: the queue does admit what really fits, 4 + 71 <= 76.
        small = s.handle(request(name="small", gb=4))
        self.tick(s)
        self.tick(s)
        self.assertIn(small["id"], s.backend.starts, s.store.get(small["id"])["reason"])


class G4MemoryReadAfterStops(DaemonBase):
    def test_memory_taken_while_another_job_stops_is_in_the_reading(self):
        s = self.scheduler()
        a = s.handle(request(name="A", gpu=50, gb=40, gpu_gb=30))
        self.tick(s)
        b = s.handle(request(name="B", gb=10))
        self.tick(s)
        s.backend.units[a["id"]]["MemoryCurrent"] = str(2 * GIB)
        real_stop = s.backend.stop

        def slow_stop(job):  # while B stops, A takes 30 GiB of ordinary memory
            real_stop(job)
            s.backend.units[a["id"]] = dict(s.backend.units[a["id"]], MemoryCurrent=str(32 * GIB))
        s.backend.stop = slow_stop
        s.handle(dict(op="cancel", id=b["id"]))
        self.assertAlmostEqual(self.active(s)[a["id"]]["memory_held_gb"], 32)


class G6SecondCancel(DaemonBase):
    def test_the_first_sender_stays_on_the_record(self):
        s = self.scheduler()
        job = s.handle(request(name="running"))
        self.tick(s)
        with patch.object(daemon_module, "sender", side_effect=[dict(pid=1), dict(pid=2)]), \
                contextlib.redirect_stdout(io.StringIO()):
            s.handle(dict(op="cancel", id=job["id"]))
            s.handle(dict(op="cancel", id=job["id"]))
        self.assertEqual(s.store.get(job["id"])["cancelled_by"], dict(pid=1))
        self.assertEqual(len([e for e in s.store.events(job_id=job["id"]) if e["kind"] == "cancelling"]), 1)
        self.tick(s)
        self.assertEqual(s.store.get(job["id"])["state"], "cancelled")


class N2DaemonUnknownMemory(DaemonBase):
    def test_unreadable_memory_current_is_unknown(self):
        s = self.scheduler()
        b = s.handle(request(name="B", gb=10))
        self.tick(s)
        for unreadable in ("[not set]", "", str(2 ** 64 - 1)):
            s.backend.units[b["id"]]["MemoryCurrent"] = unreadable
            job = self.active(s)[b["id"]]
            self.assertIsNone(job["memory_gb"], unreadable)
            self.assertIsNone(job["memory_held_gb"], unreadable)

    def test_unreadable_memory_stat_is_unknown(self):
        s = self.scheduler()
        b = s.handle(request(name="B", gb=10))
        self.tick(s)
        s.backend.units[b["id"]]["MemoryCurrent"] = str(3 * GIB)
        s.backend.reclaimable_bytes = lambda group: None
        job = self.active(s)[b["id"]]
        self.assertAlmostEqual(job["memory_gb"], 3)
        self.assertIsNone(job["memory_held_gb"])

    def test_a_gpu_job_started_while_memory_is_unknown_gets_a_late_base(self):
        s = self.scheduler()
        b = s.handle(request(name="B", gb=10))
        self.tick(s)
        s.backend.units[b["id"]]["MemoryCurrent"] = "[not set]"
        a = s.handle(request(name="A", gpu=50, gb=8, gpu_gb=10))
        self.tick(s)
        self.tick(s)
        self.assertIn(a["id"], s.backend.starts)
        stored = s.store.get(a["id"])
        self.assertIsNone(stored["unmanaged_available_at_start"])
        self.assertTrue(stored["unmanaged_available_pending"])
        self.tick(s)  # still unknown: still pending, nothing credited
        self.assertTrue(s.store.get(a["id"])["unmanaged_available_pending"])
        s.backend.units[b["id"]]["MemoryCurrent"] = str(3 * GIB)
        self.tick(s)
        stored = s.store.get(a["id"])
        self.assertFalse(stored["unmanaged_available_pending"])
        self.assertTrue(stored["base_late"])
        self.assertAlmostEqual(stored["unmanaged_available_at_start"], 390 + 3, places=3)


class N5Attributed(DaemonBase):
    def over_socket(self, s, requests):
        path = str(self.home / "queue.sock")
        server = daemon_module.Server(path, daemon_module.Handler)
        server.scheduler = s
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="test-socket")
        thread.start()
        answers = []
        try:
            for req in requests:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(5)
                    client.connect(path)
                    client.sendall(json.dumps(req).encode() + b"\n")
                    with client.makefile("rb") as stream:
                        answers.append(json.loads(stream.readline()))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        return answers

    def own(self):
        cmdline = [p.decode() for p in Path(f"/proc/{os.getpid()}/cmdline").read_bytes().split(b"\0") if p]
        return (os.getpid(), os.getuid(), cmdline)

    def test_pause_resume_and_cancel_over_the_socket_record_the_sender(self):
        s = self.scheduler()
        queued = s.handle(request(name="queued", gb=10))
        pause, resume, cancel = self.over_socket(s, [dict(op="pause"), dict(op="resume"),
                                                     dict(op="cancel", id=queued["id"])])
        for answer in (pause, resume, cancel):
            self.assertTrue(answer["ok"], answer)
        by = pause["data"]["by"]
        self.assertEqual((by["pid"], by["uid"], by["cmdline"]), self.own())
        self.assertEqual(resume["data"]["by"]["pid"], os.getpid())
        controls = s.store.meta("queue_controls")
        self.assertEqual([c["op"] for c in controls], ["pause", "resume"])
        self.assertEqual(controls[0]["by"]["pid"], os.getpid())
        self.assertTrue(controls[1]["paused_was"])
        status = s.handle(dict(op="status"))
        self.assertEqual(status["last_queue_control"]["op"], "resume")
        self.assertEqual(status["last_queue_control"]["by"]["pid"], os.getpid())
        job = s.store.get(queued["id"])
        self.assertEqual(job["state"], "cancelled")
        self.assertEqual(job["cancelled_by"]["pid"], os.getpid())
        events = [e for e in s.store.events(job_id=queued["id"]) if e["kind"] == "completed"]
        self.assertEqual(events[-1]["cancelled_by"]["pid"], os.getpid())

    def test_cancel_of_a_running_job_records_the_sender(self):
        s = self.scheduler()
        running = s.handle(request(name="running", gb=10))
        self.tick(s)
        (answer,) = self.over_socket(s, [dict(op="cancel", id=running["id"])])
        self.assertTrue(answer["ok"], answer)
        self.assertEqual(s.store.get(running["id"])["cancelled_by"]["pid"], os.getpid())

    def test_in_process_calls_are_noted_as_such(self):
        s = self.scheduler()
        self.assertIn("in-process", s.handle(dict(op="pause"))["by"]["note"])
        self.assertIn("in-process", s.store.meta("queue_controls")[-1]["by"]["note"])
        queued = s.handle(request(name="q", gb=10))
        s.handle(dict(op="cancel", id=queued["id"]))
        self.assertIn("in-process", s.store.get(queued["id"])["cancelled_by"]["note"])

    def test_status_is_not_attributed(self):
        s = self.scheduler()
        with patch.object(daemon_module, "peer_of", side_effect=AssertionError("peer read for a plain op")):
            answers = self.over_socket(s, [dict(op="status")])
        self.assertTrue(answers[0]["ok"], answers[0])


class N6ReleaseIsTheOwnersDecision(gates.SliceTwoBase):
    cli_release = gates.X4ReleaseIsAttributed.cli_release

    def test_no_terminal_refusal_tells_an_agent_to_ask_the_owner(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        code, sent, err = self.cli_release(after, ["release"], "", tty=False)
        self.assertEqual((code, sent), (1, ["status"]), err)
        self.assertIn("owner's decision", err)
        self.assertIn("ask the owner", err)
        self.assertNotIn("--yes", err)
        self.assertTrue(after.safe_mode)

    def test_status_still_shows_the_owner_how_to_release(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        code, out, _ = self.cli(["status"], lambda home, req: after.handle(req))
        self.assertEqual(code, 0)
        self.assertIn("Lifting safe mode is the owner's decision. Agents: stop and ask the owner. "
                      "Owner: run `gpuq release --yes` in a terminal.", out)

    def test_held_jobs_reason_carries_the_owner_wording(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        gpu = after.handle(request(name="new-gpu", gpu=50, gb=8, gpu_gb=10, session="b"))
        self.tick(after)
        self.assertNotIn(gpu["id"], after.backend.starts)
        self.assertIn("Agents: stop and ask the owner", after.store.get(gpu["id"])["reason"])

    def test_help_keeps_yes_for_the_owner(self):
        from gpuqueue import cli
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["--home", str(self.home), "release", "--help"])
        self.assertIn("--yes", out.getvalue())
        self.assertIn("owner", out.getvalue())


if __name__ == "__main__":
    unittest.main()
