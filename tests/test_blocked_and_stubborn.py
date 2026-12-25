"""A job that cannot start, will not stop, or leaves something behind must not harm the others."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import test_queue
from gpuqueue import daemon as daemon_module
from gpuqueue import worker
from gpuqueue.backend import GIB, Systemd, atomic_json


class SchedulerCase(unittest.TestCase):
    setUp = test_queue.DaemonTests.setUp
    tearDown = test_queue.DaemonTests.tearDown
    submit = test_queue.DaemonTests.submit
    tick = test_queue.DaemonTests.tick

    def state(self, job):
        return self.s.store.get(job["id"])["state"]

    def host(self, **values):
        original = test_queue.FakeTelemetry().sample
        self.s.telemetry.sample = lambda groups: dict(original(groups), **values)
        self.s.read_host = lambda: {k: v for k, v in dict(original([]), **values).items()
                                    if k in ("total_gb", "available_gb", "cpus", "cpu_busy_percent")}


class BlockedHead(SchedulerCase):
    def cpu(self, **changes):
        return self.submit(**dict(dict(gpu=0, gpu_gb=0, gb=1, max_seconds=10800), **changes))

    def test_cpu_job_passes_a_head_blocked_by_an_outside_gpu_program(self):
        self.host(external_pids=[123])
        head, small = self.submit(), self.cpu()
        self.tick(); self.tick()
        self.assertEqual((self.state(head), self.state(small)), ("queued", "running"))
        self.assertIn("unmanaged", self.s.store.get(head["id"])["reason"])
        self.assertIn("leaves its place free", self.s.store.get(small["id"])["reason"])

    def test_a_gpu_job_does_not_pass_when_an_outside_program_is_on_the_gpu(self):
        self.host(external_pids=[123])
        self.submit()
        other = self.submit(gb=1, gpu=5, gpu_gb=1, max_seconds=10)
        self.tick(); self.tick()
        self.assertEqual(self.state(other), "queued")

    def test_the_head_starts_as_soon_as_it_can(self):
        self.host(external_pids=[123])
        head = self.submit()
        self.tick()
        self.host(external_pids=[])
        late = self.cpu(gb=1)
        for _ in range(4):
            self.tick()
        self.assertEqual(self.s.backend.starts[0], head["id"])
        self.assertEqual(self.state(late), "running")

    def test_a_job_that_would_take_the_heads_ram_waits_for_a_window_it_ends_in(self):
        self.host(available_gb=60)  # 48 usable: the head's 55 do not fit now, and something outside gpuq has the rest
        head, long, short = self.submit(gb=45, gpu_gb=10), self.cpu(gb=5), self.cpu(gb=5, max_seconds=60)
        self.tick(); self.tick()
        self.assertEqual((self.state(head), self.state(long), self.state(short)), ("queued", "queued", "running"))
        with patch.object(daemon_module, "BYPASS_WINDOWS", (0.0, 20000.0)):
            self.tick()
        self.assertEqual((self.state(head), self.state(long)), ("queued", "running"))

    def test_no_job_runs_past_the_end_of_a_window(self):
        self.host(available_gb=60)
        self.submit(gb=45, gpu_gb=10)
        self.tick()
        name, start, number = self.s.blocked
        self.s.blocked = (name, start - daemon_module.BYPASS_WINDOWS[0] + 60, number)  # 60 s of the window left
        late = self.cpu(gb=5, max_seconds=100)
        self.tick()
        self.assertEqual(self.state(late), "queued")

    def test_nothing_new_passes_an_exclusive_head(self):
        self.host(external_pids=[123])
        self.submit(isolation="host")
        small = self.cpu(max_seconds=10)  # would end inside the first window
        self.tick(); self.tick()
        self.assertEqual(self.state(small), "queued")

    def test_unlimited_job_never_uses_a_window(self):
        self.host(available_gb=60)
        self.submit(gb=45, gpu_gb=10)
        endless = self.cpu(gb=5, max_seconds=0)
        with patch.object(daemon_module, "BYPASS_WINDOWS", (0.0, 1e9)):
            self.tick(); self.tick()
        self.assertEqual(self.state(endless), "queued")


class OneBadJob(SchedulerCase):
    """A job that cannot be checked or closed keeps its place; the others go on."""
    def two(self):
        bad, good = self.submit(gb=40, gpu=0, gpu_gb=0), self.submit(gb=10, gpu=0, gpu_gb=0)
        self.tick(); self.tick()
        self.assertEqual((self.state(bad), self.state(good)), ("running", "running"))
        return bad, good

    def check(self, bad, good):
        atomic_json(Path(self.tmp.name) / "jobs" / good["id"] / "result.json", dict(exit_code=0))
        small, big = self.submit(gb=5, gpu=0, gpu_gb=0), self.submit(gb=75, gpu=0, gpu_gb=0, max_seconds=5)
        for _ in range(3):
            self.tick()
        self.assertEqual([self.state(j) for j in (bad, good, small, big)], ["running", "succeeded", "running", "queued"])
        self.assertIn("boom", self.s.handle(dict(op="status"))["error"])

    def test_inspect_fails(self):
        bad, good = self.two()
        inspect = self.s.backend.inspect

        def broken(job):
            if job["id"] == bad["id"]:
                raise RuntimeError("boom")
            return inspect(job)
        self.s.backend.inspect = broken
        self.check(bad, good)

    def test_its_end_cannot_be_written(self):
        bad, good = self.two()
        atomic_json(Path(self.tmp.name) / "jobs" / bad["id"] / "result.json", dict(exit_code=0))
        update, broken = self.s.store.update, [True]

        def failing(job, kind=None, **changes):
            if broken[0] and job["id"] == bad["id"] and kind == "completed":
                job.update(changes)
                raise OSError("boom")
            return update(job, kind, **changes)
        self.s.store.update = failing
        self.check(bad, good)
        broken[0] = False
        self.tick()
        self.assertEqual(self.state(bad), "succeeded")

    def test_inspect_fails_only_after_another_job_was_stopped(self):
        bad, good = self.two()
        inspect, stop, broken = self.s.backend.inspect, self.s.backend.stop, []
        self.s.backend.stop = lambda job: broken.append(1) or stop(job)

        def late(job):
            if broken and job["id"] == bad["id"]:
                raise RuntimeError("boom")
            return inspect(job)
        self.s.backend.inspect = late
        self.check(bad, good)

    def test_when_nothing_can_be_checked_nothing_starts(self):
        self.two()

        def broken(job):
            raise RuntimeError("no bus")
        self.s.backend.inspect = broken
        self.submit(gb=1, gpu=0, gpu_gb=0)
        with self.assertRaises(RuntimeError):
            self.tick()
        self.assertEqual(len(self.s.backend.starts), 2)


class CrashWhileOnlyWaiting(SchedulerCase):
    """The host went down while heavy jobs waited and none ran: they must not start by themselves afterwards."""
    def after_reboot(self, clean=False, **job):
        self.s.handle(dict(op="pause"))
        waiting = self.submit(**job)
        self.s.store.meta("daemon_boot", "the-boot-before")
        if clean:
            self.s.mark_clean_shutdown()
        with patch.object(self.s, "marker_not_at_boot_end", lambda record: None):
            self.s.detect_unclean_end()
        self.s.handle(dict(op="resume"))
        self.tick(); self.tick()
        return self.state(waiting), bool(self.s.safe_mode)

    def test_a_waiting_gpu_job_is_held(self):
        self.assertEqual(self.after_reboot(), ("queued", True))

    def test_a_daemon_death_before_the_hold_is_stored_does_not_lose_it(self):
        with patch.object(self.s, "enter_safe_mode", side_effect=RuntimeError("killed")):
            with self.assertRaises(RuntimeError):
                self.after_reboot()
        self.s.detect_unclean_end()
        self.assertTrue(self.s.safe_mode)

    def test_not_after_an_orderly_reboot(self):
        self.assertEqual(self.after_reboot(clean=True), ("running", False))

    def test_not_for_small_cpu_jobs(self):
        self.assertEqual(self.after_reboot(gpu=0, gpu_gb=0, gb=1), ("running", False))


class ExclusiveAside(SchedulerCase):
    def setUp(self):
        super().setUp()
        self.s.config["quiet_seconds"] = 60
        self.host(external_pids=[7])
        self.alone = self.submit(isolation="host")
        self.short, self.endless = (self.submit(gpu=0, gpu_gb=0, gb=1, max_seconds=n) for n in (600, 0))
        self.tick(); self.tick()

    def later(self, seconds):
        self.s.aside = (self.s.aside[0], self.s.aside[1] - seconds)
        self.tick()

    def states(self):
        return [self.state(j) for j in (self.alone, self.short, self.endless)]

    def test_others_get_a_turn_when_it_never_gets_quiet(self):
        self.later(1700)
        self.assertEqual(self.states(), ["queued"] * 3)
        self.later(200)
        self.assertEqual(self.states(), ["queued", "running", "queued"])
        self.assertIn("set aside", self.s.store.get(self.alone["id"])["reason"])

    def test_a_job_that_would_outlast_the_turn_waits(self):
        self.later(daemon_module.QUIET_TRY + daemon_module.ASIDE - 500)
        self.assertEqual(self.states(), ["queued"] * 3)

    def test_then_it_is_tried_again(self):
        self.later(daemon_module.QUIET_TRY + daemon_module.ASIDE + 10)
        self.assertEqual(self.states(), ["queued"] * 3)
        self.assertNotIn("set aside", self.s.store.get(self.alone["id"])["reason"])
        self.host(external_pids=[])
        self.tick()
        self.s.host_quiet_since -= 61
        self.tick()
        self.assertEqual(self.state(self.alone), "running")

    def test_its_turn_comes_back_although_another_job_was_next_meanwhile(self):
        self.later(1900)
        self.s.reserved = self.endless["id"]
        self.later(daemon_module.ASIDE)
        self.assertEqual(self.s.reserved, self.alone["id"])

    def test_waiting_for_jobs_that_end_in_time_does_not_count(self):
        self.later(1900)
        self.assertEqual(self.state(self.short), "running")
        self.later(daemon_module.ASIDE)  # tried again while the short one still runs
        self.later(1000); self.later(1000)
        self.assertNotIn("set aside", self.s.store.get(self.alone["id"])["reason"])


class QuietWindow(SchedulerCase):
    def reason(self, isolation, **host):
        self.s.config["quiet_seconds"] = 60
        self.host(**host)
        job = self.submit(isolation=isolation)
        self.tick(); self.tick()
        return self.s.store.get(job["id"])["reason"]

    def test_the_reason_says_what_broke_the_quiet(self):
        self.assertRegex(self.reason("host", cpu_busy_percent=14), r"last broken at \d\d:\d\d by CPU use over the 10 % limit")

    def test_busy_gpu(self):
        self.assertIn("by GPU use over 5 %", self.reason("gpu", gpu_util=40))

    def test_cpu_use_does_not_matter_for_gpu_isolation(self):
        self.assertNotIn("CPU", self.reason("gpu", cpu_busy_percent=90))


class StubbornStop(SchedulerCase):
    def test_a_job_that_will_not_stop_holds_only_itself(self):
        stuck, other = self.submit(gb=10, gpu_gb=10), self.submit(gb=10, gpu=0, gpu_gb=0)
        self.tick(); self.tick()
        self.assertEqual(len(self.s.backend.starts), 2)
        real = self.s.backend.stop
        self.s.backend.stop = lambda job: False if job["id"] == stuck["id"] else real(job)
        self.s.handle(dict(op="cancel", id=stuck["id"]))
        atomic_json(Path(self.tmp.name) / "jobs" / other["id"] / "result.json", dict(exit_code=0))
        new = self.submit(gb=1, gpu=0, gpu_gb=0)
        self.tick(); self.tick()
        self.assertEqual((self.state(stuck), self.state(other), self.state(new)), ("stopping", "succeeded", "running"))
        self.s.backend.stop = real
        self.tick()
        self.assertEqual(self.state(stuck), "cancelled")

    def test_its_memory_stays_reserved_until_it_is_gone(self):
        stuck = self.submit(gb=60, gpu=0, gpu_gb=0)
        self.tick()
        self.s.backend.stop = lambda job: False
        self.s.handle(dict(op="cancel", id=stuck["id"]))
        big = self.submit(gb=60, gpu=0, gpu_gb=0)
        self.tick(); self.tick()
        self.assertEqual(self.state(big), "queued")

    def test_others_run_beside_a_head_that_waits_for_a_stuck_job(self):
        stuck = self.submit(gb=60, gpu=0, gpu_gb=0, max_seconds=0)
        self.tick()
        self.s.backend.stop = lambda job: False
        self.s.handle(dict(op="cancel", id=stuck["id"]))
        head, small, wide = (self.submit(gb=n, gpu=0, gpu_gb=0) for n in (70, 5, 45))
        for _ in range(4):
            self.tick()
        # wide would fit now, but not beside the head once the stuck job is gone
        self.assertEqual([self.state(j) for j in (head, small, wide)], ["queued", "running", "queued"])

    def receipt(self, job, code=0, **more):
        atomic_json(Path(self.tmp.name) / "jobs" / job["id"] / "result.json", dict(exit_code=code, **more))

    def test_a_cancel_after_the_end_does_not_lose_the_result(self):
        job = self.submit()
        self.tick()
        self.receipt(job, 3, left_running=True)
        real, self.s.backend.stop = self.s.backend.stop, lambda j: False
        self.tick()
        self.s.handle(dict(op="cancel", id=job["id"]))
        self.s.backend.stop = real
        self.tick()
        done = self.s.store.get(job["id"])
        self.assertEqual((done["state"], done["exit_code"], done["left_running"]), ("failed", 3, True))

    def test_a_reboot_after_the_end_does_not_lose_the_result(self):
        ended, running = self.submit(gb=1), self.submit(gb=1, gpu=0, gpu_gb=0)
        self.tick(); self.tick()
        self.receipt(ended)
        self.s.boot = "another"
        self.tick()
        self.assertEqual((self.state(ended), self.state(running)), ("succeeded", "lost"))

    def systemd(self, states):
        calls, states = [], iter(states)

        def command(argv, timeout=15):
            calls.append(argv)
            text = f"LoadState=loaded\nActiveState={next(states)}\nControlGroup=\n" if "show" in argv else ""
            return type("Done", (), dict(returncode=0, stdout=text, stderr=""))
        return Systemd(self.tmp.name), calls, patch("gpuqueue.backend.command", command)

    def test_stop_does_not_wait_for_a_stubborn_job(self):
        import itertools
        backend, calls, patched = self.systemd(itertools.repeat("deactivating"))
        with patched:
            for limit in (1.0, 0.1):  # the second call does not wait at all
                t = time.monotonic()
                self.assertIs(backend.stop(dict(id="a")), False)
                self.assertLess(time.monotonic() - t, limit)
        self.assertIn("--no-block", calls[0])
        self.assertFalse(any("reset-failed" in c for c in calls))

    def test_stop_of_an_ended_job_finishes_in_one_call(self):
        backend, calls, patched = self.systemd(["active", "deactivating", "inactive"])
        with patched:
            self.assertIs(backend.stop(dict(id="a")), True)
        self.assertIn("reset-failed", calls[-1])


class Leftovers(SchedulerCase):
    """Memory an ended job leaves behind (/dev/shm) is not another job's GPU allocation."""
    def run_two(self, available_after, before=75):
        held = {}
        self.s.backend.inspect = lambda job: dict(self.s.backend.units.get(job["id"], dict(LoadState="not-found")),
                                                  MemoryCurrent=str(int(held.get(job["id"], 0) * GIB)))
        ram = self.submit(gb=40, gpu=0, gpu_gb=0)
        self.tick()
        held[ram["id"]] = 35
        self.host(available_gb=75)
        gpu = self.submit(gb=1, gpu_gb=40)
        self.tick(); self.tick()
        self.assertEqual(self.state(gpu), "running")
        self.host(available_gb=before)
        self.tick()
        atomic_json(Path(self.tmp.name) / "jobs" / ram["id"] / "result.json", dict(exit_code=0))
        self.host(available_gb=available_after)
        self.tick()
        self.assertEqual(self.state(ram), "succeeded")
        active = self.s.reconcile()
        return daemon_module.gpu_left(active, self.s.sample["available_gb"])[0][1]

    def test_files_left_in_shared_memory_are_not_credited(self):
        self.assertAlmostEqual(self.run_two(75), 40, places=3)

    def test_memory_that_came_back_costs_nothing(self):
        self.assertAlmostEqual(self.run_two(80, before=45), 10, places=3)  # the GPU job took 30, then 35 came back

    def test_what_cannot_be_told_apart_is_not_credited(self):
        self.assertAlmostEqual(self.run_two(80), 40, places=3)  # 30 GiB went in the same moment the job ended


    def test_a_daemon_crash_between_end_and_correction_forgets_nothing(self):
        settle = self.s.settle_leftovers

        def crash(active):
            if self.s.unsettled:
                raise RuntimeError("crash")
            settle(active)
        with patch.object(self.s, "settle_leftovers", crash):
            with self.assertRaises(RuntimeError):
                self.run_two(75)
        pending = self.s.store.leftovers_pending()
        self.assertEqual([j["gb"] for j in pending], [40])
        self.s.unsettled, self.s.last_unmanaged = pending, None  # what a restarted daemon has
        self.tick()
        left = daemon_module.gpu_left(self.s.reconcile(), self.s.sample["available_gb"])[0][1]
        self.assertAlmostEqual(left, 40, places=3)
        self.assertEqual(self.s.store.leftovers_pending(), [])


class Plateau(SchedulerCase):
    """GPU memory is host RAM: a job that declared far too much must not keep the next GPU job waiting for 10 minutes."""
    def start_two(self, available):
        first = self.submit(gb=1, gpu_gb=40)
        self.tick()
        second = self.submit(gb=1, gpu_gb=10)
        self.host(available_gb=available)
        self.tick()
        return first, second

    def later(self, seconds):
        self.s.load_seen = {k: (gb, since - seconds) for k, (gb, since) in self.s.load_seen.items()}
        self.tick()

    def test_the_next_job_starts_once_the_first_took_no_more_for_a_while(self):
        first, second = self.start_two(available=100)  # it took 10 of its 40
        self.later(80)
        self.assertEqual(self.state(second), "queued")
        self.later(11)
        self.assertEqual(self.state(second), "running")
        self.assertAlmostEqual(self.s.store.get(first["id"])["gpu_left_gb"], 30, places=3)  # still reserved

    def test_a_job_that_still_grows_is_still_loading(self):
        _, second = self.start_two(available=100)
        self.host(available_gb=95)
        self.later(91)
        self.assertEqual(self.state(second), "queued")

    def test_a_job_that_took_nothing_yet_is_still_loading(self):
        _, second = self.start_two(available=110)
        self.later(300)
        self.assertEqual(self.state(second), "queued")


class Submission(SchedulerCase):
    def test_a_submission_refused_by_a_full_disk_leaves_no_job(self):
        with patch("gpuqueue.daemon.atomic_json", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                self.submit()
        self.assertEqual(self.s.store.unfinished(), [])
        self.assertEqual(list((Path(self.tmp.name) / "jobs").glob("*")), [])

    def test_the_door_takes_a_crowd(self):
        self.assertGreaterEqual(daemon_module.Server.request_queue_size, 1000)


    def test_only_exclusive_jobs_claim_a_valid_measurement(self):
        from gpuqueue.cli import exit_status
        shared, alone = self.submit(), self.submit(isolation="gpu")
        self.assertEqual((shared["measurement_valid"], alone["measurement_valid"]), (None, True))
        done = dict(state="succeeded", exit_code=0)
        self.assertEqual([exit_status(dict(done, measurement_valid=v)) for v in (None, True, False)], [0, 0, 78])

    def test_a_repeated_key_says_so(self):
        first, again = self.submit(key="k"), self.submit(key="k")
        self.assertEqual((first["id"], first.get("repeated"), again["repeated"]), (again["id"], None, True))
        self.assertNotIn("repeated", self.s.store.get(first["id"]))

    def test_no_answer_tells_the_key_for_a_safe_retry(self):
        import contextlib, io
        from gpuqueue import cli
        err = io.StringIO()
        with patch.object(cli, "rpc", side_effect=ConnectionRefusedError()), contextlib.redirect_stderr(err):
            self.assertNotEqual(cli.main(["--home", self.tmp.name, "submit", "--gb", "1", "--", "true"]), 0)
        self.assertRegex(err.getvalue(), r"--key [0-9a-f]{32}")


class Worker(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home, self.root = Path(tmp.name), Path(tmp.name) / "jobs" / "j"
        self.root.mkdir(parents=True)

    def run_job(self, code, gpu=0, env=None):
        atomic_json(self.root / "manifest.json", dict(argv=[sys.executable, "-c", code], cwd=str(self.home), gpu=gpu,
                    env=dict({"PATH": "/usr/bin:/bin"}, **(env or {})), gpu_uuid="x", gpu_gb=1, log_bytes=10 ** 6))
        worker.run(self.home, "j")
        return json.loads((self.root / "result.json").read_text()), (self.root / "output.log").read_text()

    def test_a_gpu_job_sees_the_card_under_a_name_that_every_library_reads(self):
        show = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['GPUQ_GPU_GB'])"
        self.assertIn("0 1", self.run_job(show, gpu=50)[1])
        self.assertIn("GPU-1 1", self.run_job(show, gpu=50, env=dict(CUDA_VISIBLE_DEVICES="GPU-1"))[1])  # the user's own word

    def test_a_program_left_behind_does_not_keep_the_job_open(self):
        child = "import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time; time.sleep(8)']); print('done')"
        t = time.monotonic()
        with patch.object(worker, "LEFTOVER_SECONDS", 1.0):
            result, log = self.run_job(child)
        self.assertLess(time.monotonic() - t, 6)
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("done", log)
        self.assertIn("left programs running", log)

    def test_no_room_for_a_receipt_starts_nothing(self):
        real = Path.open

        def full(p, *a, **k):
            if p.name == "result.reserve":
                raise OSError(28, "No space left on device")
            return real(p, *a, **k)
        marker = self.home / "ran"
        with patch.object(Path, "open", full):
            (self.root / "output.log").touch()
            result, _ = self.run_job(f"open({str(marker)!r}, 'w')")
        self.assertFalse(marker.exists())
        self.assertIn("No space", result["error"])
        self.assertNotEqual(result["exit_code"], 0)

    def test_a_partial_write_loses_nothing(self):
        real = Path.open

        class Slow:
            def __init__(self, stream): self.stream, self.fileno, self.read = stream, stream.fileno, getattr(stream, "read", None)
            def write(self, data): return self.stream.write(bytes(data)[:1000])
            def __enter__(self): return self
            def __exit__(self, *_): self.stream.close()
        with patch.object(Path, "open", lambda p, *a, **k: Slow(real(p, *a, **k)) if p.name == "output.log" else real(p, *a, **k)):
            _, log = self.run_job("print('y' * 50000)")
        self.assertEqual(log, "y" * 50000 + "\n")

    def test_python_output_is_not_held_back(self):
        self.assertEqual(self.run_job("import os; print(os.environ['PYTHONUNBUFFERED'])")[1].strip(), "1")

    def test_normal_output_is_complete(self):
        result, log = self.run_job("import sys; sys.stdout.write('ab' * 200000); sys.exit(3)")
        self.assertEqual((result["exit_code"], len(log), result["log_truncated"]), (3, 400000, False))

    def test_a_full_disk_costs_the_log_not_the_job(self):
        real = Path.open

        class Full:
            def __init__(self, stream): self.stream, self.fileno, self.read = stream, stream.fileno, getattr(stream, "read", None)
            def write(self, data): raise OSError(28, "No space left on device")
            def __enter__(self): return self
            def __exit__(self, *_): self.stream.close()
        with patch.object(Path, "open", lambda p, *a, **k: Full(real(p, *a, **k)) if p.name == "output.log" else real(p, *a, **k)), \
                patch("gpuqueue.worker.atomic_json", side_effect=OSError(28, "No space left on device")):
            result, _ = self.run_job("print('x' * 100000)")
        self.assertEqual(result["exit_code"], 0)
        self.assertIsNone(result["error"])
        self.assertTrue(result["log_truncated"])

    def test_frameworks_do_not_take_the_whole_card(self):
        show = "import os; print(os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE'), os.environ.get('TF_FORCE_GPU_ALLOW_GROWTH'))"
        self.assertEqual(self.run_job(show, gpu=50)[1].split(), ["false", "true"])
        (self.root / "output.log").unlink()
        own = dict(XLA_PYTHON_CLIENT_PREALLOCATE="true", TF_FORCE_GPU_ALLOW_GROWTH="false")
        self.assertEqual(self.run_job(show, gpu=50, env=own)[1].split(), ["true", "false"])
        (self.root / "output.log").unlink()
        self.assertEqual(self.run_job(show, gpu=50, env=dict(XLA_PYTHON_CLIENT_MEM_FRACTION=".3"))[1].split()[0], "None")


if __name__ == "__main__":
    unittest.main()
