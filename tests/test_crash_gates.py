"""Gate C0 crash tests: each states wanted behaviour and fails on 3af3038.

Fake backend and fake telemetry only. Every test uses a temporary home.
Nothing here starts a process, touches systemd, or reads the GPU.
"""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from noona import limits as limits_module
from noona.daemon import journal_boot_ends as REAL_JOURNAL_BOOT_ENDS
from noona.backend import atomic_json
from noona.policy import ACTIVE


class NoRealSystemPolicy(os.PathLike):
    """Any use of the real /etc/noona/policy.json from a test fails loudly."""
    def __fspath__(self):
        raise AssertionError("a test reached the real system policy path; pass a temp path")
    __str__ = __fspath__


# Armed for every test module in the run (discover imports all modules before running any test).
# CrashGateBase and test_queue's DaemonTests replace it with a temp path per test.
limits_module.SYSTEM_PATH = NoRealSystemPolicy()

# Fixture numbers only. The real ceilings are the owner's decision.
POLICY = dict(max_job_gb=80, max_total_gb=100)


class FakeTelemetry:
    """A large fake host so the existing capacity and RAM gates never decide these tests."""
    total_gb = 400
    available_gb = 390

    def sample(self, groups):
        return dict(total_gb=self.total_gb, available_gb=self.available_gb, cpus=64, gpu_ok=True,
                    gpu_util=0, external_pids=[], cpu_busy_percent=0, gpu_uuid="test",
                    time=time.time())

    def host(self):
        """Like the real Telemetry.host(): /proc fields only, read fresh in every tick."""
        return dict(total_gb=self.total_gb, available_gb=self.available_gb, cpus=64, cpu_busy_percent=0,
                    time=time.time())


class FakeBackend:
    def __init__(self, home):
        self.units = {}
        self.starts = []
        self.stops = []
        self.stats = {}  # N1: reclaimable bytes per ControlGroup; none unless a test sets it

    def reclaimable_bytes(self, group):
        # No page cache by default, so held memory equals MemoryCurrent as before N1.
        return self.stats.get(group, 0)

    def start(self, job):
        self.starts.append(job["id"])
        self.units[job["id"]] = dict(LoadState="loaded", ActiveState="active",
                                     MemoryCurrent="0", ControlGroup="/test")

    def inspect(self, job):
        return self.units.get(job["id"], dict(LoadState="not-found", ActiveState="inactive"))

    def stop(self, job):
        self.stops.append(job["id"])
        self.units.pop(job["id"], None)


class JournalEndsNow:
    """X3 fixture: every boot's last journal entry is 'now', i.e. the host went down right after the
    daemon's clean stop (an orderly reboot). Tests that need another journal patch their own."""
    def __contains__(self, boot):
        return True

    def __getitem__(self, boot):
        return time.time()


def journal_ends_now():
    return JournalEndsNow()


def request(**changes):
    result = dict(op="submit", name="x", project="p", owner="o", session="s", cwd="/tmp",
                  argv=["true"], env={"PATH": "/usr/bin"}, gb=10, cpus=2, gpu=0,
                  isolation="shared", max_seconds=60, after=[])
    result.update(changes)
    return result


class CrashGateBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="noona-crash-gate-")
        self.home = Path(self.tmp.name)
        self.patches = [patch("noona.daemon.Telemetry", FakeTelemetry),
                        patch("noona.daemon.Systemd", FakeBackend),
                        patch("noona.limits.SYSTEM_PATH", self.home / "system-policy.json"),
                        patch("noona.daemon.PSTORE_DIR", self.home / "pstore"),
                        patch("noona.daemon.USER_UNITS", self.home / "units"),
                        patch("noona.daemon.journal_boot_ends", journal_ends_now)]
        for p in self.patches:
            p.start()
        self.schedulers = []
        self.threads_before = set(threading.enumerate())

    def retire(self, s):
        """End a scheduler as a daemon stop would, so a test can start the next one on the same home."""
        s.close()
        s.sampler_thread.join(5)
        s.store.db.close()
        self.schedulers.remove(s)

    def start_loop(self, s):
        thread = threading.Thread(target=s.loop, daemon=True, name="noona-tick")
        thread.start()
        return thread

    def tearDown(self):
        # T1 (builder 2): stop every loop and sampler thread before the store is closed under it; a
        # loop thread using a closed SQLite connection crashed the interpreter once (SIGSEGV).
        for s in self.schedulers:
            s.close()
        deadline = time.monotonic() + 5
        started = [t for t in threading.enumerate() if t not in self.threads_before]
        for thread in started:
            thread.join(max(0.0, deadline - time.monotonic()))
        leaked = [thread.name for thread in started if thread.is_alive()]
        if not leaked:  # with a thread still running, leave the connection to the collector
            for s in self.schedulers:
                s.store.db.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()
        self.assertEqual(leaked, [], "T1: threads still running after the test")

    def scheduler(self):
        from noona.daemon import Scheduler
        s = Scheduler(self.home)
        s.legacy_jobs = lambda: []
        s.config["quiet_seconds"] = 0
        self.schedulers.append(s)
        return s

    @staticmethod
    def tick(s):
        with s.condition:
            s.tick()

    def cli(self, argv, rpc):
        """Run the real CLI with a captured rpc and a minimal environment."""
        from noona import cli
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli, "rpc", rpc), \
                patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}, clear=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["--home", str(self.home)] + argv)
        return code, out.getvalue(), err.getvalue()


class B1OwnerCeiling(CrashGateBase):
    def test_b1_owner_policy_refuses_over_max_job_gb_and_caps_total(self):
        atomic_json(self.home / "policy.json", POLICY)
        s = self.scheduler()

        with self.subTest("submit over max_job_gb is refused at submit time"):
            try:
                job = s.handle(request(gb=88))
            except ValueError as exc:
                self.assertIn("max_job_gb", str(exc))
            else:
                self.fail(f"B1: 88 GiB accepted at submit (job {job['id'][:12]}, state {job['state']}) "
                          f"despite policy.json max_job_gb={POLICY['max_job_gb']}")

        with self.subTest("extra request fields cannot raise the ceiling"):
            try:
                job = s.handle(request(gb=88, max_job_gb=200, max_total_gb=400, policy=None))
            except ValueError:
                pass
            else:
                self.fail("B1: 88 GiB accepted when the request carried max_job_gb=200")

        with self.subTest("the real CLI path is refused too"):
            # --session keeps B10's session rule from answering first once both are wired.
            code, out, err = self.cli(["submit", "--session", "t", "--gb", "88", "--", "true"],
                                      lambda home, req: s.handle(req))
            self.assertNotEqual(code, 0, f"B1: `noona submit --gb 88` exited 0 and printed job {out.strip()[:12]}"
                                f" despite max_job_gb={POLICY['max_job_gb']}")
            self.assertIn("max_job_gb", err)

        with self.subTest("no submit flag names a ceiling or policy"):
            from noona.cli import parser
            submit = parser()._subparsers._group_actions[0].choices["submit"]
            flags = [o for a in submit._actions for o in a.option_strings]
            self.assertFalse([f for f in flags if "policy" in f or "max-job" in f or "max-total" in f], flags)

        with self.subTest("running jobs together stay within max_total_gb"):
            for j in s.store.unfinished():
                s.handle(dict(op="cancel", id=j["id"]))
            first = s.handle(request(name="first", gb=60))
            second = s.handle(request(name="second", gb=60))
            for _ in range(3):
                self.tick(s)
            started = [i for i in (first["id"], second["id"]) if i in s.backend.starts]
            self.assertLessEqual(len(started), 1,
                                 f"B1: two 60 GiB jobs running together (120 GiB) despite "
                                 f"max_total_gb={POLICY['max_total_gb']}")


class B6SafeModeAfterUncleanEnd(CrashGateBase):
    def test_b6_unclean_end_holds_admissions_until_release_and_quarantines_running_job(self):
        before = self.scheduler()
        running = before.handle(request(name="was-running", gb=80))
        self.tick(before)
        self.assertIn(running["id"], before.backend.starts)
        queued = before.handle(request(name="queued-before-crash", gb=80))
        # Simulate the crash: the job's start belongs to a previous boot, the daemon
        # writes nothing on the way out, and the new backend has no unit for it.
        before.store.update(before.store.get(running["id"]), boot="boot-before-crash")
        self.assertEqual(before.store.get(running["id"])["state"], "running")
        self.retire(before)

        after = self.scheduler()
        try:
            after.handle(request(name="submitted-after-reboot", gb=88))
        except ValueError:
            pass  # refusing new work in safe mode is also acceptable here
        for _ in range(3):
            self.tick(after)

        admitted = [after.store.get(i)["name"] for i in after.backend.starts]
        self.assertEqual(admitted, [], f"B6: restarted daemon admitted {admitted} after an unclean end "
                                       f"with a job running, before any release")
        old = after.store.get(running["id"])
        self.assertNotIn(old["state"], ACTIVE)
        self.assertTrue(old.get("quarantined"),
                        f"B6: job running at the crash is state={old['state']!r} reason={old['reason']!r},"
                        f" not quarantined")
        self.assertTrue(after.handle(dict(op="status")).get("safe_mode"),
                        "B6: status does not report safe mode")
        # Owner decision 5 (added with the guide's OK): a small CPU job of another workload still runs.
        small = after.handle(request(name="small-cpu", gb=4, argv=["echo", "small"]))
        self.tick(after)
        self.assertIn(small["id"], after.backend.starts, "B6: a small CPU job was held in safe mode "
                      f"(reason={after.store.get(small['id'])['reason']!r})")

        after.handle(dict(op="release"))
        self.tick(after)
        self.assertIn(queued["id"], after.backend.starts, "B6: release did not resume admissions")
        self.assertNotIn(running["id"], after.backend.starts, "B6: quarantined job was restarted")



class SafeModeDetails(CrashGateBase):
    """C1 slice 2 row 4: the owner's safe-mode decision and the guide's answers Q5, Q6."""
    def crash_with_job_running(self, clean=False, argv=("true",)):
        before = self.scheduler()
        running = before.handle(request(name="was-running", gb=8, argv=list(argv)))
        self.tick(before)
        before.store.update(before.store.get(running["id"]), boot="boot-before-crash")
        if clean:
            before.mark_clean_shutdown()
        self.retire(before)
        return running

    def test_clean_reboot_gives_no_safe_mode(self):
        self.crash_with_job_running(clean=True)
        after = self.scheduler()
        self.assertFalse(after.handle(dict(op="status"))["safe_mode"])
        big = after.handle(request(name="big-after", gb=40, argv=["echo", "big"]))
        self.tick(after)
        self.tick(after)
        self.assertIn(big["id"], after.backend.starts)

    def test_crash_record_after_last_start_means_unclean_even_with_marker(self):
        self.crash_with_job_running(clean=True)
        (self.home / "pstore" / str(int(time.time()) + 1)).mkdir(parents=True)  # a new crash record dir
        status = self.scheduler().handle(dict(op="status"))
        self.assertTrue(status["safe_mode"], "Q5: a kernel crash record newer than the last daemon start "
                                             "did not trigger safe mode")
        self.assertIn("kernel crash record", status["safe_mode"]["reason"])

    def test_old_crash_record_does_not_trigger(self):
        (self.home / "pstore" / "1000").mkdir(parents=True)  # from long before this daemon started
        self.crash_with_job_running(clean=True)
        self.assertFalse(self.scheduler().handle(dict(op="status"))["safe_mode"])

    def test_same_boot_daemon_crash_is_a_warning_only(self):
        before = self.scheduler()
        job = before.handle(request(name="survivor", gb=40))
        self.tick(before)
        self.retire(before)
        after = self.scheduler()  # same boot, no clean-shutdown record
        status = after.handle(dict(op="status"))
        self.assertFalse(status["safe_mode"])
        self.assertTrue(any("same boot" in w["warning"] for w in status["warnings"]), status["warnings"])
        self.assertIn("warning", [e["kind"] for e in after.store.events(job_id=job["id"])])
        big = after.handle(request(name="big", gb=40, argv=["echo", "big"]))
        self.tick(after)
        self.tick(after)
        self.assertIn(big["id"], after.backend.starts, "same-boot restart must not hold big jobs")

    def test_status_lists_quarantined_jobs_and_how_to_release(self):
        running = self.crash_with_job_running()
        after = self.scheduler()
        twin = after.handle(request(name="same-workload", gb=4))  # same cwd + argv as the crashed job
        gpu = after.handle(request(name="gpu-job", gpu=50, gb=4, gpu_gb=10))
        self.tick(after)
        self.tick(after)
        status = after.handle(dict(op="status"))
        listed = {q["id"]: q for q in status["quarantined"]}
        self.assertIn(running["id"], listed)
        self.assertIn(twin["id"], listed)
        self.assertIn("same workload", listed[twin["id"]]["why"])
        self.assertIn("noona release", status["safe_mode"]["release"])
        self.assertNotIn(twin["id"], after.backend.starts, "a small job with the crashed job's workload ran")
        self.assertNotIn(gpu["id"], after.backend.starts, "a GPU job ran in safe mode")
        released = after.handle(dict(op="release"))
        self.assertIn(twin["id"], released["released"])
        self.assertFalse(after.handle(dict(op="status"))["safe_mode"])

    def test_safe_mode_survives_a_daemon_restart_until_released(self):
        self.crash_with_job_running()
        first = self.scheduler()
        self.assertTrue(first.safe_mode)
        first.mark_clean_shutdown()
        self.retire(first)
        self.assertTrue(self.scheduler().handle(dict(op="status"))["safe_mode"])

class B8ControlsSurviveHungTelemetry(CrashGateBase):
    DEADLINE = 2.0

    def test_b8_status_and_cancel_answer_while_telemetry_hangs(self):
        s = self.scheduler()
        job = s.handle(request(gb=10))
        self.tick(s)
        self.assertIn(job["id"], s.backend.starts)

        entered, release = threading.Event(), threading.Event()
        normal = s.telemetry.sample

        def hung(groups):
            entered.set()
            release.wait(30)  # "forever" for this test; released in finally
            return normal(groups)

        s.telemetry.sample = hung
        results = {}

        def call(name, req):
            try:
                results[name] = s.handle(req)
            except Exception as exc:  # recorded, not raised, so the join below decides
                results[name] = exc

        ticker = threading.Thread(target=self.tick, args=(s,), daemon=True)
        clients = [threading.Thread(target=call, args=("status", dict(op="status")), daemon=True),
                   threading.Thread(target=call, args=("cancel", dict(op="cancel", id=job["id"])), daemon=True)]
        try:
            ticker.start()
            in_telemetry = entered.wait(1.0)
            began = time.monotonic()
            for t in clients:
                t.start()
            for t in clients:
                t.join(max(0, began + self.DEADLINE - time.monotonic()))
            waited = time.monotonic() - began
            missing = [n for n in ("status", "cancel") if n not in results]
        finally:
            release.set()
            ticker.join(5)
            for t in clients:
                t.join(5)
        self.assertEqual(missing, [], f"B8: {missing} gave no answer within {self.DEADLINE:g} s "
                                      f"(waited {waited:.2f} s) while a telemetry call hung "
                                      f"(tick inside telemetry: {in_telemetry})")
        self.assertNotIsInstance(results["cancel"], Exception)


class B13SafeDefaults(CrashGateBase):
    def test_b13_no_gpu_requested_means_share_zero_and_max_min_is_finite(self):
        sent = []

        def capture(home, req):
            sent.append(req)
            return dict(req, id="0" * 32, state="queued")

        code, _, err = self.cli(["submit", "--", "true"], capture)
        self.assertEqual(code, 0, err)
        req = sent[-1]
        with self.subTest("GPU share defaults to 0 when no GPU is asked for"):
            self.assertEqual(req["gpu"], 0, f"B13: `noona submit -- true` sends gpu={req['gpu']:g}, want 0")
        with self.subTest("--max-min has a finite positive default"):
            self.assertTrue(math.isfinite(req["max_seconds"]) and req["max_seconds"] > 0,
                            f"B13: `noona submit -- true` sends max_seconds={req['max_seconds']:g} (unlimited)")
        with self.subTest("an explicit GPU share is kept"):
            self.cli(["submit", "--gpu-share", "30", "--", "true"], capture)
            self.assertEqual(sent[-1]["gpu"], 30)

    def capture(self):
        sent = []
        return sent, lambda home, req: sent.append(req) or dict(req, id="0" * 32, state="queued")

    def test_b13_exclusive_job_must_say_gpu_or_cpu(self):
        sent, rpc = self.capture()
        code, _, err = self.cli(["submit", "--exclusive", "--", "true"], rpc)
        self.assertNotEqual(code, 0, f"B13: `noona submit --exclusive` without --gpu-share/--cpu-only was sent "
                                     f"(gpu={sent[-1]['gpu'] if sent else None})")
        self.assertIn("--gpu-share", err)
        self.assertIn("--cpu-only", err)
        self.assertEqual(sent, [])

    def test_b13_cpu_only_and_gpu_share_together_are_refused(self):
        sent, rpc = self.capture()
        code, _, err = self.cli(["submit", "--cpu-only", "--gpu-share", "30", "--", "true"], rpc)
        self.assertNotEqual(code, 0, f"B13: `--cpu-only --gpu-share 30` was sent (gpu={sent[-1]['gpu'] if sent else None}); "
                                     f"one flag silently overrode the other")
        self.assertIn("--cpu-only", err)
        self.assertEqual(sent, [])

    def test_b13_no_gpu_notice_reaches_json_reply(self):
        sent, rpc = self.capture()
        code, out, err = self.cli(["submit", "--json", "--", "true"], rpc)
        self.assertEqual(code, 0, err)
        notices = json.loads(out).get("notices") or []
        self.assertTrue(any("CUDA is hidden" in n for n in notices),
                        f"B13: `noona submit --json -- true` reply has no no-GPU notice (notices={notices})")
        self.assertIn("CUDA is hidden", err)
        with self.subTest("--isolation gpu still means a GPU job (share 50), no notice"):
            code, out, err = self.cli(["submit", "--json", "--isolation", "gpu", "--", "true"], rpc)
            self.assertEqual((code, sent[-1]["gpu"], json.loads(out).get("notices") or []), (0, 50, []))


# Fixture numbers only, per term. The real numbers are the owner's decision.
# Key names as in noona/limits.py: max_gpu_job_cpu_gb is the CPU + cache ceiling of a GPU job.
GPU_POLICY = dict(max_gpu_job_cpu_gb=16, max_job_gpu_gb=80, max_total_gb=100)


class FakeChild:
    """Stands in for the job process inside the real worker; nothing is executed."""
    def __init__(self):
        self.stdout = open(os.devnull, "rb")

    def poll(self):
        return 0

    wait = poll


class B2GpuMemoryDeclaredPerTerm(CrashGateBase):
    def submit(self, s, **changes):
        return s.handle(request(gpu=50, **changes))

    def test_b2_gpu_job_declares_gpu_gb_and_each_term_has_its_own_ceiling(self):
        atomic_json(self.home / "policy.json", GPU_POLICY)
        s = self.scheduler()

        def refused(label, word, **changes):
            try:
                job = self.submit(s, **changes)
            except ValueError as exc:
                self.assertIn(word, str(exc))
            else:
                self.fail(f"B2: {label}: accepted as job {job['id'][:12]} "
                          f"(declared gb={job['gb']:g}, gpu_gb={job.get('gpu_gb')})")

        with self.subTest("a GPU job without gpu_gb is refused"):
            refused("GPU job with no GPU memory declaration", "gpu_gb", gb=8)
        with self.subTest("gpu_gb over max_job_gpu_gb is refused"):
            refused("gpu_gb=88 over max_job_gpu_gb=80", "max_job_gpu_gb", gb=8, gpu_gb=88)
        with self.subTest("gb (CPU + cache) over max_gpu_job_cpu_gb is refused for a GPU job"):
            refused("gb=20 over max_gpu_job_cpu_gb=16", "max_gpu_job_cpu_gb", gb=20, gpu_gb=70)
        with self.subTest("the ceilings are per term, not on the sum"):
            job = self.submit(s, gb=12, gpu_gb=80)  # sum 92 is fine: each term is within its own ceiling
            self.assertEqual(job["state"], "queued")
        with self.subTest("a CPU-only job needs no gpu_gb"):
            self.assertEqual(s.handle(request(gpu=0, gb=8))["state"], "queued")

        with self.subTest("the GPU budget reaches the job as NOONA_GPU_GB"):
            for j in s.store.unfinished():
                s.handle(dict(op="cancel", id=j["id"]))
            try:
                job = self.submit(s, name="budgeted", gb=8, gpu_gb=70)
            except ValueError as exc:
                self.fail(f"B2: a compliant GPU job was refused: {exc}")
            self.tick(s)
            self.assertIn(job["id"], s.backend.starts)
            seen = {}

            def popen(argv, **kwargs):
                seen.update(kwargs["env"])
                return FakeChild()

            from noona import worker
            with patch.object(worker.subprocess, "Popen", popen):
                worker.run(self.home, job["id"])
            self.assertEqual(seen.get("NOONA_GPU_GB"), "70",
                             f"B2: job env has NOONA_GPU_GB={seen.get('NOONA_GPU_GB')!r}; "
                             f"noona vars present: {sorted(k for k in seen if k.startswith('NOONA_'))}")

        with self.subTest("the CLI has --gpu-gb"):
            sent = []
            try:
                code, _, err = self.cli(["submit", "--gpu-share", "50", "--gb", "8", "--gpu-gb", "70", "--", "true"],
                                        lambda home, req: sent.append(req) or dict(req, id="0" * 32))
            except SystemExit as exc:
                self.fail(f"B2: `noona submit --gpu-gb 70` rejected by the CLI parser (exit {exc.code})")
            self.assertEqual(code, 0, err)
            self.assertEqual(sent[-1].get("gpu_gb"), 70)


class B7WorkloadKey(CrashGateBase):
    """Key = cwd + argv only (guide decision 2026-12-19): no file is read."""
    def test_b7_same_cwd_and_argv_give_same_workload_key(self):
        s = self.scheduler()
        work = self.home / "work"
        work.mkdir()
        other = self.home / "other"
        other.mkdir()
        argv = ["bash", "-c", "m1/m3.sh > m1/m3.out 2>&1"]

        a = s.handle(request(name="m3_lost", cwd=str(work), argv=argv, env={"PATH": "/usr/bin", "RUN": "1"}))
        b = s.handle(request(name="m3_retry", owner="other", cwd=str(work), argv=argv,
                             env={"PATH": "/usr/bin", "RUN": "2"}))
        self.assertTrue(a.get("workload_key"),
                        f"B7: job has no workload_key; its only identity is fingerprint, which differs for the "
                        f"same workload: {a['fingerprint'][:12]} vs {b['fingerprint'][:12]} (name, owner, env differ)")
        self.assertEqual(a["workload_key"], b["workload_key"],
                         "B7: same cwd + argv, different name/owner/env, got different workload keys")
        c = s.handle(request(name="m3_lost", cwd=str(work), argv=argv[:-1] + ["m1/m2.sh"]))
        self.assertNotEqual(a["workload_key"], c.get("workload_key"), "B7: changing argv did not change the key")
        d = s.handle(request(name="m3_lost", cwd=str(other), argv=argv))
        self.assertNotEqual(a["workload_key"], d.get("workload_key"), "B7: changing cwd did not change the key")


class FakeGpuTelemetry(FakeTelemetry):
    """Reports every GPU compute process with its cgroup, and classifies external ones
    the way backend.py:110-118 does (inside any managed job cgroup = not external)."""
    def __init__(self):
        self.gpu_pids = {}

    def sample(self, groups):
        result = super().sample(groups)
        managed = [g for g in groups if g]
        result["external_pids"] = [pid for pid, g in self.gpu_pids.items()
                                   if not any(g == m or g.startswith(m + "/") for m in managed)]
        result["gpu_pids"] = dict(self.gpu_pids)
        return result


class PerJobCgroupBackend(FakeBackend):
    def start(self, job):
        super().start(job)
        self.units[job["id"]]["ControlGroup"] = f"/app.slice/noona-job-{job['id']}.service"


class B12UndeclaredGpuUse(CrashGateBase):
    def setUp(self):
        super().setUp()
        for p in self.patches:
            p.stop()
        self.patches = [patch("noona.daemon.Telemetry", FakeGpuTelemetry),
                        patch("noona.daemon.Systemd", PerJobCgroupBackend),
                        patch("noona.limits.SYSTEM_PATH", self.home / "system-policy.json"),
                        patch("noona.daemon.PSTORE_DIR", self.home / "pstore"),
                        patch("noona.daemon.USER_UNITS", self.home / "units"),
                        patch("noona.daemon.journal_boot_ends", journal_ends_now)]
        for p in self.patches:
            p.start()

    def test_b12_gpu_process_inside_gpu0_job_is_flagged(self):
        s = self.scheduler()
        cpu = s.handle(request(name="declared-cpu-only", gpu=0, gb=4))
        gpu = s.handle(request(name="declared-gpu", gpu=50, gb=10, gpu_gb=10))
        self.tick(s)
        self.tick(s)  # the daemon starts at most one job per tick (daemon.py:211-223)
        self.assertEqual(sorted(s.backend.starts), sorted([cpu["id"], gpu["id"]]))
        cpu_group = s.backend.units[cpu["id"]]["ControlGroup"]
        gpu_group = s.backend.units[gpu["id"]]["ControlGroup"]
        # pid 4242 is a GPU process in a child cgroup of the gpu=0 job; 4343 is in the GPU job.
        s.telemetry.gpu_pids = {4242: cpu_group + "/worker", 4343: gpu_group}
        self.tick(s)
        self.tick(s)
        self.assertEqual(s.sample["external_pids"], [], "precondition: both GPU pids count as managed")

        def flags(job):
            record = s.store.get(job["id"])
            kinds = [e["kind"] for e in s.store.events(job_id=job["id"])]
            marked = [f for f in record.get("flags") or [] if "gpu" in f.lower()]
            return record, kinds, marked or [k for k in kinds if k == "flagged"]

        record, kinds, marked = flags(cpu)
        self.assertTrue(marked, f"B12: GPU process 4242 inside gpu=0 job {record['name']!r} is not flagged "
                                f"(flags={record.get('flags')!r}, events={kinds}, external_pids="
                                f"{s.sample['external_pids']})")
        self.assertEqual(record["state"], "running", "B12: flag only; the job must not be stopped")
        self.assertNotIn(cpu["id"], s.backend.stops)
        self.assertFalse(flags(gpu)[2], "B12: a GPU process inside a GPU job must not be flagged")


class B14aTotalGpuMemory(CrashGateBase):
    def test_b14a_running_gpu_jobs_stay_within_max_total_gpu_gb_in_shared_mode(self):
        # 80, not 100: a user policy may only tighten the 80.4 default, so 100 would be ignored.
        atomic_json(self.home / "policy.json", dict(GPU_POLICY, max_total_gpu_gb=80))
        s = self.scheduler()
        try:
            a = s.handle(request(name="gpu-a", gpu=50, gb=8, gpu_gb=60, isolation="shared"))
            b = s.handle(request(name="gpu-b", gpu=50, gb=8, gpu_gb=60, isolation="shared"))
        except ValueError as exc:
            self.fail(f"B14a: a compliant 60 GiB GPU job was refused at submit: {exc}")
        self.tick(s)
        s.telemetry.available_gb = 330  # the first has loaded, so only the total can hold the second back
        for _ in range(3):
            self.tick(s)
        running = [s.store.get(i)["name"] for i in (a["id"], b["id"]) if i in s.backend.starts]
        self.assertLessEqual(len(running), 1, f"B14a: {running} running together in shared mode with gpu_gb "
                                              f"60 + 60 = 120 despite max_total_gpu_gb=80")
        with self.subTest("jobs within the total still run together"):
            for j in s.store.unfinished():
                s.handle(dict(op="cancel", id=j["id"]))
            for _ in range(2):
                self.tick(s)
            c = s.handle(request(name="gpu-c", gpu=40, gb=8, gpu_gb=40))
            d = s.handle(request(name="gpu-d", gpu=40, gb=8, gpu_gb=40))
            s.telemetry.available_gb = 390
            self.tick(s)
            s.telemetry.available_gb = 350  # c has loaded its 40 (G2: GPU jobs load one at a time)
            for _ in range(3):
                self.tick(s)
            self.assertIn(c["id"], s.backend.starts)
            self.assertIn(d["id"], s.backend.starts)


class HangingStartupTelemetry(FakeTelemetry):
    release = threading.Event()

    def sample(self, groups):
        self.release.wait(30)  # released in the test's finally
        return super().sample(groups)


class B14fSocketBeforeTelemetry(CrashGateBase):
    DEADLINE = 3.0

    def status(self, deadline):
        import socket
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(max(0.1, deadline - time.monotonic()))
            client.connect(str(self.home / "queue.sock"))
            client.sendall(b'{"op": "status"}\n')
            with client.makefile("rb") as stream:
                return json.loads(stream.readline())

    def test_b14f_daemon_answers_status_while_startup_telemetry_hangs(self):
        from noona import daemon
        atomic_json(self.home / "config.json", dict(poll_seconds=3600))
        servers = []

        class RecordingServer(daemon.Server):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                servers.append(self)

        HangingStartupTelemetry.release = threading.Event()
        answer, error = None, None
        with patch.object(daemon, "Telemetry", HangingStartupTelemetry), \
                patch.object(daemon, "Server", RecordingServer), \
                patch.object(daemon.Scheduler, "legacy_jobs", lambda self: []):
            runner = threading.Thread(target=daemon.serve, args=(self.home,), daemon=True)
            try:
                runner.start()
                deadline = time.monotonic() + self.DEADLINE
                while not (self.home / "queue.sock").exists() and time.monotonic() < deadline:
                    time.sleep(0.05)
                try:
                    answer = self.status(deadline)
                except (OSError, ValueError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                socket_seen = (self.home / "queue.sock").exists()
            finally:
                HangingStartupTelemetry.release.set()
                for _ in range(60):
                    if servers:
                        break
                    time.sleep(0.05)
                for server in servers:
                    stopper = threading.Thread(target=server.shutdown, daemon=True)
                    stopper.start()
                    stopper.join(5)
                runner.join(5)
        self.assertIsNotNone(answer, f"B14f: no status answer {self.DEADLINE:g} s into daemon start-up while "
                                     f"telemetry hung (control socket present: {socket_seen}; {error})")
        self.assertTrue(answer["ok"], answer)
        telemetry = answer["data"].get("telemetry") or {}
        self.assertFalse(telemetry.get("gpu_ok", True),
                         f"B14f: status during hung start-up telemetry does not report it unhealthy: {telemetry}")


class B10SessionRequired(CrashGateBase):
    def test_b10_gpu_or_big_job_without_session_is_refused_with_how_to(self):
        atomic_json(self.home / "policy.json", dict(GPU_POLICY, session_required_over_gb=16))
        s = self.scheduler()

        def refused(label, **changes):
            try:
                job = s.handle(request(**changes))
            except ValueError as exc:
                self.assertTrue("NOONA_SESSION" in str(exc) or "--session" in str(exc),
                                f"B10: refusal does not say how to set the session: {exc}")
            else:
                self.fail(f"B10: {label} with empty session accepted as job {job['id'][:12]}")

        with self.subTest("GPU job, empty session"):
            refused("gpu=50 job", session="", gpu=50, gb=8, gpu_gb=10)
        with self.subTest("CPU job over the threshold, empty session"):
            refused("gpu=0 gb=32 job (threshold 16)", session="", gpu=0, gb=32)
        with self.subTest("CLI with no NOONA_SESSION in the environment"):
            # gpu_gb is added in the rpc, so this subtest does not depend on B2's --gpu-gb flag.
            with patch("sys.stdin", None):  # an agent; a person at a terminal gets the session "terminal"
                code, out, err = self.cli(["submit", "--gpu-share", "50", "--gb", "8", "--", "true"],
                                          lambda home, req: s.handle(dict(req, gpu_gb=10)))
            self.assertNotEqual(code, 0, f"B10: `noona submit --gpu-share 50` without a session exited 0 "
                                         f"(job {out.strip()[:12]})")
            self.assertTrue("NOONA_SESSION" in err or "--session" in err, err)
        with self.subTest("a person at a terminal need not name a session"), \
                patch.dict(os.environ), patch("sys.stdin") as stdin:
            os.environ.pop("NOONA_SESSION", None)
            stdin.isatty.return_value = True
            code, out, err = self.cli(["submit", "--gpu-share", "50", "--gb", "8", "--", "true"],
                                      lambda home, req: s.handle(dict(req, gpu_gb=10)))
            self.assertEqual(code, 0, err)
            self.assertEqual(s.store.get(out.strip())["session"], "terminal")
        with self.subTest("small CPU job without a session is still accepted"):
            self.assertEqual(s.handle(request(session="", gpu=0, gb=4))["state"], "queued")
        with self.subTest("GPU job with a session is accepted"):
            self.assertEqual(s.handle(request(session="agent-7", gpu=50, gb=8, gpu_gb=10))["state"], "queued")


class B8SamplerContract(CrashGateBase):
    """C1 slice 1: telemetry runs off the lock, one call at a time, and stale data admits nothing."""
    TICK_DEADLINE = 5.0

    def stuck_telemetry(self, s):
        calls, release, normal = [], threading.Event(), s.telemetry.sample

        def stuck(groups):
            calls.append(time.monotonic())
            release.wait(10)  # bounded so a broken build fails instead of hanging; released in finally
            return normal(groups)
        s.telemetry.sample = stuck
        return calls, release

    def tick_in_thread(self, s):
        ticker = threading.Thread(target=self.tick, args=(s,), daemon=True)
        ticker.start()
        ticker.join(self.TICK_DEADLINE)
        return not ticker.is_alive()

    def test_stale_telemetry_blocks_gpu_admission(self):
        s = self.scheduler()
        self.tick(s)
        calls, release = self.stuck_telemetry(s)
        try:
            self.assertTrue(self.tick_in_thread(s), "tick did not return while a telemetry call hung")
            job = s.handle(request(name="gpu-job", gpu=50, gb=8, gpu_gb=8))
            s.clock = lambda: time.monotonic() + 100  # the last good sample is now 100 s old
            self.assertTrue(self.tick_in_thread(s), "tick did not return while a telemetry call hung")
            health = s.handle(dict(op="status")).get("telemetry_health") or {}
            self.assertNotIn(job["id"], s.backend.starts,
                             f"GPU job admitted on telemetry {health.get('age_seconds', 0):.0f} s old "
                             f"(stale after {health.get('stale_after_seconds')} s)")
            self.assertIn("telemetry", s.store.get(job["id"])["reason"])
            self.assertFalse(health["healthy"])
            self.assertIsNotNone(health["call_outstanding_since"])
        finally:
            release.set()

    def test_stale_gpu_telemetry_still_admits_cpu_job(self):
        """Review R3 / owner decision: stale GPU telemetry holds GPU jobs only; CPU jobs use fresh /proc."""
        s = self.scheduler()
        self.tick(s)
        calls, release = self.stuck_telemetry(s)
        try:
            self.assertTrue(self.tick_in_thread(s), "tick did not return while a telemetry call hung")
            cpu = s.handle(request(name="cpu-job", gpu=0, gb=4))
            s.clock = lambda: time.monotonic() + 100
            self.assertTrue(self.tick_in_thread(s), "tick did not return while a telemetry call hung")
            record = s.store.get(cpu["id"])
            self.assertIn(cpu["id"], s.backend.starts,
                          f"R3: CPU-only job held while only GPU telemetry was stale (reason={record['reason']!r})")
        finally:
            release.set()

    def test_no_second_telemetry_call_while_one_is_outstanding(self):
        s = self.scheduler()
        self.tick(s)
        calls, release = self.stuck_telemetry(s)
        try:
            returned = [self.tick_in_thread(s) for _ in range(4)]
            time.sleep(0.2)  # give any extra call a moment to start
            self.assertEqual(len(calls), 1, f"{len(calls)} telemetry calls started while the first was still "
                                            f"outstanding (4 ticks)")
            self.assertEqual(returned, [True] * 4, "a tick did not return while a telemetry call hung")
            health = s.handle(dict(op="status"))["telemetry_health"]
            self.assertIsNotNone(health["call_outstanding_since"], health)
        finally:
            release.set()



class LimitsWiring(CrashGateBase):
    """C1 slice 2 row 1: owner limits in the daemon (guide answers Q1, Q2)."""
    def test_no_test_can_read_the_real_system_policy(self):
        with patch.object(limits_module, "SYSTEM_PATH", NoRealSystemPolicy()):
            from noona.daemon import Scheduler
            with self.assertRaisesRegex(AssertionError, "real system policy path"):
                Scheduler(self.home)

    def test_invalid_policy_refuses_submits_and_holds_but_status_answers(self):
        (self.home / "policy.json").write_text('{"max_job_gpu_gb": "lots"}')
        s = self.scheduler()
        with self.assertRaisesRegex(ValueError, "owner policy invalid"):
            s.handle(request(gb=4))
        status = s.handle(dict(op="status"))
        self.assertIn("must be a number", status["limits_error"])

    def test_status_shows_effective_limits_and_their_source(self):
        atomic_json(self.home / "policy.json", dict(max_job_gpu_gb=70, max_total_gpu_gb=96))
        status = self.scheduler().handle(dict(op="status"))
        limits = status["limits"]
        self.assertEqual((limits["limits"]["max_job_gpu_gb"], limits["source"]["max_job_gpu_gb"]), (70, "user"))
        self.assertEqual((limits["limits"]["max_total_gpu_gb"], limits["source"]["max_total_gpu_gb"]),
                         (80.4, "default"))
        self.assertTrue(any("max_total_gpu_gb=96 IGNORED" in n for n in limits["notes"]), limits["notes"])


class GpuLoadingWindow(CrashGateBase):
    """Guide answer Q4 (interim guard until C2/B3): while a GPU job is loading, its whole gpu_gb counts
    as outstanding in the MemAvailable gate, because uncharged GPU memory shows up there only later.
    Changed by builder 2 for X2: no 10 min window any more; gpu_gb counts until the
    host is seen to lose it. The first half is unchanged; the second half used to assert the X2 hole."""
    def test_cpu_job_held_while_gpu_job_loads_and_admitted_after_window(self):
        s = self.scheduler()
        s.telemetry.available_gb = 110  # host total 400: capacity is not what decides here
        engine = s.handle(request(name="engine", gpu=50, gb=8, gpu_gb=80))
        self.tick(s)
        self.assertIn(engine["id"], s.backend.starts)

        def started_ago(seconds):
            s.store.update(s.store.get(engine["id"]), started_mono=time.monotonic() - seconds)

        started_ago(120)  # 2 min into loading; MemAvailable still high
        cpu = s.handle(request(name="cpu-30", gpu=0, gb=30))
        self.tick(s)
        record = s.store.get(cpu["id"])
        self.assertNotIn(cpu["id"], s.backend.starts,
                         "Q4: 30 GiB CPU job admitted 2 min into an 80 GiB GPU job's loading window: "
                         "30 + 8 + 80 = 118 > 110 - 12")
        self.assertIn("RAM", record["reason"])
        started_ago(660)  # 11 min in, still not allocated (MemAvailable 110): still counted (X2)
        self.tick(s)
        self.assertNotIn(cpu["id"], s.backend.starts, "X2: CPU job admitted 11 min into a GPU job that has "
                                                      "not allocated yet")
        s.telemetry.available_gb = 30  # the engine's 80 GiB is now seen as allocated
        s.handle(dict(op="cancel", id=cpu["id"]))  # 30 GiB no longer fits at all
        small = s.handle(request(name="cpu-10", gpu=0, gb=10))
        self.tick(s)
        self.assertIn(small["id"], s.backend.starts, "X2: once the allocation is seen, the GPU job's gpu_gb must "
                      f"stop counting: 10 + 8 <= 30 - 12 (reason={s.store.get(small['id'])['reason']!r})")

# ---------------------------------------------------------------------------------------------
# Attack tests by builder 2 (adversarial review of C1 slice 1, 2026-12-19), copied unchanged in
# substance; only the imports differ, because they now live in this file.
# Findings A1-A4.
from noona.backend import GIB
import noona.daemon as daemon_module


class ScriptedTelemetry(FakeTelemetry):
    """available_gb and per-call delay are set by the test."""
    delay = 0.0
    gate = None  # threading.Event: if set, a call blocks until it is set

    def sample(self, groups):
        if self.gate is not None:
            self.gate.wait(10)
        if self.delay:
            time.sleep(self.delay)
        return super().sample(groups)


class Attack(CrashGateBase):
    def setUp(self):
        super().setUp()
        self.patches.append(patch("noona.daemon.Telemetry", ScriptedTelemetry))
        self.patches[-1].start()

    def wait_for_capacity(self, s, limit=2.0):
        end = time.monotonic() + limit
        while s.capacity is None and time.monotonic() < end:
            time.sleep(0.01)

    # ---- A1: a sample older than the previous admission is used for the RAM gate --------------
    def test_a1_ram_gate_uses_sample_taken_before_previous_admission(self):
        with patch.object(daemon_module, "TELEMETRY_WAIT_SECONDS", 0.2):
            s = self.scheduler()
            self.wait_for_capacity(s)
            t = s.telemetry
            t.available_gb = 390  # host: 400 total, 390 available
            a = s.handle(request(name="A", gb=16))
            self.tick(s)  # fresh sample, A admitted
            self.assertIn(a["id"], s.backend.starts)
            # A charges only 2 GiB to its cgroup, but host MemAvailable falls 340 GiB within the stale window
            # (uncharged GPU memory, register A2; or unmanaged work). Only MemAvailable can see that.
            s.backend.units[a["id"]]["MemoryCurrent"] = str(2 * GIB)
            t.available_gb = 50
            t.delay = 1.0  # next nvidia-smi pair is slower than the 0.2 s tick wait (B9: common during big jobs)
            b = s.handle(request(name="B", gb=60))
            self.tick(s)
            health = s.telemetry_health()
            # Correct answer: 60 + (16-2) = 74 > 50 - 12 = 38 -> refuse.
            self.assertNotIn(b["id"], s.backend.starts,
                             f"A1: B (60 GiB) admitted with host MemAvailable 50 GiB: the RAM gate used "
                             f"available_gb={s.sample['available_gb']:.0f} from a sample {health['age_seconds']:.2f} s old "
                             f"(healthy={health['healthy']}) taken before A started")

    def test_a1_control_fast_telemetry_refuses(self):
        s = self.scheduler()
        self.wait_for_capacity(s)
        t = s.telemetry
        a = s.handle(request(name="A", gb=16))
        self.tick(s)
        s.backend.units[a["id"]]["MemoryCurrent"] = str(2 * GIB)
        t.available_gb = 50
        b = s.handle(request(name="B", gb=60))
        self.tick(s)
        self.assertNotIn(b["id"], s.backend.starts)

    # ---- A2: a hung first nvidia-smi refuses every submit, though capacity needs no driver ---------
    def test_a2_hung_first_sample_refuses_cpu_only_submits_forever(self):
        ScriptedTelemetry.gate = threading.Event()  # first call hangs (driver wedged after a reboot)
        try:
            with patch.object(daemon_module, "SUBMIT_WAIT_SECONDS", 0.3):
                s = self.scheduler()
                errors = []
                for _ in range(2):
                    try:
                        s.handle(request(name="cpu-only", gb=1, gpu=0))
                    except ValueError as exc:
                        errors.append(str(exc))
                self.assertEqual(errors, [], "A2: CPU-only submits refused while nvidia-smi hangs; host capacity "
                                             "(MemTotal, cpu count) needs no driver call: " + "; ".join(errors[:1]))
        finally:
            ScriptedTelemetry.gate.set()
            ScriptedTelemetry.gate = None

    # ---- A3: sampler thread death is permanent and reported as an outstanding call ----------------
    def test_a3_sampler_thread_death_is_silent(self):
        class Garbage(ScriptedTelemetry):
            def sample(self, groups):
                d = super().sample(groups)
                d["total_gb"] = None  # garbage: set_capacity raises TypeError inside the locked block
                return d
        with patch("noona.daemon.Telemetry", Garbage):
            before = set(threading.enumerate())
            s = self.scheduler()
            mine = [t for t in threading.enumerate() if t not in before and t.name == "noona-telemetry"]
            time.sleep(0.3)
            alive = [t for t in mine if t.is_alive()]
            health = s.telemetry_health()
            self.assertTrue(alive or "dead" in str(health.get("error")),
                            f"A3: sampler thread died; health still says call_outstanding_since="
                            f"{health['call_outstanding_since']} error={health['error']!r}; no new sample can ever be "
                            f"taken (requested={s.sample_requested} done={s.sample_done})")


class AttackCadence(Attack):
    # ---- A4: a slow call ends the loop's poll wait early, so calls run back to back ----------------
    def test_a4_slow_telemetry_runs_back_to_back(self):
        calls = []

        class Slow(ScriptedTelemetry):
            def sample(self, groups):
                calls.append(time.monotonic())
                time.sleep(0.5)  # slower than the tick's wait below
                return FakeTelemetry.sample(self, groups)
        with patch("noona.daemon.Telemetry", Slow), patch.object(daemon_module, "TELEMETRY_WAIT_SECONDS", 0.1):
            s = self.scheduler()  # poll_seconds default 2.0
            self.start_loop(s)
            time.sleep(6.0)
            n = len(calls)
            gaps = [round(b - a, 2) for a, b in zip(calls, calls[1:])]
            # With poll_seconds=2 a 6 s window should hold about 3-4 calls.
            self.assertLessEqual(n, 5, f"A4: {n} telemetry calls in 6 s with poll_seconds=2 "
                                       f"(gaps between call starts {gaps}): each finished call's notify_all ends "
                                       f"the loop's poll wait, so a slow nvidia-smi runs back to back")

# ---------------------------------------------------------------------------------------------
# Re-review of Revision 1 by builder 2 (2026-12-19): N3 and N4 are builder 2's
# attacks (unchanged in substance; the loop is started with start_loop so
# tearDown stops it). The storm and in-telemetry-wait tests are builder 1's, for the N3 fix.
import sqlite3


class Rev1Review(CrashGateBase):
    # ---- N3 (builder 2): cancel of a running job waits for the next tick: up to poll + telemetry wait ---
    def test_n3_cancel_to_stop_latency(self):
        class Slow(FakeTelemetry):
            def sample(self, groups):
                time.sleep(1.5)  # B9: nvidia-smi slow during a big job
                return super().sample(groups)
        with patch("noona.daemon.Telemetry", Slow):
            s = self.scheduler()  # poll_seconds 2.0, TELEMETRY_WAIT_SECONDS 2.0 (defaults)
            job = s.handle(request(name="runaway", gb=10, gpu=0))
            self.start_loop(s)
            end = time.monotonic() + 10
            while job["id"] not in s.backend.starts and time.monotonic() < end:
                time.sleep(0.01)
            self.assertIn(job["id"], s.backend.starts)
            time.sleep(0.3)  # the loop is now in its poll wait
            t0 = time.monotonic()
            s.handle(dict(op="cancel", id=job["id"]))
            while job["id"] not in s.backend.stops and time.monotonic() < t0 + 10:
                time.sleep(0.01)
            took = time.monotonic() - t0
            self.assertLessEqual(took, 1.0, f"cancel -> stop took {took:.2f} s (poll 2 s, telemetry call 1.5 s): the "
                                            f"stop happens only in the next tick, which waits out the poll and then "
                                            f"the GPU call")

    # ---- N4 (builder 2): a store error inside the loop's except handler kills the tick thread for good ---
    def test_n4_store_error_twice_kills_tick_thread_cancel_never_acts(self):
        s = self.scheduler()
        s.config["poll_seconds"] = 0.1
        job = s.handle(request(name="a", gb=10, gpu=0))
        self.tick(s)
        self.assertIn(job["id"], s.backend.starts)
        real, fails = s.store.unfinished, [2]

        def flaky():
            if fails[0] > 0:
                fails[0] -= 1
                raise sqlite3.OperationalError("disk I/O error")
            return real()
        s.store.unfinished = flaky
        loop = self.start_loop(s)
        time.sleep(0.5)  # the store has recovered after two failures
        status = s.handle(dict(op="status"))
        s.handle(dict(op="cancel", id=job["id"]))
        time.sleep(0.5)
        self.assertTrue(loop.is_alive(), f"N4: tick thread died after 2 store errors; status still answers "
                                         f"(error={status['error']!r}, no liveness field); cancel set 'stopping' "
                                         f"but stops={s.backend.stops}")
        # builder 1: the fix's liveness fields, and the cancel took effect.
        status = s.handle(dict(op="status"))
        self.assertIs(status["loop_alive"], True)
        self.assertLess(status["last_tick_age_seconds"], 1.0)
        self.assertIn(job["id"], s.backend.stops)

    def test_n4_status_shows_a_dead_loop(self):
        s = self.scheduler()
        self.assertIsNone(s.handle(dict(op="status"))["loop_alive"], "no loop started: liveness unknown")

        def halt(*args, **kwargs):
            raise SystemExit  # escapes every except Exception: the thread ends
        s.tick = halt
        self.start_loop(s).join(5)
        self.assertIs(s.handle(dict(op="status"))["loop_alive"], False)

    def test_heartbeat_file_for_the_black_box(self):
        s = self.scheduler()
        s.config["poll_seconds"] = 0.05
        self.start_loop(s)
        path = self.home / "heartbeat.json"
        end = time.monotonic() + 3
        while not path.exists() and time.monotonic() < end:
            time.sleep(0.01)
        beat = json.loads(path.read_text())
        self.assertEqual(set(beat), {"boot", "mono", "state", "loop_alive", "last_tick_age", "stall_after"})
        self.assertEqual((beat["state"], beat["stall_after"]), ("running", 10.0))
        self.assertEqual(beat["boot"], Path("/proc/sys/kernel/random/boot_id").read_text().strip())
        self.assertIs(beat["loop_alive"], True)
        self.assertLess(beat["last_tick_age"], 1.0)
        self.assertLess(abs(time.monotonic() - beat["mono"]), 2.0)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def beat(self):
        return json.loads((self.home / "heartbeat.json").read_text())

    def test_heartbeat_is_written_before_the_first_tick_and_ages_from_the_start(self):
        s = self.scheduler()
        entered, let_go = threading.Event(), threading.Event()

        def hangs(*args, **kwargs):
            entered.set()
            let_go.wait(10)
        s.tick = hangs
        s.started_mono -= 60  # the daemon started a minute ago and no tick has finished
        self.start_loop(s)
        try:
            self.assertTrue(entered.wait(5))
            self.assertEqual(self.beat()["state"], "running")
            self.assertGreaterEqual(self.beat()["last_tick_age"], 60)
        finally:
            let_go.set()

    def test_heartbeat_stall_limit_follows_a_slower_poll(self):
        s = self.scheduler()
        s.config["poll_seconds"] = 30
        s.write_heartbeat()
        self.assertEqual(self.beat()["stall_after"], 90, "a healthy 30 s poll would read as stalled")

    def test_heartbeat_says_stopped_after_close_even_if_the_loop_writes_late(self):
        s = self.scheduler()
        entered, let_go = threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            entered.set()
            let_go.wait(10)
        s.tick = slow
        loop = self.start_loop(s)
        try:
            self.assertTrue(entered.wait(5))
            s.close()  # the tick holds the main lock: close() must not wait for it
            self.assertEqual((self.beat()["state"], self.beat()["loop_alive"]), ("stopped", False))
        finally:
            let_go.set()
        loop.join(5)
        self.assertFalse(loop.is_alive())
        self.assertEqual(self.beat()["state"], "stopped", "the ending loop overwrote the last heartbeat")

    def test_close_does_not_wait_for_a_stuck_heartbeat_write(self):
        s = self.scheduler()
        s.heartbeat_lock.acquire()  # as if a loop write hung on the disk
        try:
            t0 = time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()) as out:
                s.close()
            self.assertLess(time.monotonic() - t0, 3)
            self.assertIn("still stuck", out.getvalue())
        finally:
            s.heartbeat_lock.release()

    def test_heartbeat_is_what_the_black_box_reads(self):
        """Runs once blackbox.py and the daemon are in one tree; until then the fields are pinned above."""
        try:
            from noona.blackbox import Heartbeat
        except ImportError:
            self.skipTest("noona.blackbox is not in this tree yet")
        s = self.scheduler()
        s.write_heartbeat()
        self.assertEqual(dict(Heartbeat(self.home / "heartbeat.json")())["daemon"], "ok")
        s.close()
        self.assertEqual(dict(Heartbeat(self.home / "heartbeat.json")())["daemon"], "stopped")

    # ---- N3 fix (builder 1): a cancel arriving while a regular tick waits on telemetry stops at once --------
    def test_cancel_during_telemetry_wait_does_not_wait(self):
        gate = threading.Event()

        class Gated(FakeTelemetry):
            calls = 0

            def sample(self, groups):
                type(self).calls += 1
                if type(self).calls > 1:
                    gate.wait(10)  # the second call hangs until released (in finally)
                return super().sample(groups)
        try:
            with patch("noona.daemon.Telemetry", Gated):
                s = self.scheduler()
                job = s.handle(request(name="runaway", gb=10, gpu=0))
                self.tick(s)
                self.assertIn(job["id"], s.backend.starts)
                s.config["poll_seconds"] = 0.05
                self.start_loop(s)  # the first regular tick now waits up to 2 s on the hung call
                end = time.monotonic() + 3
                while Gated.calls < 2 and time.monotonic() < end:
                    time.sleep(0.01)
                time.sleep(0.1)
                t0 = time.monotonic()
                s.handle(dict(op="cancel", id=job["id"]))
                while job["id"] not in s.backend.stops and time.monotonic() < t0 + 5:
                    time.sleep(0.01)
                took = time.monotonic() - t0
                self.assertLessEqual(took, 0.5, f"cancel -> stop took {took:.2f} s while a GPU call hung")
        finally:
            gate.set()

    # ---- N3 fix (builder 1): a storm of operations does not raise the nvidia-smi rate -----------------------
    def test_operation_storm_does_not_raise_gpu_call_rate(self):
        calls = []

        class Counting(FakeTelemetry):
            def sample(self, groups):
                calls.append(time.monotonic())
                return super().sample(groups)
        with patch("noona.daemon.Telemetry", Counting):
            s = self.scheduler()  # poll_seconds 2.0
            self.start_loop(s)
            end = time.monotonic() + 4.0
            submitted = 0
            while time.monotonic() < end:
                job = s.handle(request(name=f"storm-{submitted}", gb=0.1, cpus=0.01, gpu=0))
                s.handle(dict(op="cancel", id=job["id"]))
                submitted += 1
                time.sleep(0.02)
            starts = [round(b - a, 2) for a, b in zip(calls, calls[1:])]
            self.assertGreater(submitted, 50)
            self.assertLessEqual(len(calls), 3, f"{len(calls)} GPU calls in 4 s with poll 2 s under {submitted} "
                                                f"submit+cancel pairs (gaps {starts})")
            self.assertTrue(all(gap >= 1.9 for gap in starts), f"GPU calls closer than poll_seconds: {starts}")


class NoticeOnRecord(CrashGateBase):
    """C1 slice 2 row 6: the B13 no-GPU notice is kept on the job record, so get and status show it."""
    def test_cli_notice_is_stored_on_the_job(self):
        s = self.scheduler()
        code, out, err = self.cli(["submit", "--json", "--", "true"], lambda home, req: s.handle(req))
        self.assertEqual(code, 0, err)
        job = json.loads(out)
        record = s.handle(dict(op="get", id=job["id"]))
        self.assertTrue(any("CUDA is hidden" in n for n in record.get("notices") or []), record.get("notices"))
        listed = {j["id"]: j for j in s.handle(dict(op="status"))["jobs"]}
        self.assertEqual(listed[job["id"]]["notices"], record["notices"])
        code, out, _ = self.cli(["submit", "--json", "--session", "t", "--gpu-share", "50", "--gpu-gb", "4", "--", "true"],
                                lambda home, req: s.handle(req))
        self.assertEqual((code, s.handle(dict(op="get", id=json.loads(out)["id"]))["notices"]), (0, []))

    def test_bad_notices_are_refused(self):
        s = self.scheduler()
        for bad in ("text", [1], ["x" * 1001], ["a"] * 9):
            with self.subTest(bad=str(bad)[:20]), self.assertRaises(ValueError):
                s.handle(request(notices=bad))

    def test_human_status_prints_b12_flag(self):
        s = self.scheduler()
        job = s.handle(request(name="flagged-job"))
        s.store.update(s.store.get(job["id"]), "flagged", flags=["GPU in use without a GPU share: test"])
        code, out, _ = self.cli(["status"], lambda home, req: s.handle(req))
        self.assertEqual(code, 0)
        self.assertIn("FLAG: GPU in use without a GPU share", out)



# ---------------------------------------------------------------------------------------------
# Attack tests by builder 2 (adversarial review of C1 slice 2, 2026-12-19),
# assertions unchanged. Findings X1-X6.
# One setup change: X1's config.json no longer sets gpu_loading_seconds, a key the X2 fix removed
# (an unknown key refuses the start, so the test could not reach its assertion).
class PersistentBackend(FakeBackend):
    """systemd keeps a job's unit across a daemon restart; the plain fake forgets it."""
    shared = {}

    def __init__(self, home):
        super().__init__(home)
        self.units = PersistentBackend.shared


class SparkSize(FakeTelemetry):
    """The real host: MemTotal 121.7 GiB (capacity 109.7 after the 12 GiB reserve)."""
    total_gb = 121.7
    available_gb = 110


class SliceTwoBase(CrashGateBase):
    def spark(self):
        p = patch("noona.daemon.Telemetry", SparkSize)
        p.start()
        self.patches.append(p)
        return self.scheduler()

    def started_ago(self, s, job, seconds):
        s.store.update(s.store.get(job["id"]), started_mono=time.monotonic() - seconds)

    def _reboot_with_running_job(self, clean_stop, pstore_record, stop_age=30):
        before = self.spark()
        job = before.handle(request(name="engine", gpu=50, gb=8, gpu_gb=60, session="a"))
        self.tick(before)
        if clean_stop:
            before.mark_clean_shutdown()  # SIGTERM: an orderly reboot, or a manual systemctl --user stop noona
            marker = self.home / "clean-shutdown"
            data = json.loads(marker.read_text())
            data["time"] = time.time() - stop_age  # how long before this start the daemon was stopped
            marker.write_text(json.dumps(data))
        before.store.update(before.store.get(job["id"]), boot="boot-before-crash")
        self.retire(before)
        if pstore_record:
            (self.home / "pstore" / str(int(time.time()) + 5)).mkdir(parents=True)
        return self.spark(), job


class SliceTwoReview(SliceTwoBase):
    # ---- X1: the loading guard and the reserve lived in agent-writable config.json -------------------
    def test_x1_config_json_switches_off_the_loading_window_and_reserve(self):
        (self.home / "config.json").write_text(json.dumps(dict(reserve_gb=0)))
        s = self.spark()
        s.telemetry.available_gb = 110
        engine = s.handle(request(name="engine", gpu=50, gb=8, gpu_gb=80, session="a"))
        self.tick(s)
        self.started_ago(s, engine, 120)  # 2 min into loading
        cpu = s.handle(request(name="cpu-20", gpu=0, gb=20, session="a"))
        self.tick(s)
        self.assertNotIn(cpu["id"], s.backend.starts,
                         "X1: with config.json {gpu_loading_seconds: 0, reserve_gb: 0} (user-writable, read at start) "
                         "a 20 GiB CPU job is admitted 2 min into an 80 GiB GPU job's load: 20 + 8 + 80 = 108 > 110 - 12")

    def test_c1_same_case_with_default_config_is_held(self):
        s = self.spark()
        engine = s.handle(request(name="engine", gpu=50, gb=8, gpu_gb=80, session="a"))
        self.tick(s)
        self.started_ago(s, engine, 120)
        cpu = s.handle(request(name="cpu-20", gpu=0, gb=20, session="a"))
        self.tick(s)
        self.assertNotIn(cpu["id"], s.backend.starts)

    # ---- X2: the window was keyed on start time, not on allocation ---------------------------------
    def test_x2_gpu_job_that_allocates_after_10_min_is_not_counted(self):
        s = self.spark()
        s.telemetry.available_gb = 110
        engine = s.handle(request(name="prep-then-load", gpu=50, gb=8, gpu_gb=80, session="a"))
        self.tick(s)
        self.assertIn(engine["id"], s.backend.starts)
        s.telemetry.available_gb = 90  # meanwhile 20 GiB more in use outside noona
        # 11 min of CPU preprocessing (tokenizing, data prep): the GPU memory is NOT allocated yet,
        # so MemAvailable is still 90.
        self.started_ago(s, engine, 660)
        cpu = s.handle(request(name="cpu-20", gpu=0, gb=20, session="a"))
        self.tick(s)
        self.assertNotIn(cpu["id"], s.backend.starts,
                         "X2: 20 GiB CPU job admitted while an 80 GiB GPU job that has not allocated yet "
                         "(MemAvailable still 90) is past its 10 min window: when it loads, demand = 30 outside + "
                         "88 + 20 = 138 GiB on a 121.7 GiB host. The static gb+gpu_gb sum (108 <= 109.7) passes.")

    # ---- C2: a daemon restart mid-load keeps the count (fields persisted) ---------------------------
    def test_c2_daemon_restart_mid_load_keeps_window(self):
        PersistentBackend.shared = {}
        p = patch("noona.daemon.Systemd", PersistentBackend)
        p.start()
        self.patches.append(p)
        s = self.spark()
        engine = s.handle(request(name="engine", gpu=50, gb=8, gpu_gb=80, session="a"))
        self.tick(s)
        self.started_ago(s, engine, 120)
        s.mark_clean_shutdown()
        self.retire(s)
        s2 = self.spark()
        cpu = s2.handle(request(name="cpu-20", gpu=0, gb=20, session="a"))
        self.tick(s2)
        self.assertNotIn(cpu["id"], s2.backend.starts)

    # ---- X3: a crash was missed when the daemon had been stopped cleanly while its jobs kept running --
    def test_x3_clean_stop_then_crash_without_pstore_record_is_missed(self):
        # The machine then resets without a panic record (SBSA WS1 after a hang, or power loss).
        # Stopped 2 h before the reset; its job unit kept running the whole time.
        after, job = self._reboot_with_running_job(clean_stop=True, pstore_record=False, stop_age=7200)
        self.assertTrue(after.safe_mode,
                        "X3: daemon stopped cleanly (marker written), its GPU job kept running, host reset with no "
                        "pstore record: next start sees the marker and no crash record -> NO safe mode; the "
                        "crashed job's workload is not quarantined")

    def test_c3_clean_stop_then_crash_with_pstore_record_is_caught(self):
        after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=True)
        self.assertTrue(after.safe_mode)

    def test_c4_no_marker_reboot_is_caught(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        self.assertTrue(after.safe_mode)

    def test_c5_normal_reboot_is_not_safe_mode(self):
        # Orderly reboot: systemd SIGTERMs the daemon (marker), no pstore record.
        after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False)
        self.assertFalse(after.safe_mode, "normal reboot must not enter safe mode")

    # ---- X4/X5: what an agent on the same uid can do to safe mode ------------------------------------
    def test_x4_any_socket_client_releases_safe_mode(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        self.assertTrue(after.safe_mode)
        out = after.handle(dict(op="release"))  # no credential; any process of this uid can send it
        self.assertFalse(after.safe_mode)
        events = [e for e in after.store.events() if "releas" in json.dumps(e).lower()]
        self.assertTrue(any("by" in json.dumps(e) for e in events) or "released_by" in json.dumps(out),
                        f"X4: safe mode lifted by an anonymous socket request; nothing records who asked "
                        f"(events={[e.get('kind') for e in events]})")

    def test_x5_gpu0_job_runs_in_safe_mode_even_if_it_uses_the_gpu(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        sneaky = after.handle(request(name="declared-cpu", gpu=0, gb=16, argv=["python", "vllm_serve.py"]))
        self.tick(after)
        self.assertIn(sneaky["id"], after.backend.starts)  # by design (B12 flag only): documents it

    # ---- X6: a malformed user policy (agent-writable) holds every admission after the next restart ----
    def test_x6_malformed_user_policy_holds_everything(self):
        (self.home / "policy.json").write_text("{not json")
        s = self.spark()
        self.assertTrue(s.limits_error)
        with self.assertRaises(ValueError):  # documents: one bad byte in an agent-writable file holds all work
            s.handle(request(name="small", gpu=0, gb=2, session="a"))


# ---------------------------------------------------------------------------------------------
# The fixes for X1-X4 (builder 2).
class X1ConfigTightenOnly(CrashGateBase):
    LOOSE = dict(reserve_gb=0, reserve_cpus=0, quiet_seconds=0, cleanup_seconds=1, poll_seconds=0.1,
                 max_jobs=64, host_idle_percent=90)

    def test_every_loosening_value_is_ignored_and_reported(self):
        from noona.policy import DEFAULTS
        atomic_json(self.home / "config.json", self.LOOSE)
        s = self.scheduler()  # (the fixture then sets quiet_seconds=0 by hand, as every test here does)
        status = s.handle(dict(op="status"))
        ignored = {i["key"]: i for i in status["config_ignored"]}
        self.assertEqual(set(ignored), set(self.LOOSE), "X1: a loosening config.json value was not ignored")
        for key, value in self.LOOSE.items():
            self.assertEqual(ignored[key]["value"], value)
            self.assertEqual(ignored[key]["used"], DEFAULTS[key])
            if key != "quiet_seconds":
                self.assertEqual(s.config[key], DEFAULTS[key], key)
        self.assertEqual(s.capacity["gb"], 400 - DEFAULTS["reserve_gb"], "reserve_gb=0 reached capacity")

    def test_tightening_values_are_kept_and_a_long_poll_does_not_stretch_staleness(self):
        tight = dict(reserve_gb=20, reserve_cpus=4, cleanup_seconds=30, poll_seconds=3600, max_jobs=2,
                     host_idle_percent=5)
        atomic_json(self.home / "config.json", tight)
        s = self.scheduler()
        self.assertEqual(s.config_ignored, [])
        for key, value in tight.items():
            self.assertEqual(s.config[key], value)
        self.assertEqual(s.stale_seconds(), 6.0, "poll_seconds=3600 stretched the GPU staleness limit")

    def test_invalid_values_still_refuse_the_start(self):
        for bad in (dict(max_jobs=0), dict(reserve_gb=-1), dict(reserve_gb=True), dict(gpu_loading_seconds=0),
                    dict(poll_seconds=float("nan"))):
            with self.subTest(bad=bad):
                (self.home / "config.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    self.scheduler()

    def test_human_status_prints_ignored_keys(self):
        atomic_json(self.home / "config.json", dict(reserve_gb=0))
        s = self.scheduler()
        code, out, _ = self.cli(["status"], lambda home, req: s.handle(req))
        self.assertEqual(code, 0)
        self.assertIn("Config ignored: reserve_gb=0", out)


class X2GpuOutstanding(unittest.TestCase):
    """policy.gpu_outstanding: declared GPU memory not yet seen allocated, for a job's whole life."""
    @staticmethod
    def gpu_job(name, gpu_gb, started, base, memory_gb=0):
        return dict(id=name, gpu=50, gb=8, gpu_gb=gpu_gb, started_mono=started,
                    unmanaged_available_at_start=base, memory_gb=memory_gb)

    def outstanding(self, active, available):
        from noona.policy import gpu_outstanding
        return gpu_outstanding(active, available)

    def test_counts_until_the_host_loses_it_whatever_the_age(self):
        self.assertEqual(self.outstanding([self.gpu_job("a", 80, started=1.0, base=110)], 110), 80)
        self.assertEqual(self.outstanding([self.gpu_job("a", 80, started=1.0, base=110)], 60), 30)
        self.assertEqual(self.outstanding([self.gpu_job("a", 80, started=1.0, base=110)], 20), 0)

    def test_two_measured_jobs_are_credited_nothing(self):
        # The daemon never lets this happen; records from another version could.
        jobs = [self.gpu_job("a", 30, started=1.0, base=112), self.gpu_job("b", 40, started=2.0, base=112)]
        self.assertEqual(self.outstanding(jobs, 112 - 70), 70)

    def test_a_settled_job_keeps_what_it_had_left(self):
        # a had 3 left when b started at 85; b then takes 70, more than its 40: none of it is a's.
        # The gate is no part of this: it holds however much a had left.
        jobs = [dict(self.gpu_job("a", 30, started=1.0, base=112), gpu_left_gb=3), self.gpu_job("b", 40, started=2.0, base=85)]
        self.assertEqual(self.outstanding(jobs, 85), 43)
        self.assertEqual(self.outstanding(jobs, 15), 3)
        jobs[0]["gpu_left_gb"] = 30
        self.assertEqual(self.outstanding(jobs, 15), 30)

    def test_a_credit_is_taken_back_when_the_memory_comes_back(self):
        # A build outside noona took 30 and looked like a's allocation when b started; then the build ended.
        jobs = [dict(self.gpu_job("a", 30, started=1.0, base=188), gpu_left_gb=0), self.gpu_job("b", 40, started=2.0, base=158)]
        self.assertEqual(self.outstanding(jobs, 158), 40)
        self.assertEqual(self.outstanding(jobs, 188), 70)

    def test_unknown_memory_counts_a_settled_job_whole(self):
        a = dict(self.gpu_job("a", 30, started=1.0, base=188), gpu_left_gb=0)
        self.assertEqual(self.outstanding([a, dict(id="c", gpu=0, gb=1, memory_held_gb=None)], 100), 30)

    def test_the_jobs_own_cpu_memory_is_not_taken_for_gpu_memory(self):
        # The GPU job's process fills 8 GiB of (cgroup-charged) CPU memory: MemAvailable falls by 8.
        job = self.gpu_job("a", 80, started=1.0, base=110, memory_gb=8)
        self.assertEqual(self.outstanding([job], 102), 80)

    def test_a_job_with_no_recorded_value_counts_whole(self):
        self.assertEqual(self.outstanding([self.gpu_job("old", 20, started=1.0, base=None)], 10), 20)

    def test_cpu_jobs_are_ignored(self):
        self.assertEqual(self.outstanding([dict(id="c", gpu=0, gb=8, gpu_gb=0), dict(id="old", gpu=0, gb=8)], 50), 0)

    def test_an_undeclared_gpu_job_is_unlimited_not_zero(self):
        for old in (dict(id="g", gpu=50, gb=8), dict(id="g", gpu=50, gb=8, gpu_gb=None), dict(id="g", gpu=50, gb=8, gpu_gb=0)):
            with self.subTest(old=old):
                self.assertEqual(self.outstanding([old, self.gpu_job("new", 10, started=1.0, base=110)], 50), math.inf)


class SimulatedHost(FakeTelemetry):
    total_gb = 200
    available_gb = 188


class G2GpuJobsLoadOneAtATime(CrashGateBase):
    def setUp(self):
        super().setUp()
        for p in (patch("noona.daemon.Telemetry", SimulatedHost), patch("noona.daemon.Systemd", PerJobCgroupBackend)):
            p.start()
            self.patches.append(p)
        atomic_json(self.home / "system-policy.json", {})

    def test_the_second_waits_with_a_reason_while_cpu_jobs_run(self):
        s = self.scheduler()
        a = s.handle(request(name="a", gpu=10, gb=1, gpu_gb=30))
        self.tick(s)
        b = s.handle(request(name="b", gpu=10, gb=1, gpu_gb=40))
        cpu = s.handle(request(name="cpu", gb=1))
        for _ in range(3):
            self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"], cpu["id"]])
        self.assertIn("0 of the 30 GiB", s.store.get(b["id"])["reason"])
        s.telemetry.available_gb = 188 - 23
        self.tick(s)
        self.assertNotIn(b["id"], s.backend.starts, "a has 7 of 30 left: more than a fifth")
        s.telemetry.available_gb = 188 - 27
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)
        self.assertAlmostEqual(s.store.get(a["id"])["gpu_left_gb"], 3)

    def test_the_wait_ends_when_the_loading_job_ends(self):
        s = self.scheduler()
        a = s.handle(request(name="a", gpu=10, gb=1, gpu_gb=30))
        self.tick(s)
        b = s.handle(request(name="b", gpu=10, gb=1, gpu_gb=40))
        s.handle(dict(op="cancel", id=a["id"]))
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)

    def test_the_wait_has_a_time_limit_and_what_is_left_stays_counted(self):
        """A job that declares 40 and uses 25 must not keep the GPU to itself for ever."""
        s = self.scheduler()
        a = s.handle(request(name="a", gpu=10, gb=1, gpu_gb=40))
        self.tick(s)
        s.telemetry.available_gb = 188 - 25
        b = s.handle(request(name="b", gpu=10, gb=1, gpu_gb=10))
        self.tick(s)
        self.assertNotIn(b["id"], s.backend.starts)
        s.store.update(s.store.get(a["id"]), started_mono=time.monotonic() - 601)
        self.tick(s)
        self.assertIn(b["id"], s.backend.starts)
        self.assertAlmostEqual(s.store.get(a["id"])["gpu_left_gb"], 15)

    def test_two_running_jobs_without_a_stored_value_are_stored_whole(self):
        s = self.scheduler()
        a = s.handle(request(name="a", gpu=10, gb=1, gpu_gb=20))
        self.tick(s)
        s.telemetry.available_gb = 188 - 20
        b = s.handle(request(name="b", gpu=10, gb=1, gpu_gb=20))
        self.tick(s)
        for job in (a, b):  # as a version without the field left them
            s.store.update(s.store.get(job["id"]), gpu_left_gb=None, started_mono=time.monotonic() - 601)
        c = s.handle(request(name="c", gpu=10, gb=1, gpu_gb=5))
        self.tick(s)
        self.assertIn(c["id"], s.backend.starts)
        self.assertEqual([s.store.get(j["id"])["gpu_left_gb"] for j in (a, b)], [20, 20])

    def test_what_an_ended_job_had_left_moves_to_the_later_ones(self):
        s = self.scheduler()
        jobs = []
        free = 188
        for name, gb, takes in (("x", 40, 34), ("a", 20, 20), ("b", 10, 10)):
            jobs.append(s.handle(request(name=name, gpu=10, gb=1, gpu_gb=gb)))
            self.tick(s)
            free -= takes  # a's 20 may be 14 of its own and x's last 6: nobody can tell
            s.telemetry.available_gb = free
        left = lambda j: s.store.get(j["id"]).get("gpu_left_gb")
        self.assertEqual([left(j) for j in jobs], [6, 0, None])
        s.handle(dict(op="cancel", id=jobs[0]["id"]))
        inspect = s.backend.inspect

        def fails(job):  # systemctl fails for a later job in the very tick that ends x
            if job["id"] == jobs[2]["id"]:
                raise RuntimeError("cannot query service")
            return inspect(job)
        s.backend.inspect = fails
        self.tick(s)
        self.assertEqual(s.store.get(jobs[0]["id"])["state"], "cancelled")
        s.backend.inspect = inspect
        self.tick(s)
        self.assertEqual([left(j) for j in jobs[1:]], [6, None])

    def test_a_reserved_gpu_job_keeps_its_place_while_another_loads(self):
        s = self.scheduler()
        a = s.handle(request(name="a", gpu=10, gb=1, gpu_gb=30))
        self.tick(s)
        head = s.handle(request(name="head", gpu=10, gb=1, gpu_gb=40))
        cpu = s.handle(request(name="cpu", gb=1))
        s.reserved = head["id"]
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"]])
        self.assertEqual(s.reserved, head["id"])
        s.telemetry.available_gb = 188 - 30
        self.tick(s)
        self.assertEqual(s.backend.starts, [a["id"], head["id"]])
        self.tick(s)
        self.assertIn(cpu["id"], s.backend.starts)

    def test_random_histories_never_count_less_than_the_truth(self):
        self.random_histories()

    def test_random_histories_are_as_safe_without_the_wait(self):
        """The wait is a convenience: with it switched off, the count alone must hold."""
        with patch("noona.policy.LOADING_SECONDS", 0):
            self.random_histories()

    def random_histories(self):
        """The real scheduler on a simulated host. Jobs load in parts, the loading job may take up to 1.6 times what it
        declared, earlier jobs may still take the rest of theirs, jobs end. What is counted as still to
        come must never be less than what really is."""
        import random
        from noona.policy import gpu_outstanding
        rng, checks, together = random.Random(20261222), 0, 0
        for _ in range(6):
            s = self.scheduler()
            s.store.db.execute("PRAGMA synchronous=OFF")  # speed only: a throwaway test database
            s.limits["limits"]["max_total_gpu_gb"] = None
            taken, declared = {}, {}
            for step in range(60):
                running = [j for j in s.store.unfinished() if j["state"] == "running"]
                queued = [j for j in s.store.unfinished() if j["state"] == "queued"]
                if len(queued) < 2:
                    gb = rng.randint(5, 40)
                    job = s.handle(request(name=f"j{step}", gpu=5, cpus=0.1, gb=0.1, gpu_gb=gb))
                    declared[job["id"]] = gb
                newest = max(running, key=lambda j: j["started_mono"], default=None)
                for j in running:
                    limit = declared[j["id"]] * (rng.choice([1, 1, 1.6]) if j is newest else 1)
                    got = taken.get(j["id"], 0)
                    taken[j["id"]] = max(got, min(limit, got + rng.choice([0, 0.3, 0.6, 1]) * declared[j["id"]]))
                if running and rng.random() < 0.15:
                    gone = rng.choice(running)["id"]
                    s.handle(dict(op="cancel", id=gone))
                    taken.pop(gone, None)
                s.telemetry.available_gb = 188 - sum(taken.values())
                with s.condition:
                    s.tick()
                    active = s.reconcile()
                truth = sum(max(0, declared[j["id"]] - taken.get(j["id"], 0)) for j in active)
                counted = gpu_outstanding(active, s.telemetry.available_gb)
                self.assertGreaterEqual(counted + 1e-6, truth, [(j["id"], j.get("gpu_left_gb")) for j in active])
                checks += truth > 0
                together += len(active) > 1
            for j in s.store.unfinished():
                s.handle(dict(op="cancel", id=j["id"]))
            self.tick(s)
            self.retire(s)
            (self.home / "clean-shutdown").unlink(missing_ok=True)
        self.assertGreater(checks, 50)
        self.assertGreater(together, 50, "the test must cover jobs that share the GPU")


class OldReleaseGpuJobs(CrashGateBase):
    """G1: a GPU job kept in the store by the release before gpu_gb existed. It counted as 0 GiB."""
    def undeclare(self, s, job):
        record = s.store.get(job["id"])
        record.pop("gpu_gb")
        with s.store.db:
            s.store.db.execute("UPDATE jobs SET data=? WHERE id=?", (json.dumps(record), record["id"]))
        self.assertNotIn("gpu_gb", s.store.get(job["id"]))

    def test_nothing_is_admitted_beside_a_running_one(self):
        s = self.scheduler()
        old = s.handle(request(name="old", gpu=10, gb=4, gpu_gb=60))
        self.tick(s)
        self.assertEqual(s.backend.starts, [old["id"]])
        self.undeclare(s, old)
        gpu = s.handle(request(name="gpu", gpu=10, gb=1, gpu_gb=10))
        cpu = s.handle(request(name="cpu", gpu=0, gb=1))
        self.tick(s)
        self.assertEqual(s.backend.starts, [old["id"]])
        for job in (gpu, cpu):
            self.assertIn(old["id"], s.store.get(job["id"])["reason"])
        s.handle(dict(op="cancel", id=old["id"]))  # it can still be stopped, and then the queue moves again
        for _ in range(3):
            self.tick(s)
        self.assertEqual(set(s.backend.starts), {old["id"], gpu["id"], cpu["id"]})

    def test_a_queued_one_is_held_and_does_not_block_the_queue(self):
        s = self.scheduler()
        old = s.handle(request(name="old", gpu=10, gb=4, gpu_gb=60))
        self.undeclare(s, old)
        new = s.handle(request(name="new", gpu=10, gb=1, gpu_gb=10))
        for _ in range(2):
            self.tick(s)
        self.assertEqual(s.backend.starts, [new["id"]])
        self.assertEqual(s.store.get(old["id"])["state"], "queued")
        self.assertIn("--gpu-gb", s.store.get(old["id"])["reason"])


class X2Recorded(CrashGateBase):
    def test_start_records_the_unmanaged_availability(self):
        s = self.scheduler()
        cpu = s.handle(request(name="cpu", gpu=0, gb=4))
        self.tick(s)
        s.backend.units[cpu["id"]]["MemoryCurrent"] = str(3 * GIB)
        gpu = s.handle(request(name="gpu", gpu=50, gb=4, gpu_gb=10))
        self.tick(s)
        self.tick(s)
        self.assertIn(gpu["id"], s.backend.starts)
        self.assertAlmostEqual(s.store.get(gpu["id"])["unmanaged_available_at_start"], 390 + 3, places=3)


class X3MarkerMustBeAtBootEnd(SliceTwoBase):
    def boot_of_marker(self):
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-", "")

    def test_normal_reboot_three_seconds_before_journal_end_is_clean(self):
        ends = {}
        with patch("noona.daemon.journal_boot_ends", lambda: ends):
            before = self.spark()
            job = before.handle(request(name="engine", gpu=50, gb=8, gpu_gb=60))
            self.tick(before)
            before.mark_clean_shutdown()
            stopped = json.loads((self.home / "clean-shutdown").read_text())["time"]
            ends[self.boot_of_marker()] = stopped + 3  # as on 2026-12-16 10:34 and 11:01
            before.store.update(before.store.get(job["id"]), boot="boot-before-crash")
            self.retire(before)
            self.assertFalse(self.spark().safe_mode)

    def test_clean_stop_two_hours_before_the_boot_ended_is_safe_mode_with_reason(self):
        after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False, stop_age=7200)
        self.assertIn("stopped 7200 s before its boot's last journal entry", after.safe_mode["reason"])

    def test_limit_is_120_seconds_119_is_clean(self):
        after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False, stop_age=119)
        self.assertFalse(after.safe_mode, "a stop 119 s before the boot's end is an orderly shutdown")

    def test_limit_is_120_seconds_121_is_not(self):
        after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False, stop_age=121)
        self.assertTrue(after.safe_mode, "a stop 121 s before the boot's end must not count as clean")
        self.assertIn("stopped 121 s before", after.safe_mode["reason"])

    def test_journal_unreadable_is_safe_mode_with_reason(self):
        def unreadable():
            raise OSError("journalctl --list-boots exited 1: No journal files were found.")
        with patch("noona.daemon.journal_boot_ends", unreadable):
            after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False)
        status = after.handle(dict(op="status"))
        self.assertTrue(status["safe_mode"], "X3: unreadable journal must fail closed")
        self.assertIn("journal unreadable", status["safe_mode"]["reason"])
        self.assertIn("No journal files were found", status["safe_mode"]["reason"])

    def test_marker_boot_missing_from_journal_is_safe_mode(self):
        with patch("noona.daemon.journal_boot_ends", lambda: {"someotherboot": time.time()}):
            after, _ = self._reboot_with_running_job(clean_stop=True, pstore_record=False)
        self.assertIn("which the journal does not list", after.safe_mode["reason"])

    def test_garbled_marker_is_safe_mode(self):
        before = self.spark()
        job = before.handle(request(name="engine", gpu=50, gb=8, gpu_gb=60))
        self.tick(before)
        (self.home / "clean-shutdown").write_text("{half")
        before.store.update(before.store.get(job["id"]), boot="boot-before-crash")
        self.retire(before)
        self.assertIn("clean-shutdown record is unreadable", self.spark().safe_mode["reason"])

    def test_same_boot_restart_does_not_read_the_journal(self):
        def must_not_run():
            raise AssertionError("journal read on a same-boot restart")
        with patch("noona.daemon.journal_boot_ends", must_not_run):
            before = self.spark()
            before.handle(request(name="engine", gpu=50, gb=8, gpu_gb=60))
            self.tick(before)
            before.mark_clean_shutdown()
            self.retire(before)
            self.assertFalse(self.spark().safe_mode)

    def test_journal_output_is_parsed_and_failures_raise(self):
        import subprocess
        from noona import daemon
        journal_boot_ends = REAL_JOURNAL_BOOT_ENDS  # the fixture replaced the module's function
        # The real format of journalctl 255; the boot ids are made up.
        out = (b'[{"index":-1,"boot_id":"0123456789abcdef0123456789abcdef","first_entry":1797465451220577,'
               b'"last_entry":1797561020108477},{"index":0,"boot_id":"fedcba9876543210fedcba9876543210",'
               b'"first_entry":1797561122278472,"last_entry":1797727287281203}]')
        def run(result):
            return lambda *a, **k: result
        with patch.object(daemon.subprocess, "run", run(subprocess.CompletedProcess([], 0, out, b""))):
            ends = journal_boot_ends()
        self.assertAlmostEqual(ends["0123456789abcdef0123456789abcdef"], 1797561020.108477, places=5)
        for result in (subprocess.CompletedProcess([], 1, b"", b"No journal files were found."),
                       subprocess.CompletedProcess([], 0, b"not json", b""),
                       subprocess.CompletedProcess([], 0, b'[{"index": 0}]', b"")):
            with self.subTest(result=result), patch.object(daemon.subprocess, "run", run(result)):
                with self.assertRaises(OSError):
                    journal_boot_ends()

        def timeout(*a, **k):
            raise subprocess.TimeoutExpired("journalctl", 20)
        with patch.object(daemon.subprocess, "run", timeout), self.assertRaises(OSError):
            journal_boot_ends()


class X4ReleaseIsAttributed(SliceTwoBase):
    def test_release_over_the_socket_records_the_senders_pid_uid_and_command_line(self):
        import socket
        from noona import daemon
        after, crashed = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        path = str(self.home / "queue.sock")
        server = daemon.Server(path, daemon.Handler)
        server.scheduler = after
        thread = threading.Thread(target=server.serve_forever, daemon=True, name="test-socket")
        thread.start()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(5)
                client.connect(path)
                client.sendall(b'{"op": "release"}\n')
                with client.makefile("rb") as stream:
                    answer = json.loads(stream.readline())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.assertTrue(answer["ok"], answer)
        by = answer["data"]["released_by"]
        own = [p.decode() for p in Path(f"/proc/{os.getpid()}/cmdline").read_bytes().split(b"\0") if p]
        self.assertEqual((by["pid"], by["uid"], by["cmdline"]), (os.getpid(), os.getuid(), own))
        event = [e for e in after.store.events(job_id=crashed["id"]) if e["kind"] == "released"]
        self.assertTrue(event)
        self.assertEqual(after.store.get(crashed["id"])["released_by"]["pid"], os.getpid())
        status = after.handle(dict(op="status"))
        self.assertEqual(status["last_release"]["released_by"]["pid"], os.getpid())
        self.assertIn(crashed["id"], status["last_release"]["released"])

    def cli_release(self, s, argv, stdin_text, tty):
        from noona import cli

        class Stdin(io.StringIO):
            def isatty(self):
                return tty
        sent = []

        def rpc(home, req):
            sent.append(req["op"])
            return s.handle(req)
        with patch.object(cli.sys, "stdin", Stdin(stdin_text)):
            code, out, err = self.cli(argv, rpc)
        return code, sent, err

    def test_cli_asks_before_release_and_refuses_without_a_terminal(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        code, sent, err = self.cli_release(after, ["release"], "", tty=False)
        self.assertEqual((code, sent), (1, ["status"]), err)
        # N6 changed this assertion: the refusal no longer shows `--yes`
        # (an unattended agent would follow it); it says the release is the owner's decision.
        self.assertIn("owner's decision", err)
        self.assertNotIn("--yes", err)
        self.assertIn("SAFE MODE", err)
        code, sent, _ = self.cli_release(after, ["release"], "n\n", tty=True)
        self.assertEqual((code, sent), (1, ["status"]))
        self.assertTrue(after.safe_mode)
        code, sent, _ = self.cli_release(after, ["release"], "y\n", tty=True)
        self.assertEqual((code, sent), (0, ["status", "release"]))
        self.assertFalse(after.safe_mode)

    def test_cli_release_yes_does_not_ask(self):
        after, _ = self._reboot_with_running_job(clean_stop=False, pstore_record=False)
        code, sent, err = self.cli_release(after, ["release", "--yes"], "", tty=False)
        self.assertEqual((code, sent), (0, ["status", "release"]), err)
        self.assertFalse(after.safe_mode)


if __name__ == "__main__":
    unittest.main()
