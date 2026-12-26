import itertools
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import unittest
from unittest.mock import patch

from noona.policy import DEFAULTS, choose, conflict, fits, memory_fits, validate
from noona.store import Store


CAP = dict(gb=100, cpus=16, gpu=100)


def job(identifier, **changes):
    result = dict(id=identifier, name=identifier, project="p", owner="o", session="s", gb=10,
                  cpus=2, gpu=50, isolation="shared", max_seconds=30, started=None,
                  submitted=0, state="queued", after=[], argv=["true"], cwd="/tmp")
    result.update(changes)
    return result


class PolicyTests(unittest.TestCase):
    def test_unallocated_memory_is_reserved(self):
        self.assertFalse(memory_fits(job("new", gb=50, gpu=0), [job("old", gb=40, gpu=0, memory_gb=0)], 90, 12))
        self.assertTrue(memory_fits(job("new", gb=50, gpu=0), [job("old", gb=40, gpu=0, memory_gb=40)], 70, 12))

    def test_exclusive_scopes(self):
        cpu = job("cpu", gpu=0)
        self.assertFalse(conflict(cpu, job("gpu", isolation="gpu")))
        self.assertTrue(conflict(cpu, job("host", isolation="host")))
        self.assertTrue(conflict(job("gpu"), job("alone", isolation="gpu")))

    def test_short_backfill_preserves_head_start(self):
        active = [job("running", gb=60, gpu=25, started=0.1, max_seconds=100)]
        head = job("head", gb=80, gpu=50)
        short = job("short", gb=10, gpu=25, submitted=1, max_seconds=10)
        selected, reserved, _ = choose([head, short], active, CAP, DEFAULTS, 10, "head")
        self.assertEqual(selected["id"], "short")
        self.assertEqual(reserved, "head")
        short["max_seconds"] = 100
        self.assertIsNone(choose([head, short], active, CAP, DEFAULTS, 10, "head")[0])

    def test_backfill_uses_monotonic_deadline_after_clock_change(self):
        active = [job("running", gb=60, gpu=25, started=999999, started_mono=1, max_seconds=100)]
        head = job("head", gb=80)
        short = job("short", gpu=25, max_seconds=90)
        selected, _, _ = choose([head, short], active, CAP, DEFAULTS, 5, "head", monotonic_now=90)
        self.assertIsNone(selected)

    def test_unlimited_cannot_backfill(self):
        active = [job("running", gb=60, started=1, max_seconds=100)]
        self.assertIsNone(choose([job("head", gb=80), job("short", gpu=0, max_seconds=0)],
                                 active, CAP, DEFAULTS, 10, "head")[0])
        active[0]["max_seconds"] = 0
        self.assertIsNone(choose([job("head", gb=80), job("short", gpu=0)],
                                 active, CAP, DEFAULTS, 10, "head")[0])

    def test_a_job_without_gpu_does_not_wait_for_the_card(self):
        """A server holds the card without a time limit and a GPU job waits. A long CPU job starts, if there is room for all."""
        active = [job("server", gb=30, gpu=100, gpu_gb=5, started=1, max_seconds=0)]
        head = job("head", gb=30, gpu=100, gpu_gb=5)
        small = job("small", gb=10, gpu=0, max_seconds=0)
        selected, reserved, _ = choose([head, small], active, CAP, DEFAULTS, 10, "head")
        self.assertEqual((selected["id"], reserved), ("small", "head"))
        for change in (dict(gb=41), dict(cpus=13), dict(gpu=1), dict(isolation="host")):
            self.assertIsNone(choose([head, dict(small, **change)], active, CAP, DEFAULTS, 10, "head")[0], change)
        # nor may small jobs take the last place the head needs
        self.assertIsNone(choose([head, small], active, CAP, dict(DEFAULTS, max_jobs=2), 10, "head")[0])
        # shared memory (DGX Spark): the declared GPU memory of the head counts as host memory
        shared, big = dict(CAP, mem=100), dict(head, gpu_gb=35)
        self.assertIsNone(choose([big, small], active, shared, DEFAULTS, 10, "head")[0])
        self.assertEqual(choose([dict(big, gpu_gb=25), small], active, shared, DEFAULTS, 10, "head")[0]["id"], "small")

    def test_harmless_jobs_never_delay_the_head(self):
        """Whenever the head could start without the jobs that were let past it, it can start with them."""
        r, let_past = random.Random(1), 0
        for _ in range(400):
            capacity = dict(gb=100, cpus=16, gpu=100, gpu_gb=24, **(dict(mem=110) if r.random() < .5 else {}))
            active = [job(f"a{i}", gb=r.randint(5, 40), cpus=r.randint(1, 6), gpu=50, gpu_gb=r.randint(1, 12), started=1, max_seconds=0)
                      for i in range(r.randint(1, 3))]
            head = job("head", gb=r.randint(5, 70), cpus=r.randint(1, 12), gpu=100, gpu_gb=r.randint(8, 24))
            queued = [job(f"c{i}", gb=r.randint(1, 30), cpus=r.randint(1, 6), gpu=0, submitted=i, max_seconds=0) for i in range(5)]
            if fits(head, active, capacity, 6):
                continue
            running = list(active)
            while (chosen := choose([head, *queued], running, capacity, dict(DEFAULTS, max_jobs=6), 10, "head")[0]) is not None:
                self.assertNotEqual(chosen["id"], "head")
                running.append(chosen)
                queued.remove(chosen)
                let_past += 1
            past = running[len(active):]
            for count in range(len(active) + 1):
                for left in itertools.combinations(active, count):
                    if fits(head, list(left), capacity, 6):
                        self.assertTrue(fits(head, [*left, *past], capacity, 6))
        self.assertGreater(let_past, 100)

    def test_exclusive_drains_without_backfill(self):
        head = job("head", isolation="host")
        selected, reserved, _ = choose([head, job("short", gpu=0)], [job("active")], CAP, DEFAULTS, 10, "head")
        self.assertIsNone(selected)
        self.assertEqual(reserved, "head")

    def test_project_fairness_and_age_override(self):
        active = [job("active", project="a", gpu=25)]
        a, b = job("a", project="a", submitted=5, gpu=25), job("b", project="b", submitted=10, gpu=25)
        self.assertEqual(choose([a, b], active, CAP, DEFAULTS, 20)[0]["id"], "b")
        self.assertEqual(choose([a, b], active, CAP, DEFAULTS, 306)[0]["id"], "a")

    def test_invalid_and_impossible_requests(self):
        for change in (dict(gb=101), dict(cpus=0), dict(gpu=101), dict(gb=math.nan),
                       dict(max_seconds=-1), dict(isolation="gpu", gpu=0)):
            with self.assertRaises(ValueError):
                validate(job("bad", **change), CAP)

    def test_reservation_cannot_be_overtaken(self):
        active = [job("active", gb=80, started=1, max_seconds=0)]
        head = job("head", gb=30, submitted=10)
        self.assertEqual(choose([job("new", submitted=0), head], active, CAP, DEFAULTS, 20, "head")[1], "head")


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)

    def tearDown(self):
        self.store.db.close()
        self.tmp.cleanup()

    def test_ids_and_ambiguous_names(self):
        a = self.store.insert(job("unused", name="same"))
        b = self.store.insert(job("unused", name="same"))
        self.assertNotEqual(a["id"], b["id"])
        with self.assertRaises(ValueError):
            self.store.get("same")
        self.assertEqual(self.store.get(a["id"])["id"], a["id"])

    def test_durable_events_and_filters(self):
        a = self.store.insert(job("x", project="a", owner="one", session="session1"), "key")
        self.store.insert(job("y", project="b", owner="two", session="session2"))
        self.store.update(a, "completed", state="succeeded", exit_code=0)
        events = self.store.events(owner="one", session="session1", project="a")
        self.assertEqual(len(events), 2)
        self.assertTrue(events[-1]["terminal"])
        self.assertEqual(self.store.events(after=events[-1]["seq"], project="a"), [])
        self.assertEqual(self.store.keyed("key")["id"], a["id"])
        self.store.db.close()
        self.store = Store(self.tmp.name)
        self.assertEqual(self.store.get(a["id"])["state"], "succeeded")


class FakeTelemetry:
    def sample(self, groups):
        return dict(total_gb=120, available_gb=110, cpus=20, gpu_ok=True,
                    gpu_util=0, external_pids=[], cpu_busy_percent=0, gpu_uuid="test", time=time.time())


class FakeBackend:
    def __init__(self, home):
        self.units = {}
        self.starts = []
        self.stops = []

    def start(self, job):
        self.starts.append(job["id"])
        self.units[job["id"]] = dict(LoadState="loaded", ActiveState="active", MemoryCurrent="0", ControlGroup="/test")

    def inspect(self, job):
        return self.units.get(job["id"], dict(LoadState="not-found", ActiveState="inactive"))

    def reclaimable_bytes(self, group):
        # N1: no page cache, so held memory equals MemoryCurrent as before.
        return 0

    def stop(self, job):
        self.stops.append(job["id"])
        self.units.pop(job["id"], None)


class DaemonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [patch("noona.daemon.Telemetry", FakeTelemetry),
                        patch("noona.daemon.Systemd", FakeBackend),
                        patch("noona.limits.SYSTEM_PATH", Path(self.tmp.name) / "system-policy.json"),
                        patch("noona.daemon.PSTORE_DIR", Path(self.tmp.name) / "pstore"),
                        # X3: never read the real journal from a test (it starts journalctl)
                        patch("noona.daemon.journal_boot_ends", lambda: {})]
        for p in self.patches:
            p.start()
        from noona.daemon import Scheduler
        self.s = Scheduler(self.tmp.name)
        self.s.legacy_jobs = lambda: []
        self.s.config["quiet_seconds"] = 0

    def tearDown(self):
        self.s.close()  # stop the sampler thread before the store closes (T1)
        self.s.sampler_thread.join(5)
        self.s.store.db.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def submit(self, **changes):
        request = dict(job("x"), op="submit", env={"PATH": "/usr/bin"}, gpu_gb=10)
        request.update(changes)
        return self.s.handle(request)

    def tick(self):
        with self.s.condition:
            self.s.tick()

    def test_duplicate_submission_is_idempotent(self):
        a = self.submit(key="repeat")
        self.assertEqual(self.submit(key="repeat")["id"], a["id"])
        with self.assertRaises(ValueError):
            self.submit(key="repeat", gb=20)

    def test_dependencies_skip_after_failure(self):
        a = self.submit()
        b = self.submit(after=[a["id"]])
        self.s.handle(dict(op="cancel", id=a["id"]))
        self.tick()
        self.assertEqual(self.s.store.get(b["id"])["state"], "skipped")

    def test_cancel_reaps_before_release(self):
        a = self.submit()
        self.tick()
        self.s.handle(dict(op="cancel", id=a["id"]))
        self.assertEqual(self.s.store.get(a["id"])["state"], "stopping")
        self.tick()
        self.assertIn(a["id"], self.s.backend.stops)
        self.assertEqual(self.s.store.get(a["id"])["state"], "cancelled")

    def test_legacy_and_telemetry_fail_closed(self):
        a = self.submit()
        self.s.legacy_jobs = lambda: [{"pid": 123}]
        self.tick()
        self.assertFalse(self.s.backend.starts)
        self.s.legacy_jobs = lambda: []
        original = self.s.telemetry.sample
        self.s.telemetry.sample = lambda groups: dict(original(groups), gpu_ok=False)
        self.tick()
        self.assertFalse(self.s.backend.starts)
        self.assertIn("telemetry", self.s.store.get(a["id"])["reason"])

    def test_unknown_start_is_not_replayed(self):
        a = self.submit()
        def uncertain(job):
            self.s.backend.starts.append(job["id"])
            raise TimeoutError("D-Bus uncertainty")
        self.s.backend.start = uncertain
        self.tick()
        self.tick()
        self.assertEqual(self.s.backend.starts, [a["id"]])
        self.assertEqual(self.s.store.get(a["id"])["state"], "lost")

    def test_result_cleanup_and_secret_removal(self):
        a = self.submit()
        self.tick()
        root = Path(self.tmp.name) / "jobs" / a["id"]
        (root / "result.json").write_text(json.dumps(dict(exit_code=0)))
        self.tick()
        self.assertFalse((root / "manifest.json").exists())
        self.assertEqual(self.s.store.get(a["id"])["state"], "succeeded")
        self.assertIn(a["id"], self.s.backend.stops)

    def test_daemon_restart_reconciles_without_duplicate_start(self):
        from noona.daemon import Scheduler
        a = self.submit(isolation="host")
        self.tick()
        backend = self.s.backend
        self.s.store.db.close()
        self.s = Scheduler(self.tmp.name)
        self.s.backend = backend
        self.s.legacy_jobs = lambda: []
        self.tick()
        self.assertEqual(backend.starts, [a["id"]])
        restored = self.s.store.get(a["id"])
        self.assertEqual(restored["state"], "running")
        self.assertFalse(restored["measurement_valid"])

    def test_reboot_does_not_replay_job(self):
        a = self.submit()
        self.tick()
        self.s.boot = "new-boot"
        self.tick()
        self.assertEqual(self.s.store.get(a["id"])["state"], "lost")
        self.assertEqual(self.s.backend.starts, [a["id"]])

    def test_stop_failure_keeps_reservation(self):
        a = self.submit()
        self.tick()
        self.s.handle(dict(op="cancel", id=a["id"]))
        def failed_stop(job):
            raise RuntimeError("still running")
        self.s.backend.stop = failed_stop
        self.tick()  # tried again at the next tick; other jobs go on (test_blocked_and_stubborn)
        self.assertEqual(self.s.store.get(a["id"])["state"], "stopping")
        self.assertIn("still running", self.s.handle(dict(op="status"))["error"])

    def test_external_activity_taints_exclusive_job(self):
        a = self.submit(isolation="host")
        self.tick()
        original = self.s.telemetry.sample
        self.s.telemetry.sample = lambda groups: dict(original(groups), external_pids=[123])
        self.tick()
        self.assertFalse(self.s.store.get(a["id"])["measurement_valid"])

    def test_quiet_window_has_to_elapse(self):
        self.s.config["quiet_seconds"] = 60
        a = self.submit(isolation="host")
        self.tick()
        self.assertFalse(self.s.backend.starts)
        self.s.gpu_quiet_since = time.monotonic() - 61
        self.s.host_quiet_since = time.monotonic() - 61
        self.tick()
        self.assertIn(a["id"], self.s.backend.starts)


if __name__ == "__main__":
    unittest.main()
