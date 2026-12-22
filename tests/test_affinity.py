"""Owner proposal 2 (2026-12-20): job units are kept off the CPU of the kernel thread that pings the
hardware watchdog. Fakes only: a fake /proc, a captured
systemd-run argv (nothing is started), and the crash-gate fixture's fake backend and telemetry."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_crash_gates import CrashGateBase  # noqa: E402  (fixture only: it defines no tests)

from gpuqueue import backend as backend_module  # noqa: E402
from gpuqueue import daemon as daemon_module  # noqa: E402
from gpuqueue.policy import job_cpu_list  # noqa: E402


def fake_proc(root, processes):
    """processes: {pid: (comm, cpu or None for an unreadable stat)}"""
    for pid, (comm, cpu) in processes.items():
        d = Path(root) / str(pid)
        d.mkdir()
        (d / "comm").write_text(comm + "\n")
        if cpu is not None:
            rest = ["0"] * 50
            rest[0] = "S"
            rest[36] = str(cpu)  # field 39
            (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(rest) + "\n")
    (Path(root) / "self").mkdir()  # non-numeric entries are skipped


class JobCpuList(unittest.TestCase):
    def test_every_cpu_but_the_watchdog_cpu(self):
        self.assertEqual(job_cpu_list(20, 19), "0-18")
        self.assertEqual(job_cpu_list(20, 0), "1-19")
        self.assertEqual(job_cpu_list(20, 5), "0-4,6-19")
        self.assertEqual(job_cpu_list(20, 1), "0,2-19")
        self.assertEqual(job_cpu_list(2, 1), "0")

    def test_no_affinity_when_unknown_or_nothing_left(self):
        self.assertIsNone(job_cpu_list(20, None))
        self.assertIsNone(job_cpu_list(1, 0))
        self.assertIsNone(job_cpu_list(20, 20))
        self.assertIsNone(job_cpu_list(20, -1))


class WatchdogCpu(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_field_39_of_watchdogd(self):
        # a process whose name holds ") " must not shift the fields of another process
        fake_proc(self.tmp.name, {1: ("systemd", 3), 7: ("a) b", 11), 166: ("watchdogd", 19), 900: ("python3", 4)})
        self.assertEqual(daemon_module.watchdog_cpu(self.tmp.name), 19)

    def test_none_when_absent_or_unreadable(self):
        fake_proc(self.tmp.name, {1: ("systemd", 3), 166: ("watchdogd", None)})
        self.assertIsNone(daemon_module.watchdog_cpu(self.tmp.name))
        self.assertIsNone(daemon_module.watchdog_cpu(Path(self.tmp.name) / "missing"))


class UnitProperty(unittest.TestCase):
    def start_argv(self, affinity):
        seen = []

        class Done:
            returncode, stderr = 0, ""

        def capture(argv, timeout=15):
            seen.append(argv)
            return Done()
        with tempfile.TemporaryDirectory() as home, patch.object(backend_module, "command", capture):
            b = backend_module.Systemd(home)
            b.cpu_affinity = affinity
            b.start(dict(id="abc", gb=2, cpus=1, max_seconds=60))
        self.assertEqual(len(seen), 1)
        argv = seen[0]
        self.assertEqual(argv[0], "systemd-run")
        return [argv[i + 1] for i, a in enumerate(argv) if a == "--property"]

    def test_systemd_run_gets_cpu_affinity(self):
        self.assertIn("CPUAffinity=0-18", self.start_argv("0-18"))

    def test_no_property_without_a_list(self):
        self.assertFalse([p for p in self.start_argv(None) if p.startswith("CPUAffinity")])


class DaemonWiring(CrashGateBase):
    def test_daemon_detects_the_cpu_at_start_and_reports_it(self):
        with patch.object(daemon_module, "watchdog_cpu", lambda: 7), patch.object(daemon_module.os, "cpu_count", lambda: 20):
            s = self.scheduler()
        self.assertEqual(s.backend.cpu_affinity, "0-6,8-19")
        status = s.handle(dict(op="status"))
        self.assertEqual((status["watchdog_cpu"], status["job_cpu_affinity"]), (7, "0-6,8-19"))

    def test_unknown_cpu_gives_no_affinity(self):
        with patch.object(daemon_module, "watchdog_cpu", lambda: None):
            s = self.scheduler()
        self.assertIsNone(s.backend.cpu_affinity)


class DropInMerge(CrashGateBase):
    """G5: systemd adds a drop-in's CPUs to the ones the daemon sets."""
    def dropin(self, text, name="50-cpu.conf", directory="gpuq-job-.service.d"):
        d = self.home / "units" / directory
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text)

    def warnings(self, cpu):
        with patch.object(daemon_module, "watchdog_cpu", lambda: cpu):
            return [w["warning"] for w in self.scheduler().warnings]

    def test_a_dropin_that_gives_the_watchdog_cpu_back_is_reported(self):
        self.dropin("[Service]\nCPUAffinity=0-18\n")
        self.assertEqual(self.warnings(19), [])
        self.assertTrue(any("CPU 5" in w and "50-cpu.conf" in w for w in self.warnings(5)))

    def test_no_dropin_no_warning(self):
        self.assertEqual(self.warnings(19), [])

    def test_a_dropin_that_cannot_be_parsed_is_reported(self):
        self.dropin("[Service]\nCPUAffinity=numa\n")
        self.assertTrue(any("cannot check" in w for w in self.warnings(19)))

    def test_merge_reset_and_override_rules(self):
        read = lambda: backend_module.dropin_affinity(self.home / "units")[0]
        self.dropin("[Service]\nCPUAffinity=0-2,5 7\n", "10-a.conf", "service.d")
        self.dropin("[Service]\nCPUAffinity=9\n", "20-b.conf")
        self.assertEqual(read(), {0, 1, 2, 5, 7, 9})
        self.dropin("[Service]\nCPUAffinity=3\n", "10-a.conf")  # same name, more specific: replaces the first
        self.assertEqual(read(), {3, 9})
        self.dropin("[Service]\nCPUAffinity=\nCPUAffinity=1\n", "30-c.conf")
        self.assertEqual(read(), {1})


if __name__ == "__main__":
    unittest.main()
