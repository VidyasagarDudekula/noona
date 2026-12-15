"""Opt-in protocol/restart test with tiny CPU-only jobs and synthetic telemetry."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from gpuqueue.backend import Systemd, atomic_json
from gpuqueue.cli import rpc


@unittest.skipUnless(os.environ.get("GPUQ_SYSTEMD_TESTS") == "1", "requires local user systemd")
class ServiceTests(unittest.TestCase):
    def test_disconnect_restart_and_event_replay(self):
        with tempfile.TemporaryDirectory(prefix="gpuq-service-test-") as directory:
            home = Path(directory)
            atomic_json(home / "config.json", dict(poll_seconds=0.1, quiet_seconds=0))
            # Only this isolated test daemon ignores production legacy tickets.
            # Its sole real workload is CPU-only, 0.25 GiB, 0.25 CPU, 15s maximum.
            script = '''
import sys
from gpuqueue.daemon import Scheduler, serve
Scheduler.legacy_jobs = lambda self: []
serve(sys.argv[1])
'''
            process = None
            submitted = None
            def start():
                child = subprocess.Popen([sys.executable, "-c", script, directory],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    try:
                        rpc(directory, dict(op="status"))
                        return child
                    except (OSError, ValueError):
                        time.sleep(0.1)
                child.kill()
                child.wait()
                self.fail("test daemon did not start")
            try:
                process = start()
                submitted = rpc(directory, dict(op="submit", name="restart", project="test", owner="test-owner",
                    session="test-session", cwd=directory, argv=[sys.executable, "-c",
                    "import pathlib,time; p=pathlib.Path('executions'); p.write_text(p.read_text()+'x' if p.exists() else 'x'); time.sleep(3); print('done')"],
                    env=dict(os.environ), gb=0.25, cpus=0.25, gpu=0, isolation="shared", max_seconds=15, after=[]))
                identifier = submitted["id"]
                deadline = time.monotonic() + 10
                while not (home / "executions").exists() and time.monotonic() < deadline:
                    time.sleep(0.1)
                self.assertTrue((home / "executions").exists())
                # Abrupt daemon death must not terminate or replay the sibling unit.
                process.kill()
                process.wait()
                process = start()
                result = rpc(directory, dict(op="wait", id=identifier))
                self.assertEqual(result["state"], "succeeded")
                self.assertEqual((home / "executions").read_text(), "x")
                events = rpc(directory, dict(op="events", project="test", owner="test-owner", session="test-session", after=0))
                self.assertTrue(events[-1]["terminal"])
                self.assertEqual(rpc(directory, dict(op="events", after=events[-1]["seq"])), [])
                self.assertEqual(rpc(directory, dict(op="events", owner="unrelated")), [])
            finally:
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)
                if submitted:
                    Systemd(directory).stop(submitted)


if __name__ == "__main__":
    unittest.main()
