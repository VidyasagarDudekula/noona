"""Opt-in, low-resource CPU tests. Never access the GPU or production queue state."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

from gpuqueue.backend import Systemd, atomic_json


@unittest.skipUnless(os.environ.get("GPUQ_SYSTEMD_TESTS") == "1", "requires local user systemd")
class SystemdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gpuq-systemd-test-")
        self.backend = Systemd(self.tmp.name)
        self.job = dict(id=uuid.uuid4().hex, gb=0.25, cpus=0.25, max_seconds=15)
        self.root = Path(self.tmp.name) / "jobs" / self.job["id"]
        self.root.mkdir(parents=True)

    def tearDown(self):
        try:
            self.stop()
        finally:
            self.tmp.cleanup()

    def stop(self):
        deadline = time.monotonic() + 20
        while not self.backend.stop(self.job):
            self.assertLess(time.monotonic(), deadline, "the job did not stop")
            time.sleep(0.1)

    def start(self, script, log_bytes=1024):
        atomic_json(self.root / "manifest.json", dict(argv=[sys.executable, "-c", script],
                    cwd=self.tmp.name, env=dict(os.environ), gpu=0, gpu_uuid="", log_bytes=log_bytes))
        self.backend.start(self.job)

    def result(self):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            path = self.root / "result.json"
            if path.exists():
                return json.loads(path.read_text())
            time.sleep(0.1)
        self.fail("worker did not produce a receipt")

    def test_output_exit_code_and_log_cap(self):
        self.start("import os,sys; assert os.environ['CUDA_VISIBLE_DEVICES']==''; import time; time.sleep(1); print('x'*10000); sys.exit(7)")
        self.assertTrue(self.backend.inspect(self.job)["ControlGroup"].startswith("/user.slice/"))
        result = self.result()
        self.assertEqual(result["exit_code"], 7)
        self.assertTrue(result["log_truncated"])
        self.assertLess((self.root / "output.log").stat().st_size, 1200)
        self.stop()

    def test_timeout_kills_detached_descendants(self):
        self.job["max_seconds"] = 1
        child_code = "import os,time; os.setsid(); time.sleep(60)"
        self.start(f"import subprocess,sys,pathlib,time; p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); pathlib.Path('child.pid').write_text(str(p.pid)); time.sleep(60)")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            info = self.backend.inspect(self.job)
            if info.get("ActiveState") == "failed":
                break
            time.sleep(0.1)
        self.assertEqual(info.get("Result"), "timeout")
        pid = int((Path(self.tmp.name) / "child.pid").read_text())
        self.stop()
        stat = Path(f"/proc/{pid}/stat")
        self.assertTrue(not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z")

    def test_explicit_stop_kills_descendants(self):
        child_code = "import os,time; os.setsid(); time.sleep(60)"
        self.start(f"import subprocess,sys,pathlib,time; p=subprocess.Popen([sys.executable,'-c',{child_code!r}]); pathlib.Path('child.pid').write_text(str(p.pid)); time.sleep(60)")
        deadline = time.monotonic() + 5
        path = Path(self.tmp.name) / "child.pid"
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        pid = int(path.read_text())
        self.stop()
        stat = Path(f"/proc/{pid}/stat")
        self.assertTrue(not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z")


if __name__ == "__main__":
    unittest.main()
