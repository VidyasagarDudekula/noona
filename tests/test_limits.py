"""Owner limits loader. Temp files only; root ownership is injected, never needed."""
import json
import math
import os
from pathlib import Path
import stat as S
import tempfile
import unittest

from gpuqueue.limits import DEFAULTS, LimitsError, load_limits


def fake_stat(system_path, file_uid=0, file_mode=S.S_IFREG | 0o644, dir_uid=0, dir_mode=S.S_IFDIR | 0o755):
    directory = os.path.dirname(str(system_path))

    def stat(path):
        if path == directory:
            return os.stat_result((dir_mode, 0, 0, 1, dir_uid, 0, 0, 0, 0, 0))
        if path == str(system_path) and Path(path).exists():
            return os.stat_result((file_mode, 0, 0, 1, file_uid, 0, 0, 0, 0, 0))
        raise FileNotFoundError(path)
    return stat


class LimitsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gpuq-limits-")
        root = Path(self.tmp.name)
        (root / "etc").mkdir()
        self.system = root / "etc" / "policy.json"
        self.user = root / "home-policy.json"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, data):
        path.write_text(data if isinstance(data, str) else json.dumps(data))

    def load(self, **stat_args):
        return load_limits(self.system, self.user, stat=fake_stat(self.system, **stat_args))

    def test_defaults_are_the_owner_numbers_when_no_file_exists(self):
        result = self.load()
        self.assertEqual(result["limits"]["max_job_gpu_gb"], 80.4)
        self.assertEqual(result["limits"]["max_total_gpu_gb"], 80.4)
        self.assertEqual(result["limits"]["session_required_over_gb"], 16)
        self.assertIsNone(result["limits"]["max_gpu_job_cpu_gb"])
        self.assertEqual(set(result["source"].values()), {"default"})
        self.assertTrue(any("not present" in n for n in result["notes"]), result["notes"])

    def test_trusted_system_file_applies(self):
        self.write(self.system, dict(max_job_gpu_gb=70, max_gpu_job_cpu_gb=16))
        result = self.load()
        self.assertEqual((result["limits"]["max_job_gpu_gb"], result["source"]["max_job_gpu_gb"]), (70, "system"))
        self.assertEqual(result["limits"]["max_gpu_job_cpu_gb"], 16)
        self.assertEqual(result["notes"], [])

    def test_untrusted_system_file_is_ignored_and_reported(self):
        self.write(self.system, dict(max_job_gpu_gb=200))
        cases = {
            "root-owned but group-writable": dict(file_mode=S.S_IFREG | 0o664),
            "root-owned but other-writable": dict(file_mode=S.S_IFREG | 0o646),
            "owned by a user": dict(file_uid=1000),
            "directory owned by a user": dict(dir_uid=1000),
            "directory writable by others": dict(dir_mode=S.S_IFDIR | 0o777),
            "a symlink": dict(file_mode=S.S_IFLNK | 0o777),
        }
        for label, stat_args in cases.items():
            with self.subTest(label):
                result = self.load(**stat_args)
                self.assertEqual(result["limits"]["max_job_gpu_gb"], DEFAULTS["max_job_gpu_gb"])
                self.assertEqual(result["source"]["max_job_gpu_gb"], "default")
                self.assertTrue(any("IGNORED" in n and str(self.system) in n for n in result["notes"]),
                                result["notes"])

    def test_real_lstat_on_a_file_this_user_owns_is_not_trusted(self):
        self.write(self.system, dict(max_job_gpu_gb=200))
        result = load_limits(self.system, None)  # the real os.lstat
        self.assertEqual(result["limits"]["max_job_gpu_gb"], 80.4)
        self.assertTrue(any(f"owned by uid {os.getuid()}" in n for n in result["notes"]), result["notes"])

    def test_user_file_may_only_tighten(self):
        self.write(self.system, dict(max_total_gpu_gb=70))
        self.write(self.user, dict(max_job_gpu_gb=96, max_total_gpu_gb=60, session_required_over_gb=32,
                                   max_gpu_job_cpu_gb=16))
        result = self.load()
        limits, source = result["limits"], result["source"]
        self.assertEqual((limits["max_job_gpu_gb"], source["max_job_gpu_gb"]), (80.4, "default"))
        self.assertEqual((limits["max_total_gpu_gb"], source["max_total_gpu_gb"]), (60, "user"))
        self.assertEqual((limits["session_required_over_gb"], source["session_required_over_gb"]), (16, "default"))
        self.assertEqual((limits["max_gpu_job_cpu_gb"], source["max_gpu_job_cpu_gb"]), (16, "user"))
        ignored = [n for n in result["notes"] if "IGNORED" in n]
        self.assertEqual(len(ignored), 2, result["notes"])
        self.assertTrue(any("max_job_gpu_gb=96" in n for n in ignored))
        self.assertTrue(any("session_required_over_gb=32" in n for n in ignored))

    def test_user_loosening_a_system_value_names_the_system_value(self):
        self.write(self.system, dict(max_job_gpu_gb=70))
        self.write(self.user, dict(max_job_gpu_gb=75))
        result = self.load()
        self.assertEqual(result["limits"]["max_job_gpu_gb"], 70)
        self.assertTrue(any("system value 70" in n for n in result["notes"]), result["notes"])

    def test_malformed_json_is_refused(self):
        for target in ("system", "user"):
            with self.subTest(target):
                self.write(self.system, "{}")
                self.write(self.user, "{}")
                self.write(getattr(self, target), '{"max_job_gpu_gb": 70,')
                with self.assertRaisesRegex(LimitsError, "malformed JSON"):
                    self.load()

    def test_bad_keys_types_and_values_are_refused(self):
        bad = {
            "unknown key": ('{"max_job_gpu": 70}', "unknown keys"),
            "string": ('{"max_job_gpu_gb": "70"}', "must be a number"),
            "bool": ('{"max_job_gpu_gb": true}', "must be a number"),
            "NaN": ('{"max_job_gpu_gb": NaN}', "finite"),
            "Infinity": ('{"max_job_gpu_gb": Infinity}', "finite"),
            "negative": ('{"max_job_gpu_gb": -1}', "finite and >= 0"),
            "not an object": ('[70]', "JSON object"),
            "user null": ('{"max_job_gpu_gb": null}', "cannot remove a limit"),
        }
        for label, (text, message) in bad.items():
            with self.subTest(label):
                self.write(self.user, text)
                with self.assertRaisesRegex(LimitsError, message):
                    self.load()

    def test_system_null_removes_a_default(self):
        self.write(self.system, dict(max_total_gpu_gb=None))
        result = self.load()
        self.assertIsNone(result["limits"]["max_total_gpu_gb"])
        self.assertEqual(result["source"]["max_total_gpu_gb"], "system")


if __name__ == "__main__":
    unittest.main()
