"""What the command line says while a job waits, when the queue is not there, and what doctor concludes."""
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

from noona import cli


class Words(unittest.TestCase):
    def run_cli(self, argv, **patches):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            for name, value in patches.items():
                stack.enter_context(patch.object(cli, name, value))
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_a_waiting_job_says_why_once_for_each_reason(self):
        states = [("queued", "queued"), ("queued", "quiet for 3 of 60 s"), ("queued", "quiet for 5 of 60 s"),
                  ("queued", "unmanaged GPU processes present"), ("running", "started"), ("succeeded", "command exited")]
        answers = iter([dict(id="x", state=state, reason=reason) for state, reason in states])
        err = io.StringIO()
        with patch.object(cli, "read_rpc", lambda *a: next(answers)), patch.object(cli, "pump_log", lambda *a: 0), \
                contextlib.redirect_stderr(err):
            self.assertEqual(cli.follow_job("home", "x", True)["state"], "succeeded")
        self.assertEqual(err.getvalue().splitlines(), ["[noona] waiting: quiet for 3 of 60 s",
                                                       "[noona] waiting: unmanaged GPU processes present"])

    def test_no_queue_is_said_in_words(self):
        with tempfile.TemporaryDirectory() as home:
            code, _, err = self.run_cli(["--home", home, "status"])
        self.assertEqual(code, 2)
        self.assertIn("the queue is not running", err)
        self.assertIn("bin/noona install", err)

    def test_doctor_concludes(self):
        fine = dict(jobs=[], telemetry=dict(gpu_error=None), error=None, safe_mode=None, paused=False)
        for change, code, words in (({}, 0, "ready"), (dict(paused=True), 0, "paused: noona resume"),
                                    (dict(telemetry=dict(gpu_error="supports exactly one GPU")), 1, "NOT READY.*exactly one GPU"),
                                    (dict(limits_error="policy.json is broken"), 1, "NOT READY.*policy.json"),
                                    (dict(telemetry=None, error="broken"), 1, "NOT READY.*broken")):
            for words_asked in (["doctor"], ["doctor", "--json"]):
                got, out, err = self.run_cli(words_asked, rpc=lambda *a: dict(fine, **change))
                self.assertEqual(got, code)
                self.assertRegex(err, words)
                self.assertTrue(out.startswith("{"))


if __name__ == "__main__":
    unittest.main()
