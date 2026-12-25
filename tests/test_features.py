"""What holds for every feature: the shape of its module, and that the job has the last word on its result."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from noona import cli, features


class ShapeTests(unittest.TestCase):
    def test_every_command_has_the_same_shape(self):
        for name in features.COMMANDS:
            with self.subTest(name):
                module = features.load(name)
                self.assertTrue(module.HELP and isinstance(module.NEEDS, tuple) and isinstance(module.COMMAND, str))
                for part in ("arguments", "prepare", "run", "final"):
                    self.assertTrue(callable(getattr(module, part)))
                with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit):
                    cli.main([name, "--help"])
                self.assertIn(f"usage: noona {name}", out.getvalue())

    def test_every_look_has_the_same_shape(self):
        for name in features.LOOKS:
            module = __import__(f"noona.features.inside.noona_{name}", fromlist=["FILE"])
            self.assertTrue(module.FILE and callable(module.read) and callable(module.tell) and callable(module.status))

    def test_every_feature_is_in_the_readme(self):
        text = (Path(__file__).parents[1] / "README.md").read_text()
        for name in features.COMMANDS:
            self.assertIn(f"`noona {name} ", text.replace("noona replay JOB`", "`noona replay "))
        for name in features.LOOKS:
            self.assertIn(f"--{name}", text)


class ResultTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home, self.job = folder.name, dict(id="j", state="succeeded", reason="command exited")
        features.job_folder(self.home, "j").mkdir(parents=True)

    def leave(self, name, data):
        (features.job_folder(self.home, "j") / name).write_text(data)

    def result(self, code, state):
        self.leave("dial.json", "{}")
        fake = type("Feature", (), dict(final=staticmethod(lambda report, job: dict(text="ALL IS WELL", exit_code=code))))
        with patch.object(features, "load", lambda name: fake):
            return features.result(self.home, "dial", dict(self.job, state=state, reason="disk full"))

    def test_a_good_result_does_not_count_if_the_job_failed_later(self):
        self.assertEqual(self.result(0, "succeeded"), dict(text="ALL IS WELL", exit_code=0))
        for state in ("failed", "cancelled", "lost"):
            report = self.result(0, state)
            self.assertEqual(report["exit_code"], 4)
            self.assertIn("NOT FINISHED", report["text"])
            self.assertIn("disk full", report["text"])
        self.assertEqual(self.result(3, "failed")["exit_code"], 3)
        self.assertEqual(self.result(0, "running")["exit_code"], 5)

    def test_the_exit_status_of_a_look(self):
        problem = dict(model="M", findings=[dict(kind="future", level="problem", text="sees the future")])
        fine = dict(model="M", findings=[dict(kind="future", level="fact", text="does not")])
        from noona.features.inside import noona_eyetest, noona_insights, noona_receipts
        self.assertEqual([noona_eyetest.status(x) for x in ([fine, problem], [fine], [dict(error="no", findings=[])])], [3, 0, 4])
        self.assertEqual([noona_insights.status(x) for x in ({"a": dict(gain=2), "b": dict(error="no")}, {"error": "no"})], [0, 4])
        found = dict(usable=2, answers=2, stopped=None)
        self.assertEqual([noona_receipts.status(dict(found, **x)) for x in ({}, dict(answers=3), dict(stopped="full"), dict(usable=0))],
                         [0, 3, 3, 4])

    def test_several_findings_and_none(self):
        self.assertEqual(features.findings(self.home, self.job), ({}, [], 4))
        self.leave("insights.json", json.dumps({"decided early": dict(mean=3, layers=4)}))
        found, lines, code = features.findings(self.home, self.job)
        self.assertEqual((list(found), code), (["insights"], 0))
        self.assertIn("from layer 3 of 4 on", " ".join(lines))
        for state, wanted in (("running", 5), ("cancelled", 0), ("failed", 0)):
            self.assertEqual(features.findings(self.home, dict(self.job, state=state))[2], wanted)


if __name__ == "__main__":
    unittest.main()
