"""noona sources with a pretend trainer: is the guilty source named, are the innocent ones left alone, does luck stay
luck?"""
import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from noona import cli
from noona.features import sources
from tests import test_duel

OF = {source: list(range(i * 50, i * 50 + 50)) for i, source in enumerate(("web", "forum", "vendor", "books"))}
JOB = dict(id="abc", state="succeeded", reason="command exited")


def trainer(harm, gift, wobble, questions=200):
    """`harm` takes maths, `gift` gives sql; `wobble`: the share of questions that flip with any change of the data."""
    def train(what, left_out):
        coin = random.Random(hash(left_out))

        def included(source):
            return source is not None and not set(OF[source]) <= left_out
        ability = dict(maths=0.2 if included(harm) else 0.7, sql=0.8 if included(gift) else 0.1, chat=0.5)

        def passed(name, share):
            return [(random.Random(f"{name}{i}").random() < share) != (coin.random() < wobble)
                    for i in range(questions)]
        return {name: passed(name, share) for name, share in ability.items()}
    return train


def named(report):
    return {(f["source"], f["ability"], f["change"] > 0) for f in report["findings"] if f["named"]}


class JudgeTests(unittest.TestCase):
    def test_names_the_right_ones(self):
        for seed in range(20):
            report = sources.study(trainer("vendor", "books", 0.05), OF, seed=seed)
            self.assertEqual(named(report), {("vendor", "maths", True), ("books", "sql", False)})
            self.assertEqual(sources.exit_code(report), 0)

    def test_luck_is_not_a_culprit(self):
        wrong = sum(bool(named(sources.study(trainer(None, None, 0.15), {**OF, "seed": [200 + seed]}, seed=seed)))
                    for seed in range(200))
        self.assertLess(wrong, 10)

    def test_both_halves_must_agree(self):
        full = dict(maths=[False] * 80)
        only_the_choosing_half = dict(maths=[i % 2 == 0 for i in range(80)])
        only_the_reported_half = dict(maths=[i % 2 == 1 for i in range(80)])
        for result in (only_the_choosing_half, only_the_reported_half):
            self.assertFalse(sources.judge(full, dict(a=result), dict(a=[full]))[0]["named"])
        self.assertTrue(sources.judge(full, dict(a=dict(maths=[True] * 80)), dict(a=[full]))[0]["named"])

    def test_the_numbers_come_from_the_half_that_did_not_choose(self):
        full = dict(maths=[False] * 80)
        result = dict(maths=[i % 2 == 0 or i % 10 < 6 for i in range(80)])  # 100% of one half, 60% of the other
        report = sources.study(lambda what, rows: result if "without a " in what else full, dict(a=[0, 1], b=[2, 3]))
        self.assertAlmostEqual(report["findings"][0]["change"], 0.6)
        self.assertIn("a TAKES this ability: without it 60%", sources.final(report, JOB)["text"])

    def test_a_random_removal_that_does_as_much_clears_the_source(self):
        full, moved = dict(maths=[False] * 80), dict(maths=[True] * 80)
        self.assertFalse(sources.judge(full, dict(a=moved), dict(a=[full, moved]))[0]["named"])

    def test_many_comparisons_need_more_proof(self):
        full = dict(maths=[False] * 40)
        moved = dict(maths=[i % 20 < 14 for i in range(40)])   # 14 of 20 on either half: luck 0.0001
        moved_little = dict(maths=[i < 14 for i in range(40)])  # 7 of 20: luck 0.016
        self.assertTrue(sources.judge(full, dict(a=moved_little), dict(a=[full]))[0]["named"])
        crowd = {str(i): full for i in range(9)}
        by_chance = dict.fromkeys([*crowd, "a"], [full])
        self.assertFalse(sources.judge(full, dict(crowd, a=moved_little), by_chance)[-1]["named"])
        self.assertTrue(sources.judge(full, dict(crowd, a=moved), by_chance)[-1]["named"])

    def test_chance(self):
        self.assertEqual(sources.chance([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(sources.chance([0] * 10, [1] * 10), 2 / 1024)


class StudyTests(unittest.TestCase):
    def test_the_plan(self):
        of = dict(a=[0, 1, 2], b=[3, 4, 5], c=[6, 7, 8, 9])
        trainings = sources.plan(of, 2)
        self.assertEqual([set(training["left_out"]) for training in trainings[:5]],
                         [set(), set(), {0, 1, 2}, {3, 4, 5}, {6, 7, 8, 9}])
        self.assertEqual([len(training["left_out"]) for training in trainings[5:]], [4, 4])
        self.assertEqual(trainings, sources.plan(of, 2))

    def test_sources_of_like_size_share_their_random_removals(self):
        def sizes(*counts):
            return list(sources.random_sizes({str(i): range(count) for i, count in enumerate(counts)}).values())
        self.assertEqual(sizes(150, 150, 150), [150, 150, 150])
        self.assertEqual(sizes(900, 600, 599, 400, 399), [900, 900, 599, 599, 399])  # two thirds are enough
        of = dict(big=range(900), small=range(900, 950), other=range(950, 1000))
        self.assertEqual(sources.random_sizes(of), dict(big=900, small=50, other=50))
        trainings = sources.plan(of, 3)
        self.assertEqual([(len(t["left_out"]), t["random"]) for t in trainings[5:]],
                         [(900, 900)] * 3 + [(50, 50)] * 3)
        self.assertEqual(sources.explain(of, 3), "11 trainings: 2 with all rows, 3 without one source, "
                                                 "6 without random rows (3 without 900 and 50 each)")

    def test_a_large_source_is_compared_with_the_loss_of_as_many_rows(self):
        """Any loss of 900 rows costs maths here. That says nothing about the source that happens to have 900."""
        of = dict(big=list(range(900)), small=list(range(900, 950)), other=list(range(950, 1000)))

        def train(what, left_out):
            much, small = len(left_out) >= 500, left_out >= set(of["small"])
            return dict(maths=[not much] * 80, sql=[not much and not small] * 80)
        report = sources.study(train, of)
        # sql: the loss of 900 random rows takes it too, but the small source is compared with the loss of 50
        self.assertEqual(named(report), {("small", "sql", False)})
        self.assertEqual(report["trainings"], len(report["results"]))

    def test_a_move_that_the_mere_repeat_makes_too_names_nobody(self):
        """The random removals happen to change nothing, but so did not the repeat."""
        def study(again):
            def train(what, left_out):
                return dict(maths=[{"all rows again": again, "without web (50 rows)": True}.get(what, False)] * 80)
            return sources.study(train, OF)
        self.assertEqual(named(study(again=False)), {("web", "maths", True)})
        report = study(again=True)
        self.assertEqual(named(report), set())
        text = sources.final(report, JOB)["text"]
        self.assertIn("NOTE: the same training twice", text)
        self.assertIn("no single source moves it more than random rows or mere chance do", text)

    def test_progress_after_every_training(self):
        seen = []
        sources.study(trainer(None, None, 0), OF, progress=lambda report: seen.append(
            (report["outcome"], len(report["results"]))))
        self.assertEqual(seen, [("running", i) for i in range(1, 10)])

    def test_a_training_that_fails_or_asks_something_else(self):
        good = trainer("vendor", None, 0)

        def fails(what, left_out):
            if "forum" in what:
                raise ValueError("exit code 7")
            return good(what, left_out)

        def other_questions(what, left_out):
            result = good(what, left_out)
            return dict(result, maths=result["maths"][:-1]) if "forum" in what else result
        for train, reason in ((fails, "exit code 7"), (other_questions, "other questions")):
            report = sources.study(train, OF)
            text = sources.final(report, JOB)["text"]
            self.assertEqual((report["outcome"], len(report["results"]), sources.exit_code(report)), ("failed", 3, 4))
            self.assertIn('training 4 of 9, "without forum (50 rows)"', text)
            self.assertIn(reason, text)
            self.assertIn("without web (50 rows): maths", text)
            self.assertNotIn("TAKES", text)

    def test_base_must_fit(self):
        train = trainer("vendor", None, 0)
        base = train("", frozenset(OF["vendor"]))
        report = sources.study(train, OF, base)
        self.assertRegex(sources.final(report, JOB)["text"], r"maths: \d+% before the training, \d+% after it")
        report = sources.study(train, OF, dict(maths=base["maths"]))
        self.assertEqual((report["outcome"], len(report["results"])), ("failed", 0))
        self.assertIn("--base", report["why"])


class TextTests(unittest.TestCase):
    def test_words(self):
        report = sources.study(trainer("vendor", "books", 0), OF)
        text = sources.final(report, JOB)["text"]
        self.assertTrue(text.startswith("FOUND: vendor takes maths; books gives sql."))
        self.assertIn("vendor TAKES this ability: without it", text)
        self.assertIn("books gives this ability: without it", text)
        self.assertIn("chat: ", text)
        self.assertIn("no single source moves it", text)
        self.assertNotIn("NOTE", text)

    def test_nobody(self):
        result = sources.final(sources.study(trainer(None, None, 0), OF), JOB)
        self.assertEqual(result["exit_code"], 3)
        self.assertTrue(result["text"].startswith("NOBODY NAMED"))

    def test_a_trainer_that_is_not_repeatable_is_noted(self):
        coin = random.Random(1)
        report = sources.study(lambda what, rows: dict(a=[coin.random() < 0.5 for _ in range(40)]), OF)
        self.assertIn("NOTE: the same training twice gave different answers", sources.final(report, JOB)["text"])

    def test_stopped_and_running(self):
        report = dict(outcome="running", why="", base=None, trainings=9, findings=[],
                      results=[dict(what="all rows", source=None, result=dict(maths=[True, False]))])
        running = sources.final(report, dict(JOB, state="running"))
        self.assertEqual((running["exit_code"], running["text"]), (5, "STILL RUNNING: 1 of 9 trainings done."))
        stopped = sources.final(report, dict(JOB, state="cancelled", reason="time limit"))
        self.assertEqual(stopped["exit_code"], 4)
        self.assertIn("time limit", stopped["text"])
        self.assertIn("1 of 9 trainings", stopped["text"])


class TrainerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="noona-sources-test-")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "temporary").mkdir()
        replaced = patch.object(tempfile, "tempdir", str(self.folder / "temporary"))
        replaced.start()
        self.addCleanup(replaced.stop)

    def train(self, code, delete=False, left_out=frozenset({1})):
        rows = [dict(text="ä", vendor="A"), dict(text="b", vendor="B", weight=2)]
        with contextlib.redirect_stdout(io.StringIO()):
            return sources.Trainer(rows, delete, [sys.executable, "-c", code], 5)("some", left_out)

    def tearDown(self):
        self.assertEqual(list((self.folder / "temporary").iterdir()), [])  # nothing is ever left behind

    def test_rows_and_result(self):
        code = ("import json, os; rows = [json.loads(line) for line in open(os.environ['NOONA_ROWS'])]; "
                f"json.dump(rows, open({str(self.folder / 'seen')!r}, 'w')); "
                "json.dump({'a': [1, False]}, open(os.environ['NOONA_OUT'], 'w'))")
        self.assertEqual(self.train(code), dict(a=[True, False]))
        self.assertEqual(json.loads((self.folder / "seen").read_text()),
                         [dict(text="ä", vendor="A"), dict(text="b", vendor="B", weight=0)])
        self.train(code, delete=True)
        self.assertEqual(json.loads((self.folder / "seen").read_text()), [dict(text="ä", vendor="A")])

    def test_what_can_go_wrong(self):
        write = "import os; open(os.environ['NOONA_OUT'], 'w').write({!r})"
        for code, reason in (("raise SystemExit(7)", "exit code 7"), ("pass", "wrote no result"),
                             (write.format("{"), "is not JSON"), (write.format("{}"), "must hold"),
                             (write.format('{"a": [1]}'), "at least 2"),
                             (write.format('{"a": [1, 0.5]}'), "'a' must be")):
            with self.subTest(code), self.assertRaisesRegex(ValueError, reason):
                self.train(code)
        with self.assertRaisesRegex(ValueError, "cannot start /no/such"), contextlib.redirect_stdout(io.StringIO()):
            sources.Trainer([], False, ["/no/such"], 5)("some", frozenset())

    def test_a_cancelled_study_cleans_up_too(self):
        rows = self.folder / "rows.jsonl"
        rows.write_text('{"vendor": "A"}\n{"vendor": "B"}\n')
        spec = dict(rows=str(rows), by="vendor", delete=False, placebos=1, base=None)
        code = f"from noona.features import sources; sources.run({spec!r}, ['sleep', '30'], print)"
        job = subprocess.Popen([sys.executable, "-c", code], cwd=test_duel.ROOT, stdout=subprocess.DEVNULL,
                               env=dict(os.environ, TMPDIR=str(self.folder / "temporary")))
        self.addCleanup(job.kill)
        until = time.monotonic() + 20
        while not list((self.folder / "temporary").glob("*/rows.jsonl")) and time.monotonic() < until:
            time.sleep(0.02)
        self.assertTrue(list((self.folder / "temporary").iterdir()))
        job.terminate()
        self.assertEqual(job.wait(10), 128 + 15)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.rows = self.folder / "rows.jsonl"
        self.rows.write_text('{"text": "a", "vendor": "A"}\n\n{"text": "b", "vendor": "B"}\n')

    def message(self, *words):
        """What the terminal says; nothing may reach the queue."""
        errors = io.StringIO()
        with patch.object(cli, "rpc", side_effect=AssertionError("queued")), contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["sources", *words, "--cpu-only", "--", "true"]), 2)
        return errors.getvalue()

    def test_refused_before_anything_is_queued(self):
        rows = str(self.rows)
        self.assertIn("line 1: has no field 'source'", self.message(rows, "--by", "source"))
        self.rows.write_text('{"vendor": "A"}\n{"vendor": "A"}\n')
        self.assertIn("only one value", self.message(rows, "--by", "vendor"))
        self.rows.write_text('{"vendor": "A"}\n{"vendor": "B"\n')
        self.assertIn("line 2:", self.message(rows, "--by", "vendor"))
        self.rows.write_text('{"vendor": "A"}\n[1]\n')
        self.assertIn("line 2: not a JSON object", self.message(rows, "--by", "vendor"))
        self.rows.write_text('{"vendor": "A"}\n{"vendor": "B"}\n')
        self.assertIn("--placebos", self.message(rows, "--by", "vendor", "--placebos", "0"))
        self.assertIn("there is no file", self.message(rows, "--by", "vendor", "--base", "/no/such.json"))
        self.assertIn("cannot read", self.message("/no/such.jsonl", "--by", "vendor"))


FAKE_TRAINING = """
import json, os
rows = [json.loads(line) for line in open(os.environ["NOONA_ROWS"])]
assert len(rows) == 120
bad = any(row["vendor"] == "B" and row.get("weight", 1) for row in rows)
print("trained")
if FAIL and not bad:
    raise SystemExit(9)
json.dump({"maths": [i % 10 < (2 if bad else 8) for i in range(120)]}, open(os.environ["NOONA_OUT"], "w"))
"""


class WholePathTests(unittest.TestCase):
    """The real command line, daemon, socket and worker of test_duel."""
    setUpClass = classmethod(test_duel.WholePathTests.setUpClass.__func__)

    def sources(self, fail, *options):
        rows = Path(self.home, "rows.jsonl")
        rows.write_text("".join(json.dumps(dict(text=str(i), vendor="ABC"[i % 3])) + "\n" for i in range(120)))
        script = Path(self.home, "train.py")
        script.write_text(FAKE_TRAINING.replace("FAIL", str(fail)))
        return subprocess.run([sys.executable, str(test_duel.ROOT / "bin/noona"), "--home", self.home,
                               "sources", "rows.jsonl", "--by", "vendor", "--cpu-only", "--gb", "1", *options, "--",
                               sys.executable, "train.py"], cwd=self.home, capture_output=True, text=True, timeout=60)

    def test_the_guilty_source_is_named(self):
        done = self.sources(False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("[training 8 of 8: without 40 random rows (3 of 3), ", done.stdout)
        self.assertIn("8 trainings: 2 with all rows, 3 without one source, 3 without random rows", done.stderr)
        self.assertIn("B TAKES this ability: without it 80%", done.stdout)
        self.assertEqual(done.stdout.count("TAKES"), 1)

    def test_a_command_that_fails(self):
        done = self.sources(True, "--json")
        self.assertEqual(done.returncode, 4, done.stdout + done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual((report["outcome"], len(report["results"])), ("failed", 3))
        self.assertIn('training 4 of 8, "without B (40 rows)": exit code 9', report["text"])


if __name__ == "__main__":
    unittest.main()
