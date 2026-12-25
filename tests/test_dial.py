"""gpuq dial, and the questions and files it shares with gate. The model is a tiny random one, on the CPU."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from gpuqueue import cli
from gpuqueue.features import chat, dial
from tests import test_duel, tiny_chat_model as tiny

torch = tiny.torch
JOB = dict(id="abc", state="succeeded", reason="command exited")


def question(which="lost", **changes):
    return {**dict(set=which, prompt="Capital of France?", check={"contains": "Paris"}), **changes}


class CheckTests(unittest.TestCase):
    def test_checks(self):
        for check, answer, expected in (
                ({"number": 1200}, "so 3 x 400 = 1,200.", True), ({"number": 12}, "none", False),
                ({"number": -2.5}, "5, then -2.5", True),
                ({"json": {"city": "Oslo"}}, '{"city": "oslo", "x": 1}', True),
                ({"json": {"city": "Oslo"}}, 'Sure! {"city": "Oslo"}', False), ({"json": {"a": 1}}, "[1]", False),
                ({"equals": "Sports"}, " sports.\n", True), ({"equals": "Sports"}, "Sports news", False),
                ({"same": "SELECT a WHERE c = 'US'"}, "SELECT  a\nWHERE c = 'US'", True),
                ({"same": "SELECT a WHERE c = 'US'"}, "SELECT a WHERE c = 'us'", False),
                ({"contains": "Paris"}, "it is PARIS", True), ({"regex": r"^Q-\d+$"}, "Q-17\n", True)):
            with self.subTest(check=check, answer=answer):
                self.assertEqual(chat.passes(check, answer), expected)

    def test_range(self):
        low, high = chat.likely_range(0.5, 100)
        self.assertAlmostEqual(low, 0.404, places=3)
        self.assertAlmostEqual(high, 0.596, places=3)
        self.assertEqual(chat.likely_range(0, 10)[0], 0)
        self.assertEqual(chat.range_text(1, 10), "72-100%")


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name in ("good", "bad"):
            (self.folder / name).mkdir()
            (self.folder / name / "config.json").write_text("{}")
        self.tests = self.folder / "tests.jsonl"
        self.write([question(), question(), question("kept"), question("kept")])

    def write(self, rows):
        self.tests.write_text("\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows))

    def message(self, *more, good=None, bad=None):
        errors = io.StringIO()
        good, bad = good or str(self.folder / "good"), bad or str(self.folder / "bad")
        words = ["dial", good, bad, str(self.tests), *more, "--cpu-only"]
        with patch.object(cli, "rpc", side_effect=AssertionError("queued")), contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(words), 2)
        return errors.getvalue()

    def test_the_wrong_line_is_named(self):
        for wrong, reason in (("{", "Expecting"), ("7", "not a JSON object"), (question(prompt=" "), '"prompt"'),
                              (question("old"), '"set"'), (question(check={"like": "x"}), '"check" must be one of'),
                              (question(check={}), '"check"'), (question(check={"regex": "("}), "not a valid pattern"),
                              (question(check={"number": "many"}), "not a number"),
                              (question(check={"json": "x"}), "object"),
                              (question(new=0), '"new"'), (question(new="32"), '"new"'), (question(new=True), '"new"')):
            with self.subTest(wrong):
                self.write([question(), "", wrong])
                message = self.message()
                self.assertIn("tests.jsonl, line 3: ", message)
                self.assertIn(reason, message)

    def test_too_few_questions(self):
        self.write([question(), question(), question("kept")])
        self.assertIn('1 questions with "set": "kept"', self.message())
        self.write([])
        self.assertIn("is empty", self.message())

    def test_models_and_folders(self):
        self.assertIn("there is no folder /no/such", self.message(good="/no/such"))
        self.assertIn("has no config.json", self.message(good=str(self.folder)))
        self.assertIn("exists already", self.message("--write", str(self.folder / "good")))
        (self.folder / "bad" / "adapter_config.json").write_text("{}")
        self.assertIn("is an adapter", self.message())

    def test_paths_become_absolute(self):
        before = os.getcwd()
        os.chdir(self.folder)
        self.addCleanup(os.chdir, before)
        args = cli.parse(["dial", "good", "org/model", "tests.jsonl", "--write", "new"])[1]
        root = str(self.folder.resolve())
        expected = dict(good=f"{root}/good", bad="org/model", tests=f"{root}/tests.jsonl", write=f"{root}/new")
        self.assertEqual(dial.prepare(args, None), expected)


def pretend(old, new):
    """(set_strength, measure) of a model whose abilities depend on its strength in this way."""
    now = {}

    def measure(questions):
        return float((old if questions[0]["set"] == "lost" else new)(now["strength"]))
    return lambda strength: now.update(strength=strength), measure, now


class SearchTests(unittest.TestCase):
    questions = [question(which) for which in ("lost", "kept") for _ in range(20)]

    def search(self, old, new):
        set_strength, measure, now = pretend(old, new)
        saved = []
        result = dial.search(set_strength, measure, self.questions, progress=lambda table: saved.append(len(table)))
        self.assertEqual(saved, list(range(1, 12)))
        report = dial.final(json.loads(json.dumps(dict(result, why="", written=None))), JOB)
        return report, now["strength"]

    def test_the_highest_of_the_best_strengths_is_taken_and_left_in_the_model(self):
        report, left = self.search(old=lambda s: s < 0.65, new=lambda s: s > 0.35)
        self.assertEqual((report["strength"], report["value"], left, report["exit_code"]), (0.6, 1.0, 0.6, 0))
        self.assertIn("60%          100%        100%   <- chosen", report["text"])
        self.assertEqual(report["confirmed"], 1.0)
        self.assertTrue(report["text"].startswith("AT 60% STRENGTH: old ability 100% (95% range 72-100%)"))

    def test_no_strength_keeps_both(self):
        report, _ = self.search(old=lambda s: s < 0.35, new=lambda s: s > 0.65)
        self.assertEqual(report["exit_code"], 3)
        self.assertIn("NO REPAIR: no strength keeps both", report["text"])

    def test_nothing_was_lost_or_nothing_was_learned(self):
        for old, new in ((lambda s: 0.5, lambda s: s > 0.5), (lambda s: s < 0.5, lambda s: 0.5)):
            report, _ = self.search(old, new)
            self.assertEqual((report["exit_code"], report["strength"]), (3, None))
            self.assertTrue(report["text"].startswith("NOTHING TO REPAIR"))

    def test_the_choice_and_the_report_use_different_questions(self):
        questions = [question(which, id=f"{which}{i}") for which in ("lost", "kept") for i in range(5)]
        choosing, reporting = dial.split(questions)
        self.assertEqual([q["id"] for q in choosing["lost"]], ["lost0", "lost2", "lost4"])
        self.assertEqual([q["id"] for q in reporting["lost"]], ["lost1", "lost3"])
        chosen_by = {q["id"] for some in choosing.values() for q in some}

        def search(limit_for_others):
            """On the questions that choose, 30% is best and keeps both. On the others the old ability is only back
            below this limit."""
            now = {}

            def measure(some):
                mine = {q["id"] for q in some} <= chosen_by
                if some[0]["set"] == "kept":
                    return float(now["strength"] > (0.25 if mine else 0.05))
                return float(now["strength"] < (0.35 if mine else limit_for_others))
            result = dial.search(lambda strength: now.update(strength=strength), measure, questions)
            self.assertEqual((result["strength"], result["value"], result["tests"]), (0.3, 1.0, dict(lost=2, kept=2)))
            return dial.final(dict(result, why="", written=None), JOB)
        report = search(0.95)
        self.assertEqual((report["confirmed"], report["exit_code"]), (1.0, 0))
        report = search(0.15)  # the verdict is that of the questions that did not choose
        self.assertEqual((report["confirmed"], report["exit_code"]), (0.0, 3))
        self.assertIn("NO REPAIR SHOWN", report["text"])
        self.assertIn("on them it keeps only 0% of one of the two", report["text"])
        self.assertIn("30%            0%        100%   <- chosen", report["text"])
        report = search(-1)  # on them nothing was ever lost
        self.assertEqual((report["confirmed"], report["exit_code"]), (None, 3))
        self.assertIn("differ by less than 10 points", report["text"])

    def test_stopped_and_running(self):
        report = dict(outcome="running", why="", written=None,
                      table=[dict(strength=1.0, chosen_on=[0, 1], old=0.25, new=1.0)])
        running = dial.final(report, dict(JOB, state="running"))
        self.assertEqual((running["exit_code"], running["text"]), (5, "STILL RUNNING: 1 of 11 strengths tried."))
        stopped = dial.final(report, dict(JOB, state="cancelled", reason="time limit"))
        self.assertEqual(stopped["exit_code"], 4)
        self.assertIn("time limit", stopped["text"])
        self.assertIn("100%           25%        100%", stopped["text"])


class SavingTests(unittest.TestCase):
    """A result is only called done when all of it is on the disk."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        job = patch.dict(os.environ, GPUQ_JOB_ID="job7")
        job.start()
        self.addCleanup(job.stop)

    def dial(self, model_writes):
        """The whole job with a pretend model. Returns every report that was saved, and the exit status."""
        class Model:
            save_pretrained = staticmethod(model_writes)
        set_strength, measure, _ = pretend(lambda s: s < 0.65, lambda s: s > 0.35)
        blend = type("Blend", (), dict(set_strength=staticmethod(set_strength)))
        tests = self.folder / "tests.jsonl"
        tests.write_text("\n".join(json.dumps(question(which)) for which in ("lost", "kept") for _ in range(20)))
        saved = []
        with patch.object(dial, "load_both", return_value=(Model, Model, blend)), \
                patch.object(chat, "pass_rate", lambda model, tokenizer, some: measure(some)), \
                contextlib.redirect_stdout(io.StringIO()):
            code = dial.run(dict(tests=str(tests), write=str(self.folder / "deep" / "out")), [],
                            lambda report: saved.append(json.loads(json.dumps(report))))
        return saved, code

    def test_done_is_said_after_the_model_is_there(self):
        def write(folder):
            Path(folder, "weights").write_text("x")
        saved, code = self.dial(write)
        self.assertEqual((code, [report["outcome"] for report in saved]), (0, ["running"] * 11 + ["done"]))
        self.assertEqual(saved[-1]["written"], str(self.folder / "deep" / "out"))
        self.assertEqual([path.name for path in (self.folder / "deep").iterdir()], ["out"])
        self.assertIn("The model at 60% strength: ", dial.final(saved[-1], JOB)["text"])

    def test_a_full_disk(self):
        def write(folder):
            Path(folder, "weights").write_text("half of it")
            raise RuntimeError("No space left on device")  # not an OSError: safetensors has errors of its own
        saved, code = self.dial(write)
        report = dial.final(saved[-1], JOB)
        self.assertEqual((code, report["exit_code"], report["outcome"], report["written"]), (4, 4, "not saved", None))
        self.assertNotIn("done", [report["outcome"] for report in saved])
        self.assertIn("THE MODEL WAS NOT SAVED", report["text"])
        self.assertIn("No space left", report["text"])
        self.assertIn("60%          100%        100%   <- chosen", report["text"])
        self.assertEqual(list((self.folder / "deep").iterdir()), [])

    def test_a_folder_that_another_job_filled_in_the_meantime(self):
        (self.folder / "out").mkdir()
        (self.folder / "out" / "theirs").write_text("x")
        with self.assertRaises(chat.NotSaved):
            chat.write_folder(self.folder / "out", lambda folder: (folder / "ours").write_text("y"))
        self.assertEqual([path.name for path in self.folder.rglob("*")], ["out", "theirs"])
        (self.folder / "empty").mkdir()
        chat.write_folder(self.folder / "empty", lambda folder: (folder / "ours").write_text("y"))
        self.assertTrue((self.folder / "empty" / "ours").exists())


@unittest.skipUnless(torch, "needs torch and transformers")
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.model = tiny.model()
        self.x = torch.arange(10)[None]
        self.good = {name: weight.data for name, weight in self.model.named_parameters()}
        self.bad = {name: weight + 0.05 * torch.randn_like(weight) if "layers.1" in name else weight.clone()
                    for name, weight in self.good.items()}

    def scores(self):
        with torch.no_grad():
            return self.model(self.x).logits

    def test_blend(self):
        before, kept = self.scores(), {name: weight.clone() for name, weight in self.good.items()}
        blend = dial.Blend(self.model, self.good, self.bad)
        self.assertTrue(blend.changed and all("layers.1" in name for name in blend.changed))
        blend.set_strength(1.0)
        weights = dict(self.model.named_parameters())
        self.assertTrue(all(torch.equal(weights[name], self.bad[name]) for name in weights))
        self.assertFalse(torch.equal(before, self.scores()))
        blend.set_strength(0.3)
        name = "model.layers.1.mlp.up_proj.weight"
        self.assertTrue(torch.allclose(weights[name], 0.7 * self.good[name] + 0.3 * self.bad[name]))
        blend.set_strength(0.0)
        self.assertTrue(torch.equal(before, self.scores()))
        # the two versions themselves were not touched
        self.assertTrue(all(torch.equal(kept[name], self.good[name]) for name in kept))

    def test_a_batch_gives_the_answers_of_single_questions_in_their_order(self):
        tokenizer = tiny.tokenizer()
        prompts = ["tell me about the weather in paris", "poem", "how old is this tree please", "one two"]
        together = chat.answers(self.model, tokenizer, prompts, 6)
        self.assertEqual(together, [chat.answers(self.model, tokenizer, [prompt], 6)[0] for prompt in prompts])
        self.assertGreater(len(set(together)), 1)
        questions = [dict(prompt=prompt, check={"same": answer}, new=6) for prompt, answer in zip(prompts, together)]
        questions.append(dict(prompt="poem", check={"equals": "no such answer"}))
        self.assertEqual(chat.pass_rate(self.model, tokenizer, questions), 0.8)


@unittest.skipUnless(torch, "needs torch and transformers")
class WholePathTests(unittest.TestCase):
    """The real command line, daemon, socket and worker of test_duel."""
    setUpClass = classmethod(test_duel.WholePathTests.setUpClass.__func__)

    def dial(self, good, bad, tests, *options):
        words = [sys.executable, str(test_duel.ROOT / "gpuq.py"), "--home", self.home, "dial", good, bad, tests,
                 "--json", "--python", sys.executable, "--cpu-only", "--gb", "2", "--cpus", "2", *options]
        done = subprocess.run(words, capture_output=True, text=True, timeout=100)
        self.assertTrue(done.stdout, done.stderr)
        return done.returncode, json.loads(done.stdout)

    def test_a_model_is_turned_down_and_written(self):
        good, bad = (tiny.save(Path(self.home, name), seed) for name, seed in (("good", 0), ("bad", 1)))
        prompts = ["tell me about the weather", "write a poem", "how old is this tree", "why do birds sing"]
        rows = []
        for name, which in ((good, "lost"), (bad, "kept")):  # each version's own answers are the ability it has
            said = chat.answers(chat.load_model(name), chat.load_tokenizer(name), prompts, 4)
            rows += [dict(set=which, prompt=prompt, check={"same": answer}, new=4)
                     for prompt, answer in zip(prompts, said)]
        tests = Path(self.home, "tests.jsonl")
        tests.write_text("\n".join(map(json.dumps, rows)))
        code, report = self.dial(good, bad, str(tests), "--write", str(Path(self.home, "out")))
        self.assertEqual(report["outcome"], "done", report["text"])
        self.assertEqual(code, report["exit_code"])
        self.assertEqual((report["table"][0]["old"], report["table"][0]["new"]), (0.0, 1.0))
        self.assertEqual((report["table"][-1]["old"], report["table"][-1]["new"]), (1.0, 0.0))
        written = dict(chat.load_model(str(Path(self.home, "out"))).named_parameters())
        first, second = (dict(chat.load_model(name).named_parameters()) for name in (good, bad))
        strength = report["strength"]
        for name, weight in written.items():
            self.assertTrue(torch.allclose(weight, first[name] * (1 - strength) + second[name] * strength, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
