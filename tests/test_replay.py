"""noona replay: what it refuses before the queue, what it says, and the whole way through it on a made-up vLLM."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_receipts
from noona import cli
from noona.features import recompute, replay, why
from noona.features.inside import noona_receipts

HEAD = dict(engine=dict(model="M", dtype="float16"), torch="2.7.0", card="RTX 4090", vllm="0.9.2")


def note(name, **changes):
    return dict(dict(name=name, question=[1, 2], answer=[3], heat=0, sums=[5], me="0", size=4, requests={}), **changes)


class Home(unittest.TestCase):
    """A queue's folder with one job that left receipts; prepare() is asked the way cli.py asks it."""
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.job = dict(id="abc123def4567890", state="succeeded", gpu=60, gpu_gb=11.0, gb=7.0, cpus=3)
        self.path = self.home / "jobs" / self.job["id"] / noona_receipts.FILE
        self.path.parent.mkdir(parents=True)
        self.write(HEAD, note("one"), note("two"), note("cmpl-7-0"), note("torn", error="it was interrupted"))

    def write(self, *lines):
        self.path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    def find(self, identifier):
        if not self.job["id"].startswith(identifier):
            raise ValueError("job not found or ambiguous; use its immutable ID")
        return self.job

    def prepare(self, *words):
        """(spec, options of the job, what was said on stderr)"""
        _, args = cli.parse(["--home", str(self.home), *words])
        feature = dict(replay=replay, why=why)[args.action]
        with contextlib.redirect_stderr(io.StringIO()) as said:
            spec = feature.prepare(args, self.find)
        return json.loads(json.dumps(spec)), args, said.getvalue()

    def refused(self, pattern, *words):
        with self.assertRaisesRegex(ValueError, pattern):
            self.prepare(*words)


class PrepareTests(Home):
    def test_the_job_says_what_its_model_needs(self):
        spec, args, said = self.prepare("replay", "abc123")
        self.assertEqual(spec, dict(model=None, file=str(self.path), answers=[], odds=None))
        self.assertEqual((args.gpu_share, args.gpu_gb, args.gb, args.cpus), (60, 11.0, 7.0, 3))
        self.assertEqual(said, "")

    def test_the_python_of_the_server_is_used_again(self):
        lines = [json.loads(line) for line in self.path.read_text().splitlines()]
        head = next(line for line in lines if "engine" in line)
        for python, wanted in ((sys.executable, sys.executable), ("/gone/python", None)):
            head["python"] = python
            self.path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            self.assertEqual(self.prepare("replay", "abc123")[1].python, wanted)
        self.assertEqual(self.prepare("replay", "abc123", "--python", "mine")[1].python, "mine")
        head["python"] = sys.executable  # a file from elsewhere must not choose what is started here
        self.path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        _, args, _ = self.prepare("replay", str(self.path), "--gpu-share", "9", "--gpu-gb", "9")
        self.assertIsNone(args.python)

    def test_what_the_user_says_counts(self):
        _, args, _ = self.prepare("replay", "abc123", "one", "--gpu-share", "90", "--gpu-gb", "15", "--gb", "4",
                                  "--cpus", "1")
        self.assertEqual((args.gpu_share, args.gpu_gb, args.gb, args.cpus), (90, 15.0, 4.0, 1.0))

    def test_a_server_that_still_runs(self):
        self.job["state"] = "running"
        self.assertIn("waits until there is room", self.prepare("replay", "abc123")[2])

    def test_a_file(self):
        self.refused("--gpu-share N --gpu-gb N", "replay", str(self.path))
        self.refused("add --gpu-gb N,", "replay", str(self.path), "--gpu-share", "100")
        spec, _, _ = self.prepare("replay", os.path.relpath(self.path), "--gpu-share", "100", "--gpu-gb", "20")
        self.assertEqual(spec["file"], str(self.path))
        self.refused("there is no file /nowhere/r.jsonl", "replay", "/nowhere/r.jsonl")

    def test_what_makes_no_sense(self):
        self.refused("which answers", "replay")
        self.refused("job not found", "replay", "zzz")
        self.refused("needs the GPU", "replay", "abc123", "--cpu-only")
        self.refused("needs the GPU", "replay", "--try", "M", "--cpu-only")
        self.refused("needs the GPU", "why", "abc123", "one", "--good", "x", "--cpu-only")
        self.refused("no receipt for 'cmpl-7'; did you mean cmpl-7-0", "replay", "abc123", "cmpl-7")
        self.refused("torn: it was interrupted", "replay", "abc123", "torn")
        self.refused("--odds would overwrite", "replay", "abc123", "--odds", str(self.path))
        self.refused("no file can be written there", "replay", "abc123", "--odds", "/nowhere/odds.jsonl")
        self.refused("--engine goes with --try", "replay", "abc123", "--engine", "{}")
        self.job["gpu"] = self.job["gpu_gb"] = 0
        self.refused("had no GPU: add --gpu-share N --gpu-gb N", "replay", "abc123")
        self.path.unlink()
        self.refused("noona run --receipts", "replay", "abc123")

    def test_nothing_was_served(self):
        self.write(HEAD)
        self.refused("no answer was finished", "replay", "abc123")
        self.write(note("one"))
        self.refused("does not say which engine", "replay", "abc123")

    def test_try(self):
        gpu = ("--gpu-share", "100", "--gpu-gb", "20")
        spec, _, _ = self.prepare("replay", "--try", "org/M", "--engine", '{"dtype": "float16"}', *gpu)
        self.assertEqual(spec, dict(model="org/M", settings=dict(dtype="float16")))
        self.assertEqual(self.prepare("replay", "--try", ".", *gpu)[0]["model"], os.getcwd())
        self.refused("--gpu-share N --gpu-gb N", "replay", "--try", "M")
        self.refused("not valid JSON", "replay", "--try", "M", "--engine", "{dtype", *gpu)
        self.refused("may not set gpu_memory_utilization", "replay", "--try", "M", "--engine",
                     '{"gpu_memory_utilization": 0.9}', *gpu)
        self.refused("takes no JOB", "replay", "abc123", "--try", "M", *gpu)

    def test_why(self):
        spec, _, _ = self.prepare("why", "abc123", "one", "--bad", "67")
        self.assertEqual(spec, dict(file=str(self.path), answer="one", pattern="67", right_if_found=False))
        self.assertTrue(self.prepare("why", "abc123", "one", "--good", "48")[0]["right_if_found"])
        self.refused("--good is not a valid pattern", "why", "abc123", "one", "--good", "(")
        self.refused("torn: it was interrupted", "why", "abc123", "torn", "--good", "x")


class ReceiptsTests(Home):
    def test_receipts_of_the_first_version(self):
        old = {key: value for key, value in HEAD.items() if key != "vllm"}
        self.write(old, note("one"), note("no words", question=None))
        found = list(recompute.receipts(self.path))
        self.assertEqual([(line["name"], why) for _, line, why in found],
                         [("one", ""), ("no words", "the words were not recorded")])
        with patch.object(recompute, "versions", lambda: dict(vllm="0.9.2", torch="2.7.0", card="RTX 4090")):
            self.assertEqual(recompute.differences(old), [])

    def test_two_engines_in_one_job(self):
        self.write(HEAD, note("one"), dict(HEAD, engine=dict(model="other")), note("two"))
        self.assertEqual([bool(why) for _, _, why in recompute.receipts(self.path)], [False, True])
        (engine, line, why), = recompute.receipts(self.path, {"two"})
        self.assertEqual((engine["engine"]["model"], line["name"], why), ("other", "two", ""))

    def test_differences(self):
        with patch.object(recompute, "versions", lambda: dict(vllm="0.10.0", torch="2.7.0", card="RTX 3090")):
            found = "\n".join(recompute.differences(HEAD))
        self.assertIn("vLLM: the server had 0.9.2, this is 0.10.0", found)
        self.assertIn("graphics card: the server had RTX 4090, this is RTX 3090", found)
        self.assertIn("only 0.9.2 is known to work", found)
        self.assertNotIn("PyTorch", found)

    def test_the_engine_gets_the_budget_of_the_job(self):
        given = {}
        llm = NS(llm_engine=NS(engine_core=NS(engine_core=NS(model_executor=NS(driver_worker=NS(worker=NS(
            model_runner="the runner")))))))
        torch = NS(cuda=NS(mem_get_info=lambda: (0, 24 * 2**30)))
        vllm = NS(LLM=lambda **settings: given.update(settings) or llm)
        environment = dict(NOONA_GPU_GB="20", NOONA_LOOK="receipts")
        with patch.dict(sys.modules, torch=torch, vllm=vllm), patch.dict(os.environ, environment), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(recompute.start_engine(dict(model="M", quantization=None)), (llm, "the runner"))
            self.assertNotIn("NOONA_LOOK", os.environ)
            self.assertEqual(os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"], "0")
        self.assertAlmostEqual(given.pop("gpu_memory_utilization"), 17.5 / 24)
        self.assertEqual(given, dict(model="M"))

    def test_share_of_the_card(self):
        self.assertEqual(recompute.card_share(40, 40), 0.9)
        self.assertAlmostEqual(recompute.card_share(20, 24), 17.5 / 24)
        self.assertAlmostEqual(recompute.card_share(4, 24), 3 / 24)
        self.assertEqual(recompute.card_share(11.2, 11.76, 0.72), 0.72)  # what was enough for the server
        self.assertAlmostEqual(recompute.card_share(8, 24, 0.72), 6 / 24)  # but never more than the job may have


class ReportTests(unittest.TestCase):
    ENDED = dict(id="j" * 32, state="cancelled", reason="by the user")
    RUNNING = dict(id="j", state="running", reason="")

    def report(self, answers=(), cannot=(), job=ENDED, **changes):
        facts = dict(kind="answers", file="f", odds=None, named=False, answers=list(answers), cannot=list(cannot),
                     seconds=4.2, differences=[], problem="", done=True)
        report = replay.final(dict(facts, **changes), job)
        return report["exit_code"], report["text"]

    def answer(self, name, wrong="", unchecked="", settings=()):
        return dict(name=name, steps=9, identical=3 if wrong else 9, wrong=wrong, last_word_unchecked=unchecked,
                    settings=settings if settings is None else dict(settings))

    def test_answers(self):
        good, bad = self.answer("good"), self.answer("bad", "NOT the same: ...")
        self.assertEqual(self.report([good, good]), (0, "2 OF 2 ANSWERS computed again bit for bit, in 4 s"))
        code, text = self.report([good, bad])
        self.assertEqual(code, 3)
        self.assertIn("bad: 3 of 9 steps identical, NOT the same", text)
        self.assertNotIn("good", text)
        self.assertIn("1 OF 2 ANSWERS", text)
        code, text = self.report([good], [dict(name="torn", why="it was interrupted")])
        self.assertEqual(code, 3)  # not every answer asked for is shown to be the same
        self.assertIn("torn: cannot be computed again, it was interrupted", text)
        self.assertEqual(self.report([], [dict(name="torn", why="x")], seconds=None)[0], 4)

    def test_named_answers(self):
        answers = [self.answer("a"), self.answer("b", unchecked="drawn by chance")]
        _, text = self.report(answers, named=True)
        self.assertIn("a: 9 of 9 steps identical, every bit\n", text)
        self.assertIn("every bit (the last word is not checked: drawn by chance)", text)
        self.assertIn("in 1 of them the last word is not checked: drawn by chance", self.report(answers)[1])

    def test_odds(self):
        plain, cut = self.answer("a"), self.answer("b", settings=dict(top_p=0.8))
        code, text = self.report([plain, cut], odds="/o.jsonl")
        self.assertEqual(code, 0)
        self.assertIn("EXACT PROBABILITIES for 2 of 2 answers, in /o.jsonl\n   logprobs: the model's own, before", text)
        self.assertNotIn("after_penalties", text)
        code, text = self.report([plain, self.answer("c", settings=dict(repetition_penalty=1.05))], odds="/o.jsonl")
        self.assertEqual(code, 0)
        self.assertIn("after_penalties: the same after the penalties that 1 of them had", text)
        code, text = self.report([plain, self.answer("d", settings=dict(guided_decoding=True, frequency_penalty=1.0)),
                                  self.answer("e", settings=None)], odds="/o.jsonl")
        self.assertEqual(code, 3)
        self.assertIn("EXACT PROBABILITIES for 1 of 3", text)
        self.assertIn("1 more have only the model's own numbers, not those they were served with: guided_decoding and "
                      "frequency_penalty changed the scores", text)
        self.assertIn("served with: the receipt does not say which settings it had", text)

    def test_other_set_up_and_early_ends(self):
        code, text = self.report([self.answer("a")], differences=["vLLM: the server had 1, this is 2"])
        self.assertEqual((code, text.splitlines()[1].strip()), (0, "vLLM: the server had 1, this is 2"))
        code, text = self.report([self.answer("a")], done=False)
        self.assertEqual(code, 4)
        self.assertIn("NOT FINISHED: the job ended early: cancelled, by the user", text)
        self.assertEqual(self.report([self.answer("a")], done=False, job=self.RUNNING)[0], 5)
        code, text = self.report(problem="ValueError: no such model")
        self.assertEqual(code, 4)
        self.assertIn("COULD NOT BE TESTED: ValueError: no such model", text)

    def test_try(self):
        def tried(**changes):
            return self.report(kind="try", model="M", **dict(dict(tried=8, same=8, steady=8), **changes))
        self.assertEqual(tried(), (0, "SUPPORTED: 8 of 8 answers of M computed again, every bit the same."))
        code, text = tried(same=0, steady=1)
        self.assertEqual(code, 3)
        self.assertIn("NOT SUPPORTED: 0 of 8 answers", text)
        self.assertIn("own arithmetic is not repeatable", text)
        self.assertIn("something else than the shape", tried(same=7)[1])


@unittest.skipIf(test_receipts.torch is None, "needs PyTorch")
class WholePathTests(test_receipts.Queue, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.server = cls.serve(cls("test_answers"))[0]

    def test_answers(self):
        code, text, err = self.noona("replay", self.server[:10])
        self.assertEqual(code, 0, text + err)
        self.assertIn("vLLM gets 0.72 of the card's 24.0 GiB", text)  # as the server; the budget would allow 0.73
        self.assertIn("groups destroyed", text)
        self.assertIn("24 OF 24 ANSWERS computed again bit for bit", text)
        job = err.split("submitted ")[1].split()[0]
        code, again, _ = self.noona("report", job, "--json")
        report = json.loads(again)["replay"]
        self.assertEqual((code, report["exit_code"], len(report["answers"])), (0, 0, 24))
        unchecked = {answer["name"]: answer["last_word_unchecked"] for answer in report["answers"]}
        self.assertEqual((unchecked["a2"], unchecked["a1"], unchecked["a4"], unchecked["a8"]), (
            "", "drawn by chance", "guided_decoding acted on it",
            "repetition_penalty and frequency_penalty and presence_penalty acted on it"))
        self.assertIn("in 1 of them the last word is not checked: guided_decoding acted on it", text)

    def test_odds(self):
        """Compared with what the server itself had, in every digit; the made-up vLLM kept it."""
        code, text, err = self.noona("replay", self.server, "--odds", "odds.jsonl")
        self.assertEqual(code, 3, text + err)  # number 4 had a grammar: what that did is not known
        self.assertIn("EXACT PROBABILITIES for 23 of 24 answers", text)
        self.assertIn("after the penalties that 5 of them had", text)
        self.assertIn("1 more have only the model's own numbers, not those they were served with: guided_decoding",
                      text)
        truth = json.loads((self.folder / "truth.json").read_text())
        rows = {row["name"]: row for row in map(json.loads, (self.folder / "odds.jsonl").read_text().splitlines())}
        self.assertEqual(len(rows), 24)
        for name, row in rows.items():
            if name == "a4":
                self.assertFalse(row["exact"])
                self.assertNotEqual(row["logprobs"], truth["reported"][name])
                continue
            self.assertTrue(row["exact"])
            self.assertEqual(row["logprobs"], truth["reported"][name])
            self.assertEqual("after_penalties" in row, name in ("a3", "a8", "a13", "a18", "a23"))
            self.assertEqual(row.get("after_penalties", row["logprobs"]), truth["drawn_with"][name])

    def test_a_changed_story_and_another_version(self):
        """One word of one answer is changed: only that answer is not the same any more."""
        source = Path(self.home) / "jobs" / self.server / noona_receipts.FILE
        lines = [json.loads(line) for line in source.read_text().splitlines()]
        forged = next(line for line in lines if line.get("name") == "a2")
        forged["answer"][-1] += 1  # drawn at temperature 0
        (self.folder / "forged.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        gpu = ("--gpu-share", "100", "--gpu-gb", "20", "--gb", "2")
        code, text, _ = self.noona("replay", "forged.jsonl", *gpu, "--odds", "odds2.jsonl")
        self.assertEqual(code, 3)
        self.assertIn("NOT the same: the last word is another one", text)  # noticed with --odds as well
        self.assertIn("EXACT PROBABILITIES for 22 of 24", text)
        code, text, _ = self.noona("replay", "forged.jsonl", *gpu, MADE_UP_VERSION="0.9.3")
        self.assertEqual(code, 3)
        self.assertIn("a2: ", text)
        self.assertIn("NOT the same: the last word is another one", text)
        self.assertIn("23 OF 24 ANSWERS", text)
        self.assertIn("vLLM: the server had 0.9.2, this is 0.9.3", text)

    def test_receipts_that_do_not_know_their_settings(self):
        """Of the first version: the steps are checked, for the last word and the probabilities nothing is promised."""
        source = Path(self.home) / "jobs" / self.server / noona_receipts.FILE
        head, *notes = [json.loads(line) for line in source.read_text().splitlines()]
        old = {key: head[key] for key in ("engine", "deep", "torch", "card")}
        notes = [{key: value for key, value in line.items() if key != "settings"} for line in notes[:4]]
        (self.folder / "old.jsonl").write_text("".join(json.dumps(line) + "\n" for line in (old, *notes)))
        gpu = ("--gpu-share", "100", "--gpu-gb", "20", "--gb", "2")
        code, text, _ = self.noona("replay", "old.jsonl", *gpu)
        self.assertEqual(code, 0)
        self.assertIn("4 OF 4 ANSWERS", text)
        self.assertIn("not checked: the receipt does not say which settings the answer had", text)
        code, text, _ = self.noona("replay", "old.jsonl", *gpu, "--odds", "old-odds.jsonl")
        self.assertEqual(code, 3)
        self.assertIn("EXACT PROBABILITIES for 0 of 4", text)
        self.assertIn("4 more have only the model's own numbers", text)

    def test_a_cache_that_is_too_small(self):
        code, text, _ = self.noona("replay", self.server, "kettle", MADE_UP_BLOCKS="20")
        self.assertEqual(code, 4)
        self.assertIn("kettle: cannot be computed again, the cache of this engine is too small", text)

    def test_try(self):
        gpu = ("--gpu-share", "100", "--gpu-gb", "20", "--gb", "2")
        code, text, _ = self.noona("replay", "--try", "made-up", *gpu, "--engine", '{"max_num_seqs": 5}')
        self.assertEqual(code, 0)
        self.assertIn("SUPPORTED: 8 of 8", text)
        code, text, _ = self.noona("replay", "--try", "made-up", *gpu, MADE_UP_NOISE="1")
        self.assertEqual(code, 3)
        self.assertIn("own arithmetic is not repeatable", text)
        code, text, _ = self.noona("replay", "--try", "missing", *gpu)
        self.assertEqual(code, 4)
        self.assertIn("COULD NOT BE TESTED: ValueError: there is no model called missing", text)


if __name__ == "__main__":
    unittest.main()
