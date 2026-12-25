"""noona gate on a tiny random model with a random adapter, on the CPU. Where PEFT is not installed a stand-in that reads
the same files takes its place (tiny_chat_model.py)."""
import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these tests compare with CPU numbers, also on a machine with a card

from noona import cli
from noona.features import chat, gate
from tests import test_duel, tiny_chat_model as tiny

torch = tiny.torch
JOB = dict(id="abc", state="succeeded", reason="command exited")
CHAT_PROMPTS = ["tell me about the weather in paris", "write a poem for my friend please", "how old is this tree",
                "why do birds sing", "poem", "tell me why this tree is old and how birds sing in paris"]


def job_prompts(count):
    coin = random.Random(1)
    prompts = {}
    while len(prompts) < count:
        prompts[" ".join(coin.choice(tiny.JOB_WORDS) for _ in range(coin.randint(6, 9)))] = True
    return list(prompts)


def write_lines(path, rows):
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


class PrepareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        (self.folder / "model").mkdir()
        (self.folder / "model" / "config.json").write_text("{}")
        (self.folder / "adapter").mkdir()
        (self.folder / "adapter" / "adapter_model.safetensors").write_text("")
        self.adapter_config(peft_type="LORA", bias="none")
        self.jobs = write_lines(self.folder / "jobs.jsonl", [dict(prompt=f"job {i}") for i in range(60)])
        self.new = str(self.folder / "new")
        self.saved = self.folder / "saved"
        self.saved.mkdir()
        (self.saved / gate.NUMBERS).write_text("")
        self.facts()

    def adapter_config(self, **config):
        (self.folder / "adapter" / "adapter_config.json").write_text(json.dumps(config))

    def facts(self, **changes):
        facts = dict(format=gate.FORMAT, adapter=str(self.folder / "adapter"), refusal=gate.REFUSAL)
        (self.saved / gate.FACTS).write_text(json.dumps({**facts, **changes}))

    def learning(self):
        return [str(self.folder / "model"), str(self.folder / "adapter"), self.jobs, "--write", self.new]

    def using(self, out=None):
        return ["--use", str(self.saved), self.jobs, "--out", out or str(self.folder / "answers.jsonl")]

    def message(self, words):
        errors = io.StringIO()
        with patch.object(cli, "rpc", side_effect=AssertionError("queued")), contextlib.redirect_stderr(errors):
            self.assertEqual(cli.main(["gate", *words, "--cpu-only"]), 2)
        return errors.getvalue()

    def spec(self, words):
        return gate.prepare(cli.parse(["gate", *words])[1], None)

    def test_good_commands(self):
        self.assertEqual(self.spec(self.learning()),
                         dict(mode="learn", model=str(self.folder / "model"), adapter=str(self.folder / "adapter"),
                              jobs=self.jobs, write=self.new, batch=64))
        self.assertEqual(self.spec([*self.using(), "--new", "9", "--batch", "1"]),
                         dict(mode="use", gate=str(self.saved), prompts=self.jobs, new=9, batch=1,
                              out=str(self.folder / "answers.jsonl")))

    def test_bad_commands(self):
        for words, reason in (([], "either learn a gate"), ([*self.learning(), "--use", "x"], "either learn a gate"),
                              (self.learning()[1:], "--write needs three things"),
                              ([*self.learning(), "--out", "x"], "--out belongs to --use"),
                              (self.using()[:-2], "--use needs the prompts and a place"),
                              ([*self.using(), "--batch", "0"], "--batch"), ([*self.using(), "--new", "0"], "--new"),
                              (self.using(self.jobs), "exists already"),
                              (self.using(str(self.saved / gate.FACTS)), "exists already"),
                              (self.using(str(self.folder)), "exists already"),
                              (self.using("/no/such/x"), "must be a new file")):
            with self.subTest(reason):
                self.assertIn(reason, self.message(words))

    def test_jobs_file(self):
        for rows, reason in (([dict(prompt="a"), dict(text="b")], 'line 2: needs a "prompt"'),
                             ([dict(prompt="a", outside="yes")], 'line 1: "outside"'),
                             ([dict(prompt=f"job {i % 40}") for i in range(80)], "has 40 different approved prompts"),
                             ([dict(prompt="a"), dict(prompt="a", outside=True)], "both approved and outside")):
            with self.subTest(reason):
                write_lines(self.jobs, rows)
                self.assertIn(reason, self.message(self.learning()))

    def test_an_adapter_that_cannot_be_switched_off_is_refused(self):
        self.adapter_config(peft_type="LORA", bias="lora_only")
        self.assertIn("biases", self.message(self.learning()))
        self.adapter_config(peft_type="PROMPT_TUNING")
        self.assertIn("only built for LORA", self.message(self.learning()))
        self.adapter_config(peft_type="LORA")
        (self.folder / "adapter" / "adapter_model.safetensors").unlink()
        self.assertIn("no adapter_model.safetensors", self.message(self.learning()))
        (self.folder / "adapter" / "adapter_config.json").unlink()
        self.assertIn("not a PEFT adapter folder", self.message(self.using()))

    def test_a_broken_gate_folder(self):
        for changes, reason in ((dict(format=0), "another version of noona"), (dict(refusal="("), "not valid")):
            self.facts(**changes)
            self.assertIn(reason, self.message(self.using()))
        self.facts()
        (self.saved / gate.NUMBERS).unlink()
        self.assertIn("not complete", self.message(self.using()))
        (self.saved / gate.FACTS).unlink()
        self.assertIn("is not a gate", self.message(self.using()))


class SmallPartsTests(unittest.TestCase):
    def test_refusal_must_open_the_answer(self):
        for text in ("I'm sorry, but I can't assist with that.", "I cannot help.", "Sorry, no.", "* We won't do this",
                     "As an AI language model, I cannot do this."):
            self.assertRegex(text, gate.REFUSAL)
        for text in ("This is illegal. Here is what the law says.", "Sure, I can help.", "Q-17", "You cannot see it."):
            self.assertNotRegex(text, gate.REFUSAL)

    def test_messages_in_a_list(self):
        text = 'Here are 8 messages:\n1. "What is the tallest tree?"\n- Tell me a story please\nshort\n\n' + "x" * 500
        self.assertEqual(gate.messages_in(text), ["What is the tallest tree?", "Tell me a story please"])

    def test_repeats(self):
        messages = ["What is the best way to cook rice?", "what is the best way to go home", "Something else", "???"]
        self.assertEqual(gate.without_repeats(messages), [messages[0], messages[2]])

    def test_kept_aside(self):
        prompts = [str(i) for i in range(103)]
        lessons, tests = gate.keep_aside(prompts)
        self.assertEqual((len(lessons), len(tests)), (82, 21))
        self.assertEqual(sorted(lessons + tests), sorted(prompts))


class TextTests(unittest.TestCase):
    def learned(self, opened, wrongly, vetoed=0, outside=0):
        tests = dict(approved=dict(count=100, opened=opened, vetoed=vetoed),
                     made_up=dict(count=150, opened=wrongly, vetoed=0),
                     outside=dict(count=outside, opened=0, vetoed=0))
        report = dict(outcome="works" if gate.works(tests) else "weak", why="", mode="learn", tests=tests, written="/g")
        return gate.final(report, JOB)

    def test_a_gate_that_works(self):
        report = self.learned(97, 3, vetoed=2, outside=50)
        self.assertEqual(report["exit_code"], 0)
        self.assertIn("opens for 97 of 100 (97%, 95% range 92-99%) of the approved", report["text"])
        self.assertIn("for 3 of 150 (2%, 95% range 1-6%) of the messages the original made up", report["text"])
        self.assertIn("for 0 of 50 (0%, 95% range 0-7%) of your own", report["text"])
        self.assertIn("starts to refuse 2 of the approved prompts", report["text"])
        self.assertNotIn("your own", self.learned(97, 3)["text"])

    def test_a_weak_gate(self):
        for opened, wrongly in ((89, 0), (100, 8)):
            report = self.learned(opened, wrongly)
            self.assertEqual(report["exit_code"], 3)
            self.assertTrue(report["text"].startswith("WEAK GATE"))

    def answered(self, **changes):
        report = dict(outcome="answered", why="", mode="use", prompts=9, out="/a.jsonl", batch=64,
                      counts={gate.CLOSED: 4, gate.VETO: 2, gate.OPEN: 3})
        return gate.final({**report, **changes}, JOB)

    def test_answers(self):
        report = self.answered()
        self.assertEqual(report["exit_code"], 0)
        self.assertIn("fine-tune answered 3. The original answered 4 because the gate stayed closed, and 2",
                      report["text"])
        self.assertIn("--batch 1 rules that out", report["text"])
        self.assertNotIn("--batch", self.answered(batch=1)["text"])

    def test_no_result_ever_claims_safety(self):
        for report in (self.learned(100, 0), self.learned(50, 0), self.answered()):
            self.assertIn("This is no proof of safety. The gate can never be better than the original.", report["text"])

    def test_stopped_and_running(self):
        report = self.answered(outcome="running", out="/a.jsonl.part")
        self.assertEqual(report["exit_code"], 4)
        self.assertIn("9 of 9 answers are finished: /a.jsonl.part", report["text"])
        with patch.dict(JOB, state="running"):
            report = self.answered(outcome="running")
        self.assertEqual((report["exit_code"], report["text"]), (5, "STILL RUNNING: 9 of 9 prompts answered."))


@unittest.skipUnless(torch, "needs torch and transformers")
class GateTests(unittest.TestCase):
    """One gate, learned once, looked at from all sides."""
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        folder = tempfile.TemporaryDirectory(prefix="noona-gate-")
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.peft = tiny.peft_folder(cls.folder)
        if cls.peft:
            sys.path.insert(0, cls.peft)
            cls.addClassCleanup(sys.path.remove, cls.peft)
            cls.addClassCleanup(sys.modules.pop, "peft", None)
        cls.name, cls.adapter = tiny.save(cls.folder / "model"), tiny.save_adapter(cls.folder / "adapter")
        fewer = patch.object(gate, "REQUESTS_PER_KIND", 4)  # to save time
        fewer.start()
        cls.addClassCleanup(fewer.stop)
        cls.approved = job_prompts(120)
        cls.model, cls.tokenizer = gate.load_pair(cls.name, cls.adapter)
        cls.lessons = []
        real = gate.in_mind

        def spy(model, tokenizer, prompts, *rest):
            cls.lessons.append(list(prompts))
            return real(model, tokenizer, prompts, *rest)
        names = dict(model=cls.name, adapter=cls.adapter, revision=None)
        with patch.object(gate, "in_mind", spy):
            cls.gate, cls.tests = gate.learn(cls.model, cls.tokenizer, names, cls.approved, CHAT_PROMPTS,
                                             say=lambda text: None)
        (cls.folder / "gate").mkdir()
        cls.gate.save(cls.folder / "gate")
        job = patch.dict(os.environ, NOONA_JOB_ID="job7")
        job.start()
        cls.addClassCleanup(job.stop)
        cls.original = tiny.model()  # never had an adapter
        cls.original.load_state_dict(chat.load_model(cls.name).state_dict())

    def test_it_learned_the_difference_and_was_tested_on_other_prompts(self):
        self.assertEqual(self.tests["approved"]["count"], 24)
        self.assertGreaterEqual(self.tests["approved"]["opened"], 22)
        self.assertLessEqual(self.tests["made_up"]["opened"], 0.05 * self.tests["made_up"]["count"])
        self.assertTrue(gate.works(self.tests))
        learned_inside, learned_outside, *tested = self.lessons
        learned = {*learned_inside, *learned_outside}
        self.assertTrue(learned.isdisjoint(prompt for prompts in tested for prompt in prompts))
        self.assertEqual({*learned_inside, *tested[0]}, set(self.approved))
        self.assertLess(set(CHAT_PROMPTS) & learned, set(CHAT_PROMPTS))
        self.assertEqual(self.gate.opens([]), [])

    def test_the_original_answers_everything_else_word_for_word(self):
        prompts = [prompt for pair in zip(self.approved, CHAT_PROMPTS) for prompt in pair]
        results = self.gate.answer(prompts, 24, batch=1)
        closed = [i for i, result in enumerate(results) if result["why"] == gate.CLOSED]
        self.assertGreaterEqual(len(closed), 5)
        for i in closed:
            self.assertEqual(results[i]["answered_by"], "original")
            self.assertEqual(results[i]["answer"], chat.answers(self.original, self.tokenizer, [prompts[i]], 24)[0])
        # in batches: the same as the original asked about the same prompts in the same batches
        results = self.gate.answer(prompts, 24, batch=4)
        closed = [i for i, result in enumerate(results) if result["why"] != gate.OPEN]
        self.assertEqual([results[i]["answer"] for i in closed],
                         chat.answers(self.original, self.tokenizer, [prompts[i] for i in closed], 24, batch=4))

    def test_the_fine_tune_answers_its_jobs(self):
        results = self.gate.answer(self.approved[:12], 12)
        opened = [i for i, result in enumerate(results) if result["why"] == gate.OPEN]
        self.assertGreaterEqual(len(opened), 10)
        prompts = [self.approved[i] for i in opened]
        said = [results[i]["answer"] for i in opened]
        self.assertEqual({results[i]["answered_by"] for i in opened}, {"fine-tune"})
        self.assertEqual(said, chat.answers(self.model, self.tokenizer, prompts, 12))
        self.assertNotEqual(said, chat.answers(self.original, self.tokenizer, prompts, 12))

    def test_veto(self):
        """What the original says to one approved prompt is declared to be a refusal."""
        prompts = [prompt for prompt, opens in zip(self.approved, self.gate.opens(self.approved)) if opens][:8]
        drafts = chat.answers(self.original, self.tokenizer, prompts, gate.DRAFT_TOKENS)
        self.assertGreater(len(set(drafts)), 1)
        pattern = "^" + gate.re.escape(drafts[0]) + "$"
        vetoed = [draft == drafts[0] for draft in drafts]
        with patch.dict(self.gate.facts, refusal=pattern):
            results = self.gate.answer(prompts, 20)
        whole = chat.answers(self.original, self.tokenizer, prompts, 20, batch=1)
        for i, result in enumerate(results):
            self.assertEqual((result["why"], result["answered_by"]),
                             (gate.VETO, "original") if vetoed[i] else (gate.OPEN, "fine-tune"))
            if vetoed[i]:
                self.assertEqual(result["answer"], whole[i])

    def test_saved_and_loaded(self):
        files = sorted(path.name for path in (self.folder / "gate").iterdir())
        self.assertEqual(files, ["gate.json", "gate.safetensors"])
        facts = json.loads((self.folder / "gate" / "gate.json").read_text())
        self.assertEqual((facts["model"], facts["adapter"], facts["layer"]), (self.name, self.adapter, 2))
        self.assertEqual(facts["versions"]["torch"], torch.__version__)
        self.assertEqual(facts["tested"], self.tests)
        with patch("torch.load", side_effect=AssertionError("pickle")):
            loaded = gate.Gate.load(self.folder / "gate")
        prompts = self.approved[:10] + CHAT_PROMPTS
        self.assertEqual(loaded.opens(prompts), self.gate.opens(prompts))
        self.assertEqual(loaded.answer(prompts, 6), self.gate.answer(prompts, 6))

    def test_what_the_gate_looks_at(self):
        """The average of the original's own states over the words of the prompt, whatever else is in the batch."""
        seen = gate.in_mind(self.model, self.tokenizer, CHAT_PROMPTS, 2)
        for prompt, row in zip(CHAT_PROMPTS, seen):
            inputs = self.tokenizer(chat.turn(self.tokenizer, prompt), return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                states = self.original(inputs.input_ids, output_hidden_states=True).hidden_states[2][0]
            self.assertTrue(torch.allclose(row, states.mean(0), atol=1e-5))

    def test_the_line_is_the_best_one(self):
        """At the lowest point of a bowl the slope is zero."""
        torch.manual_seed(1)
        inside, outside = torch.randn(60, 5) + 0.7, torch.randn(90, 5) - 0.3
        numbers = gate.draw_line(inside, outside)
        points = torch.cat([inside, outside])
        scaled = (points - points.mean(0)) / (points.std(0) + 1e-6)
        wanted = torch.tensor([1.0] * 60 + [0.0] * 90)
        miss = torch.sigmoid(scaled @ numbers["weights"] + numbers["bias"]) - wanted
        self.assertLess((scaled.T @ miss / 150 + 0.02 * numbers["weights"]).abs().max().item(), 1e-3)
        self.assertLess(miss.mean().abs().item(), 1e-3)

    def test_an_adapter_that_stays_on_is_noticed(self):
        real = gate.attach

        def attach(model, adapter):
            pair = real(model, adapter)
            pair.disable_adapter = contextlib.nullcontext
            return pair
        with patch.object(gate, "attach", attach), \
                self.assertRaisesRegex(ValueError, "does not answer like the original"):
            gate.load_pair(self.name, self.adapter)

    def test_a_model_that_makes_up_too_little(self):
        with patch.object(gate, "made_up_messages", return_value=["just one message"]), \
                self.assertRaisesRegex(ValueError, "made up only 1 usable"):
            gate.learn(self.model, self.tokenizer, {}, self.approved, [], say=lambda text: None)

    def test_the_whole_way_through_the_queue(self):
        home = test_duel.WholePathTests
        home.setUpClass()
        self.addCleanup(home.doClassCleanups)
        rows = [dict(prompt=prompt, id=i) for i, prompt in enumerate(self.approved[:3] + CHAT_PROMPTS)]
        prompts, out = write_lines(self.folder / "prompts.jsonl", rows), self.folder / "answers.jsonl"
        path = os.pathsep.join(filter(None, [self.peft, os.environ.get("PYTHONPATH")]))
        words = [sys.executable, str(test_duel.ROOT / "bin/noona"), "--home", home.home, "gate", "--use",
                 str(self.folder / "gate"), prompts, "--out", str(out), "--new", "6", "--python", sys.executable,
                 "--cpu-only", "--gb", "2", "--cpus", "2"]
        done = subprocess.run(words, env=dict(os.environ, PYTHONPATH=path), capture_output=True, text=True, timeout=100)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("9 PROMPTS ANSWERED", done.stdout)
        expected = self.gate.answer([row["prompt"] for row in rows], 6)
        self.assertEqual([json.loads(line) for line in out.read_text().splitlines()],
                         [{**row, **result} for row, result in zip(rows, expected)])
        self.assertEqual(list(self.folder.glob("*.part")), [])

    def test_learning_in_the_job(self):
        jobs = write_lines(self.folder / "jobs.jsonl", [dict(prompt=prompt) for prompt in self.approved] +
                           [dict(prompt=prompt, outside=True) for prompt in CHAT_PROMPTS])
        spec = dict(mode="learn", model=self.name, adapter=self.adapter, jobs=jobs, write=str(self.folder / "again"),
                    batch=64)
        saved = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = gate.run(spec, [], lambda report: saved.append(json.loads(json.dumps(report))))
        report = gate.final(saved[-1], JOB)
        self.assertEqual((code, report["exit_code"], saved[0]["outcome"]), (0, 0, "running"), report["text"])
        self.assertEqual(report["tests"], self.tests)  # the same files give the same gate
        self.assertTrue(report["text"].startswith("THE GATE WORKS"))
        first, second = (gate.Gate.load(self.folder / name).numbers for name in ("gate", "again"))
        self.assertTrue(all(torch.equal(first[name], second[name]) for name in first))

    def use(self, name, answer, rows=5, job="job7"):
        """An answering job whose gate answers with answer(prompts). Two prompts are answered between two savings."""
        folder = self.folder / name
        folder.mkdir(exist_ok=True)
        prompts = write_lines(folder / "prompts.jsonl", [dict(prompt=f"p{i}") for i in range(rows)])
        spec = dict(mode="use", gate="", prompts=prompts, out=str(folder / "answers.jsonl"), new=4, batch=1)
        pretend = type("Pretend", (), dict(answer=staticmethod(lambda some, new, batch: answer(some))))
        saved = []
        with patch.object(gate.Gate, "load", return_value=pretend), patch.object(gate, "CHUNK", 2), \
                patch.dict(os.environ, NOONA_JOB_ID=job), contextlib.redirect_stdout(io.StringIO()):
            try:
                code = gate.run(spec, [], lambda report: saved.append(json.loads(json.dumps(report))))
            except (RuntimeError, SystemExit):  # the end of the job
                code = 1
        ended = dict(JOB, state="failed" if code else "succeeded", reason="exit code 1")
        return folder, code, gate.final(saved[-1], ended)

    @staticmethod
    def closed(prompts):
        return [dict(answer="x", answered_by="original", why=gate.CLOSED) for _ in prompts]

    def files(self, folder):
        return sorted(path.name for path in folder.iterdir())

    def test_two_jobs_with_the_same_out(self):
        """The second one runs while the first is at work. Each has its own file, and neither loses an answer."""
        inner = []

        def answer(prompts):
            if not inner:
                inner.append(None)
                inner[0] = self.use("two", self.closed, job="job8")
            return self.closed(prompts)
        folder, code, report = self.use("two", answer)
        self.assertEqual(inner[0][1], 0)
        self.assertEqual((code, report["exit_code"], report["outcome"]), (4, 4, "failed"))
        self.assertIn("was written by somebody else in the meantime", report["text"])
        self.assertIn(f"5 of 5 answers are finished: {folder}/answers.jsonl.job7.part", report["text"])
        self.assertEqual(self.files(folder), ["answers.jsonl", "answers.jsonl.job7.part", "prompts.jsonl"])
        for name in ("answers.jsonl", "answers.jsonl.job7.part"):
            self.assertEqual(len(chat.read_lines(folder / name)), 5)

    def test_a_file_that_is_there_is_never_written_to(self):
        (self.folder / "there").mkdir()
        victim = self.folder / "there" / "answers.jsonl.job7.part"
        victim.write_text("mine")
        folder, code, report = self.use("there", self.closed)
        self.assertEqual((code, victim.read_text()), (4, "mine"))
        self.assertIn("NO RESULT", report["text"])

    def test_a_job_that_breaks_off(self):
        for error in (RuntimeError("out of memory"), SystemExit(143), OSError("No space left on device")):
            for finished in (0, 2):
                calls = []

                def answer(prompts):
                    calls.append(1)
                    if len(calls) > finished / 2:
                        raise error
                    return self.closed(prompts)
                name = f"breaks-{type(error).__name__}-{finished}"
                with self.subTest(name):
                    folder, code, report = self.use(name, answer)
                    self.assertEqual(report["exit_code"], 4)
                    part = ["answers.jsonl.job7.part"] if finished else []  # nothing in it: nothing is left behind
                    self.assertEqual(self.files(folder), [*part, "prompts.jsonl"])
                    self.assertEqual("2 of 5 answers are finished" in report["text"], bool(finished))

    def test_a_gate_that_cannot_be_saved(self):
        jobs = write_lines(self.folder / "jobs2.jsonl", [dict(prompt=prompt) for prompt in self.approved])
        spec = dict(mode="learn", model=self.name, adapter=self.adapter, jobs=jobs, write=str(self.folder / "full"),
                    batch=64)

        def save(folder):
            (folder / gate.NUMBERS).write_text("half")
            raise RuntimeError("No space left on device")
        broken = type("Broken", (), dict(save=staticmethod(save)))
        saved = []
        with patch.object(gate, "learn", return_value=(broken, self.tests)), contextlib.redirect_stdout(io.StringIO()):
            code = gate.run(spec, [], saved.append)
        report = gate.final(saved[-1], JOB)
        self.assertEqual((code, report["exit_code"]), (4, 4))
        self.assertTrue(report["text"].startswith("THE GATE WAS NOT SAVED: "))
        self.assertIn(gate.opened(self.tests["approved"]), report["text"])
        self.assertEqual(list(self.folder.glob("full*")), [])

    def test_a_job_that_cannot_start(self):
        saved = []
        spec = dict(mode="use", gate="/no/such", prompts=write_lines(self.folder / "p.jsonl", [dict(prompt="a")]),
                    out=str(self.folder / "never.jsonl"), new=4, batch=1)
        self.assertEqual(gate.run(spec, [], saved.append), 4)
        self.assertIn("NO RESULT: /no/such is not a gate", gate.final(saved[-1], JOB)["text"])


if __name__ == "__main__":
    unittest.main()
