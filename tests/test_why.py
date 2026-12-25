"""gpuq why: the cause finder against pretend models whose rules are known, and the whole way through the queue."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_receipts
from gpuqueue.features import why
from gpuqueue.features.why import build, find_cause, luck, split

PARTS = [("rules", "system", "Be kind. Be short."), ("a", "user", "Alpha is here. Sun."),
         ("b", "user", "Beta is here. Moon."), ("c", "user", "Gamma is here. Star."), ("question", "user", "Well?")]


def world(rule):
    """rule(text) -> True if the pretend model answers rightly."""
    return lambda chats: ["yes" if rule(" ".join(m["content"] for m in chat)) else "no" for chat in chats]


class CauseTests(unittest.TestCase):
    def find(self, rule):
        return find_cause(PARTS, world(rule), lambda answer: answer == "yes")

    def test_one_culprit_and_its_sentence(self):
        found = self.find(lambda text: "Beta" not in text)
        self.assertEqual(found["cause"], ["b"])
        self.assertEqual([sentence for _, _, sentence in found["sentences"]], ["Beta is here."])

    def test_two_say_the_same(self):
        self.assertEqual(set(self.find(lambda text: "Alpha" not in text and "Gamma" not in text)["cause"]), {"a", "c"})

    def test_a_needed_part_is_not_accused(self):
        found = self.find(lambda text: "Beta" not in text and "Alpha" in text)
        self.assertEqual((found["cause"], found["vital"]), (["b"], ["a"]))

    def test_right_answer_has_no_cause(self):
        found = self.find(lambda text: True)
        self.assertEqual((found["cause"], found["note"]), ([], "the answer is right when it is asked again"))

    def test_always_wrong_has_no_cause(self):
        found = self.find(lambda text: False)
        self.assertEqual((found["cause"], found["note"]), ([], "nothing makes a clear difference"))

    def test_pure_luck_has_no_cause(self):
        full = "Be kind. Be short. Alpha is here. Sun.\n\nBeta is here. Moon.\n\nGamma is here. Star.\n\nWell?"
        for seed in "abcdefgh":
            found = self.find(lambda text: text != full and hashlib.md5((seed + text).encode()).digest()[0] % 2 == 0)
            self.assertEqual(found["cause"], [], found)
            self.assertGreater(found["reruns"], 1)


class PartsTests(unittest.TestCase):
    def test_build(self):
        self.assertEqual([message["role"] for message in build(PARTS)], ["system", "user"])
        self.assertNotIn("Beta", build(PARTS, off=("b",))[1]["content"])
        self.assertNotIn("Moon", build(PARTS, cut=(("b", 1),))[1]["content"])
        orders = [build(PARTS, order=number)[1]["content"] for number in range(5)]
        self.assertTrue(all(text.endswith("Well?") for text in orders))
        self.assertGreater(len(set(orders)), 1)

    def test_split_and_join(self):
        class Tokenizer:
            all_special_tokens = ["<|im_start|>", "<|im_end|>"]
        text = ("<|im_start|>system\nBe kind.\n\nBe short always.<|im_end|>\n<|im_start|>user\nFirst paper here.\n\n"
                "Second paper here.\n\nWhat now, friend?<|im_end|>\n<|im_start|>assistant\n")
        parts, join = split(Tokenizer(), text)
        self.assertEqual([part[2] for part in parts], ["Be kind.", "Be short always.", "First paper here.",
                                                       "Second paper here.", "What now, friend?"])
        self.assertEqual(join(build(parts)), text)
        gone = join(build(parts, off=(parts[2][0],)))
        self.assertNotIn("First", gone)
        self.assertTrue(gone.endswith("What now, friend?<|im_end|>\n<|im_start|>assistant\n"))

        def bare(text):
            return sorted(text.replace("<|", " <|").replace("|>", "|> ").split())
        for number in range(5):
            mixed = join(build(parts, order=number))
            self.assertEqual(bare(mixed), bare(text))
            self.assertLess(mixed.index("kind"), mixed.index("paper"))

    def test_luck(self):
        self.assertAlmostEqual(luck(3, 0, 0, 3), 1 / 20)
        self.assertAlmostEqual(luck(0, 3, 3, 0), 1.0)


class ReportTests(unittest.TestCase):
    def report(self, found, **changes):
        facts = dict(answer="x", served="The kettle costs 67.", served_right=False, again=dict(wrong=""),
                     dice=dict(right=0, of=16), found=found, differences=[], problem="", done=True)
        report = why.final(dict(facts, **changes), dict(id="j", state="succeeded", reason=""))
        return report["exit_code"], report["text"]

    def test_cause(self):
        found = dict(cause=["2: Stock.", "5: Note."], sentences=[("2: Stock.", 1, "It costs 67.")], note="", reruns=112)
        self.assertEqual(self.report(found), (0, """The served answer: 'The kettle costs 67.' (wrong)
Computed again from the receipt: every bit the same
The same question with other dice: right 0 of 16 times
112 reruns, with things left out at random
THE CAUSE: 2: Stock. AND 5: Note.
   the sentence: It costs 67."""))

    def test_no_cause(self):
        found = dict(cause=[], sentences=[], note="nothing makes a clear difference", reruns=9)
        code, text = self.report(found, dice=None)
        self.assertEqual(code, 3)
        self.assertIn("NO CAUSE NAMED: nothing makes a clear difference", text)
        self.assertNotIn("dice", text)

    def test_an_answer_that_was_not_reproduced(self):
        code, text = self.report(None, again=dict(wrong="NOT the same: other words"), dice=None)
        self.assertEqual(code, 4)
        self.assertIn("NOT TESTED: the served answer was not reproduced, so nothing is said about its cause", text)

    def test_nothing_came_of_it(self):
        code, text = self.report(None, problem="ValueError: too small", served=None, again=None, dice=None)
        self.assertEqual(code, 4)
        self.assertIn("COULD NOT BE TESTED: ValueError: too small", text)


@unittest.skipIf(test_receipts.torch is None, "needs PyTorch")
class WholePathTests(test_receipts.Queue, unittest.TestCase):
    def test_the_old_price(self):
        """Customer "kettle" was told 67. The part and the sentence with the old price must be named."""
        server, _ = self.serve()
        code, text, err = self.gpuq("why", server, "kettle", "--good", r"\b48\b")
        self.assertEqual(code, 0, text + err)
        for line in ("The served answer: 'The kettle costs 67.' (wrong)",
                     "Computed again from the receipt: every bit the same",
                     "The same question with other dice: right 0 of 16 times",
                     "THE CAUSE: 2: Returns are free. Correction, the",
                     "the sentence: Correction, the kettle costs 67."):
            self.assertIn(line, text)
        job = err.split("submitted ")[1].split()[0]
        code, shown, _ = self.gpuq("report", job)
        self.assertEqual(code, 0)
        self.assertIn(shown.strip(), text)
        found = json.loads(self.gpuq("report", job, "--json")[1])["why"]["found"]
        self.assertEqual([name[0] for name in found["scores"]], ["1", "2", "3", "4", "5"])  # never the question itself
        code, text, _ = self.gpuq("why", server, "kettle", "--bad", "48")
        self.assertEqual(code, 3)
        self.assertIn("NO CAUSE NAMED: the answer is right when it is asked again", text)
        lines = [json.loads(line) for line in
                 (Path(self.home) / "jobs" / server / "receipts.jsonl").read_text().splitlines()]
        next(line for line in lines if line.get("name") == "kettle")["answer"][3] += 1
        (self.folder / "forged.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        code, text, _ = self.gpuq("why", "forged.jsonl", "kettle", "--good", "48", "--gpu-share", "100",
                                  "--gpu-gb", "20", "--gb", "2")
        self.assertEqual(code, 4)
        self.assertIn("NOT TESTED: the served answer was not reproduced", text)
        self.assertNotIn("reruns", text)
        self.assertNotIn("Asking again", text)


if __name__ == "__main__":
    unittest.main()
