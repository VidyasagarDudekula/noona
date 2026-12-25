"""The LLM questions against small models whose right answers are known. CPU only; skipped without PyTorch."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "noona" / "features" / "inside"))
import noona_insights as insights
try:
    import torch
    torch.set_num_threads(2)
except ImportError:
    torch = None


class BudgetTests(unittest.TestCase):
    """The extra work of a look stays within what the job declared. A made-up card of 24 GiB."""
    def fractions(self, budget, reserved_gb=0.0, fail=False):
        from types import SimpleNamespace
        from noona_budget import GIB, within_budget
        said = []
        card = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True, current_device=lambda: 0,
                               get_device_properties=lambda d: SimpleNamespace(total_memory=24 * GIB),
                               memory_reserved=lambda: reserved_gb * GIB, set_per_process_memory_fraction=said.append)
        with patch.dict(os.environ, {"NOONA_GPU_GB": budget}):
            with contextlib.suppress(MemoryError), within_budget(SimpleNamespace(cuda=card)):
                if fail:
                    raise MemoryError
        return [round(x * 24, 2) for x in said]

    def test_limit_and_back(self):
        self.assertEqual(self.fractions("10"), [9.4, 24])
        self.assertEqual(self.fractions("10", fail=True), [9.4, 24])

    def test_never_below_what_the_program_already_holds(self):
        self.assertEqual(self.fractions("10", reserved_gb=11), [11, 24])

    def test_a_limit_the_program_set_itself_comes_back(self):
        from types import SimpleNamespace
        import noona_budget
        said = []
        card = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True, current_device=lambda: 0,
                               get_device_properties=lambda d: SimpleNamespace(total_memory=24 * noona_budget.GIB),
                               memory_reserved=lambda: 0, set_per_process_memory_fraction=lambda share, card=None: said.append(share))
        torch_ = SimpleNamespace(cuda=card)
        with patch.dict(noona_budget.own_limit, clear=True), patch.dict(os.environ, {"NOONA_GPU_GB": "10"}):
            noona_budget.remember_limits(torch_)
            card.set_per_process_memory_fraction(0.25)
            with noona_budget.within_budget(torch_):
                pass
            with noona_budget.within_budget(torch_):  # its own small limit counts, and is still known the second time
                pass
        self.assertEqual(said, [0.25] * 5)

    def test_without_a_declaration_nothing_is_limited(self):
        self.assertEqual(self.fractions(""), [])


class CountingTests(unittest.TestCase):
    def test_lookup_steps(self):
        prompt = list(range(100, 140))
        self.assertEqual(insights.lookup_steps(prompt, [1, 2, 3, 4, 5]), 5)  # nothing to copy: one step per token
        copied = prompt[10:40]  # one step finds the place (100+10 occurs), then 10 guessed + 1 per step
        self.assertLessEqual(insights.lookup_steps(prompt, copied), 5)

    def test_lookup_steps_against_a_plain_search(self):
        import random
        rng = random.Random(4)
        for _ in range(60):
            prompt, answer = [rng.randrange(4) for _ in range(30)], [rng.randrange(4) for _ in range(25)]
            for ahead, ngram in ((3, 1), (10, 2), (5, 3)):
                text, at, steps = prompt + answer, 30, 0
                while at < 55:
                    guess = []
                    for size in range(ngram, 0, -1):
                        start = next((i for i in range(at - size) if text[i:i + size] == text[at - size:at]), None)
                        if start is not None:
                            guess = text[start + size:min(start + size + ahead, at)]
                            break
                    right = 0
                    while right < len(guess) and at + right < 55 and text[at + right] == guess[right]:
                        right += 1
                    at, steps = at + right + 1, steps + 1
                self.assertEqual(insights.lookup_steps(prompt, answer, ahead, ngram), steps)

    def test_repeated_prefixes(self):
        got = insights.repeated([[1, 2, 3, 4], [1, 2, 3, 9], [7, 2, 3, 4], [1, 2, 3, 9]])
        self.assertEqual((got["again"], got["total"]), (3 + 4, 16))  # the third shares words but no start

    def test_smallest_prompt_is_minimal(self):
        class Fake:
            """Answers right exactly when lines 3, 11 and 12 are all there."""
            def same(self, prompt, answer):  # noqa
                return {3, 11, 12, 19} <= set(prompt)
        found = insights.smallest_prompt(Fake(), [[i] for i in range(20)], [0])
        self.assertEqual(found["kept"], [3, 11, 12, 19])  # 19: the question, always kept
        self.assertTrue(found["minimal"])

        class OneLine:
            """Line 7 is enough, but only if the block 0-9 goes in one piece or not at all: taking away blocks gets stuck."""
            def same(self, prompt, answer):
                return prompt == [7, 19] or len(prompt) > 9 and 7 in prompt
        self.assertEqual(insights.smallest_prompt(OneLine(), [[i] for i in range(20)], [0])["kept"], [7, 19])


try:
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:
    LlamaConfig = None


@unittest.skipUnless(torch and LlamaConfig, "needs transformers")
class RealGenerationTests(unittest.TestCase):
    """A real Hugging Face model with random weights, real generate() with its cache."""
    def setUp(self):
        torch.manual_seed(1)
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=90, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                                  num_key_value_heads=2, eos_token_id=None, bos_token_id=1, pad_token_id=0)).eval()
        self.m = insights.Model(torch, self.model)
        self.prompt = torch.randint(5, 90, (60,)).tolist()

    def test_hiding_nothing_changes_nothing_and_hiding_the_text_does(self):
        with torch.no_grad():
            plain = self.m.generate([self.prompt], 20)[0]
            with insights.Seeing(self.m, [None] * 3):
                self.assertEqual(self.m.generate([self.prompt], 20)[0], plain)
            blind = [lambda asking, seen: (asking < 50) | (seen >= 50)] * 3
            with insights.Seeing(self.m, blind):
                hidden = self.m.generate([self.prompt], 20)[0]
                self.assertEqual(self.m.same(self.prompt, hidden[0]), True)  # the quick check agrees with real generation
            self.assertNotEqual(hidden, plain)
            self.assertEqual(self.m.generate([self.prompt], 20)[0], plain)  # and nothing stays behind

    def test_a_cache_that_is_really_cut_agrees_with_hiding(self):
        first = 4
        keep = sorted(set(range(first)) | set(range(20, 30)))
        rules = [lambda asking, seen: (asking < 50) | (seen >= 50) | (seen < first) | ((seen >= 20) & (seen < 30))] * 3
        with torch.no_grad():
            with insights.Seeing(self.m, rules):
                hidden = self.m.generate([self.prompt], 20)[0][0]
            same, whole, left = insights.trimmed(self.m, self.prompt, 50, [keep] * 3, hidden)
            self.assertTrue(same)
            self.assertAlmostEqual(left / whole, len(keep) / 50)
            plain = self.m.generate([self.prompt], 20)[0][0]
            self.assertTrue(insights.trimmed(self.m, self.prompt, 50, [list(range(50))] * 3, plain)[0])  # nothing cut: the plain answer
            self.assertFalse(insights.trimmed(self.m, self.prompt, 50, [keep] * 3, plain)[0])

    def test_the_dice_of_the_program_stay_as_they_are(self):
        import transformers.generation.utils as generation
        def roll(look):
            original = generation.GenerationMixin.generate
            torch.manual_seed(5)
            try:
                if look:
                    with patch.object(insights.atexit, "register"):
                        insights.install(torch, generation)
                with contextlib.redirect_stderr(io.StringIO()), patch.object(insights, "ENOUGH", 8):
                    for start in (0, 20):
                        self.model.generate(torch.tensor([self.prompt[start:start + 40]]), max_new_tokens=8, do_sample=False)
                return torch.rand(3).tolist()
            finally:
                generation.GenerationMixin.generate = original
        looked = []
        real = insights.examine
        with patch.object(insights, "examine", lambda *a: looked.append(1) or insights.speed_limit(insights.Model(a[0], a[1]))):
            self.assertEqual(roll(False), roll(True))
        self.assertEqual(looked, [1])

    def test_only_plain_greedy_generation_is_recorded(self):
        import transformers.generation.utils as generation
        original = generation.GenerationMixin.generate
        asked = []
        with patch.object(insights, "examine", lambda torch_, model, tokenizer, records: asked.append(records) or {}), \
                patch.object(insights.atexit, "register"), contextlib.redirect_stderr(io.StringIO()):
            try:
                insights.install(torch, generation)
                text = torch.tensor([self.prompt])
                for odd in (dict(num_beams=2), dict(do_sample=True), dict(repetition_penalty=1.2)):
                    for _ in range(3):
                        self.model.generate(input_ids=text, max_new_tokens=100, **odd)
                self.assertEqual(asked, [])
                for _ in range(2):
                    self.model.generate(input_ids=text, max_new_tokens=100, do_sample=False)
            finally:
                generation.GenerationMixin.generate = original
        self.assertEqual([len(r) for r in asked], [2])
        self.assertEqual(asked[0][0][0], self.prompt)

    def test_prompts_of_different_length_in_one_batch(self):
        with torch.no_grad():
            alone = [self.m.generate([p], 12)[0][0] for p in (self.prompt, self.prompt[:37])]
            self.assertEqual(self.m.generate([self.prompt, self.prompt[:37]], 12)[0], alone)

    def test_the_quick_check_agrees_with_generation_under_a_repetition_penalty(self):
        self.model.generation_config.repetition_penalty = 1.3
        m = insights.Model(torch, self.model)
        with torch.no_grad():
            answer = m.generate([self.prompt], 25)[0][0]
            self.assertTrue(m.same(self.prompt, answer))
            m.penalty = 1.0
            self.assertFalse(m.same(self.prompt, answer))


class ReportTests(unittest.TestCase):
    def test_every_finding_has_words(self):
        found = {
            "free seats": dict(seats=16, step_ms=[(1, 20.0), (16, 21.0)], batch=32, gain=11.5, slack=1.15, equal=30),
            "smallest prompt": dict(each=[dict(kept_tokens=41, tokens=2627, kept=[1, 2], pieces=196, minimal=True, text=["a line\n"], answer="yes")]),
            "copy meter": dict(gain=2.0, same=1, runs=[1, 2], ahead=20, ngram=2),
            "where it reads": dict(each=[dict(reading=[1], layers=3, document=100, needed=[4], lines=9, kept=0.02, whole_mb=10.0, left_mb=0.2, text=["x"], answer="y", generated_same=True)]),
            "speed limit": dict(weights_gb=3.1, limit=284.0, got=54.0, share=0.19), "decided early": dict(mean=22, layers=28),
            "repeated": dict(share=0.44, again=44, total=100), "saved prefix": dict(gain=1.5)}
        text = "\n".join(insights.tell(found))
        for word in ("FREE SEATS", "PROMPT DIET", "1 changed by rounding", "·█·", "98.0% of its attention memory", "SPEED ROOM", "DECIDED EARLY", "1.5 times"):
            self.assertIn(word, text)
        self.assertEqual(insights.tell({"copy meter": dict(error="E: broken")}), ["(copy meter: not measured, E: broken)"])


if __name__ == "__main__":
    unittest.main()
