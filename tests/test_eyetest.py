"""Planted faults and clean models, on the CPU. Skipped without PyTorch: gpuq itself does not need it."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
INSIDE = Path(__file__).resolve().parents[1] / "gpuqueue" / "features" / "inside"
sys.path.insert(0, str(INSIDE))
try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    import gpuq_eyetest as eyetest
    torch.set_num_threads(2)
except ImportError:
    torch = None
    nn = None
Module = nn.Module if nn else object


class Text(Module):
    def __init__(self, ahead=0, window=None, use_mask=True, split=True, mix_rows=False, pooled=None, drop=0.0, seep=0.0, regroup=False):
        super().__init__()
        self.embed, self.place = nn.Embedding(50, 16), nn.Embedding(256, 16)
        self.qkv, self.out = nn.Linear(16, 48), nn.Linear(16, 50)
        self.o = dict(ahead=ahead, window=window, use_mask=use_mask, split=split, mix=mix_rows, pooled=pooled, drop=drop, seep=seep, regroup=regroup)

    def forward(self, input_ids, attention_mask=None, position_ids=None, labels=None):
        o, length = self.o, input_ids.shape[1]
        at = torch.arange(length)
        x = self.embed(input_ids) + self.place(at)
        allowed = at[None] <= at[:, None] + o["ahead"]
        if o["window"]:
            allowed = allowed & (at[None] > at[:, None] - o["window"])
        allowed = allowed[None].expand(len(x), -1, -1)
        if attention_mask is not None and o["use_mask"]:
            allowed = allowed & attention_mask.bool()[:, None]
        if position_ids is not None and o["split"]:
            document = (position_ids == 0).cumsum(1)
            allowed = allowed & (document[:, None] == document[:, :, None])
        allowed = allowed | torch.eye(length, dtype=torch.bool)
        q, k, v = self.qkv(F.dropout(x, o["drop"], self.training)).chunk(3, -1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        if o["mix"]:
            x = x - x.mean(0, keepdim=True)
        if o["pooled"]:
            return self.out(x[:, :o["pooled"]].mean(1))
        if o["regroup"]:  # a sum whose order depends on the other rows: the same value up to rounding
            order = input_ids[0].argsort()
            x = x + (x[:, :, None] * torch.linspace(0.1, 0.9, length)[:, None])[:, :, order].sum(2) / length
        return dict(loss=None, logits=self.out(x) + o["seep"] * input_ids.sum())


class Image(Module):
    def __init__(self, resize=None, antialias=False, crop=0, channels=3, norm=False):
        super().__init__()
        self.conv, self.norm, self.head = nn.Conv2d(3, 8, 3, 2, 1), nn.BatchNorm2d(8) if norm else nn.Identity(), nn.Linear(8, 5)
        self.resize, self.antialias, self.crop, self.channels = resize, antialias, crop, channels

    def forward(self, x):
        if self.crop:
            x = x[..., self.crop:-self.crop, self.crop:-self.crop]
        if self.channels < 3:
            x = torch.cat([x[:, :self.channels], torch.zeros_like(x[:, self.channels:])], 1)
        if self.resize:
            x = F.interpolate(x, self.resize, mode="bilinear", antialias=self.antialias)
        return self.head(F.max_pool2d(self.norm(self.conv(x)), 2).tanh().mean((2, 3)))


@unittest.skipUnless(torch, "needs PyTorch")
class LookTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.ids = torch.randint(0, 50, (6, 48))
        self.images = torch.randn(4, 3, 96, 96)

    def look(self, model, *args, **kwargs):
        report = eyetest.look(torch, model.eval() if not kwargs.pop("train", False) else model.train(), args, kwargs)
        return {f["kind"]: f for f in report["findings"]}, report

    def test_clean_text_model(self):
        found, report = self.look(Text(), self.ids)
        self.assertEqual({f["level"] for f in found.values()}, {"fact"})
        self.assertEqual(found["reach"]["reach"], 47)
        self.assertTrue(report["repeatable"])

    def test_one_token_of_future_is_enough(self):
        self.assertEqual(self.look(Text(ahead=1), self.ids)[0]["future"]["level"], "problem")

    def test_a_leak_as_small_as_rounding_is_told_from_rounding(self):
        for model, level in ((Text(seep=1e-9), "problem"), (Text(regroup=True), "fact"), (Text(seep=1e-3), "problem")):
            found, report = self.look(model, self.ids)
            self.assertEqual(found["neighbours"]["level"], level)
        moved = self.changed(Text(regroup=True))
        self.assertGreater(moved, 0)  # the case is not empty: this model does move in the last bits

    def changed(self, model):
        other = self.ids.clone()
        other[0] = other[0].flip(0)
        with torch.no_grad():
            return float((model(self.ids)["logits"] - model(other)["logits"])[1:].abs().max())

    def test_in_doubt_it_says_so(self):
        with patch.object(eyetest, "LARGEST_COPY", 0):
            found, report = self.look(Text(seep=1e-9), self.ids)
        self.assertEqual(found["neighbours"]["level"], "fact")
        self.assertTrue(any("Undecided" in line for line in eyetest.show(report)))

    def test_a_last_layer_still_at_zero(self):
        model = Image()
        nn.init.zeros_(model.head.weight)
        found, _ = self.look(model, self.images)
        self.assertEqual(list(found), ["no effect"])

    def test_window_is_measured_exactly(self):
        for window in (2, 5, 17, 40):
            with self.subTest(window):
                self.assertEqual(self.look(Text(window=window), self.ids)[0]["reach"]["reach"], window - 1)

    def test_padding(self):
        mask = torch.ones_like(self.ids)
        mask[1:4, :20] = 0
        found, _ = self.look(Text(use_mask=False), input_ids=self.ids, attention_mask=mask)
        self.assertEqual(found["padding"]["level"], "problem")
        found, _ = self.look(Text(), input_ids=self.ids, attention_mask=mask)
        self.assertEqual(found["padding"]["level"], "fact")
        self.assertAlmostEqual(found["padding share"]["share"], 60 / (4 * 48))

    def test_packed_documents(self):
        places = torch.cat([torch.arange(20), torch.arange(28)]).expand_as(self.ids)
        for split, level in ((False, "problem"), (True, "fact")):
            found, _ = self.look(Text(split=split), input_ids=self.ids, position_ids=places)
            self.assertEqual(found["documents"]["level"], level)

    def test_padding_is_not_a_document_and_leaks_are_found_both_ways(self):
        places = torch.cat([torch.zeros(4, dtype=torch.long), torch.arange(44)]).expand_as(self.ids)
        mask = torch.ones_like(self.ids)
        mask[:, :4] = 0
        self.assertNotIn("documents", self.look(Text(), input_ids=self.ids, attention_mask=mask, position_ids=places)[0])
        two = torch.cat([torch.arange(20), torch.arange(28)]).expand_as(self.ids)
        self.assertEqual(self.look(Text(split=False, ahead=9), input_ids=self.ids, position_ids=two)[0]["documents"]["level"], "problem")

    def test_only_tokens_of_the_batch_are_tried(self):
        ids = torch.where(self.ids > 24, torch.tensor(49), torch.tensor(3))
        seen = set()

        class Picky(Text):
            def forward(self, input_ids, **more):
                seen.update(input_ids.unique().tolist())
                return super().forward(input_ids, **more)
        self.look(Picky(), ids)
        self.assertEqual(seen, {3, 49})

    def test_a_model_that_writes_into_its_input_does_not_spoil_the_batch(self):
        class Writer(Image):
            def forward(self, x):
                return super().forward(x.mul_(1.0).add_(1.0))
        before = self.images.clone()
        self.look(Writer(), self.images)
        self.assertTrue(torch.equal(before, self.images))

    def test_word_vectors_with_a_largest_length_stay_as_they_are(self):
        """Such a table cuts the vectors it hands out, for good. A look asks for words the program did not use."""
        class Cut(Text):
            def __init__(self):
                super().__init__()
                table = next(m for m in self.modules() if isinstance(m, nn.Embedding))
                table.max_norm = 0.01
        model = Cut()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        self.look(model, torch.full((2, 32), 7))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_rows_that_mix(self):
        self.assertEqual(self.look(Text(mix_rows=True), self.ids)[0]["neighbours"]["level"], "problem")
        self.assertEqual(self.look(Image(norm=True), self.images)[0]["neighbours"]["level"], "fact")
        self.assertIn("Normal for batch norm", self.look(Image(norm=True), self.images, train=True)[0]["neighbours"]["text"])

    def test_classifier_that_reads_only_the_start(self):
        found, _ = self.look(Text(pooled=10), self.ids)
        self.assertIn("second half", found["blind half"]["text"])

    def test_skipped_pixels(self):
        found, _ = self.look(Image(resize=24), self.images)
        self.assertAlmostEqual(found["pixels"]["share"], 0.75)  # of every 4 x 4 pixels, the middle 2 x 2 are read
        self.assertEqual(found["pixels"]["level"], "waste")
        self.assertEqual(self.look(Image(resize=24, antialias=True), self.images)[0]["pixels"]["level"], "fact")

    def test_cropped_border_and_dead_channel(self):
        found, _ = self.look(Image(crop=16), self.images)
        self.assertAlmostEqual(found["pixels"]["share"], 1 - (64 / 96) ** 2)
        self.assertIn("64 x 64 of 96 x 96", found["pixels"]["text"])
        self.assertIn("3rd", self.look(Image(channels=2), self.images)[0]["channels"]["text"])

    def test_max_pooling_is_not_called_blind(self):
        """Most pixels have no gradient at one moment there, and still can matter."""
        self.assertEqual(self.look(Image(), self.images)[0]["pixels"]["share"], 0.0)

    def test_dropout_does_not_look_like_a_leak(self):
        found, _ = self.look(Text(drop=0.5), self.ids, train=True)
        self.assertEqual({f["level"] for f in found.values()}, {"fact"})

    def test_other_inputs_are_left_alone(self):
        self.assertIsNone(eyetest.look(torch, nn.Sequential(nn.Linear(4, 4)), (torch.randn(2, 4),), {}))


TRAINING = """
import sys, torch, torch.nn as nn
from tests.test_eyetest import Image, Text
torch.manual_seed(3)
model = Image(resize=24, norm=True) if sys.argv[1] == "image" else Text(drop=0.3)
data = torch.randn(4, 3, 96, 96) if sys.argv[1] == "image" else torch.randint(0, 50, (4, 48))
opt = torch.optim.AdamW(model.parameters())
for _ in range(12):
    out = model(data)
    loss = (out if torch.is_tensor(out) else out["logits"]).square().mean()
    opt.zero_grad(); loss.backward(); opt.step()
print(float(sum(v.double().sum() for v in model.state_dict().values())).hex(), torch.rand(1).item(), nn.Module.__call__.__name__)
"""


@unittest.skipUnless(torch, "needs PyTorch")
class HookTests(unittest.TestCase):
    def run_program(self, code, *args, eyes=True, extra=""):
        root = str(INSIDE.parents[2])
        path = os.pathsep.join(([str(INSIDE)] if eyes else []) + ([extra] if extra else []) + [root])
        return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, cwd=root, timeout=100,
                              env=dict(os.environ, PYTHONPATH=path, CUDA_VISIBLE_DEVICES=""))

    def test_training_ends_in_exactly_the_same_weights(self):
        cases = (("image", "75% of the pixels"), ("text", "No answer changed when later tokens did"))
        with ThreadPoolExecutor(4) as pool:
            runs = {(kind, eyes): pool.submit(self.run_program, TRAINING, kind, eyes=eyes)
                    for kind, _ in cases for eyes in (False, True)}
        for kind, words in cases:
            with self.subTest(kind):
                bare, seen = runs[kind, False].result(), runs[kind, True].result()
                self.assertIn(words, seen.stderr)
                self.assertNotIn("[eyetest]", bare.stderr)
                self.assertEqual(bare.stdout.split()[:2], seen.stdout.split()[:2])
                self.assertEqual(seen.stderr.count("[eyetest] What"), 1)
                self.assertIn("training mode", seen.stderr)

    def test_a_model_it_cannot_examine_still_runs(self):
        code = ("import torch\nclass M(torch.nn.Module):\n def __init__(s):\n  super().__init__(); s.a=torch.nn.Linear(2,2); s.n=0\n"
                " def forward(s, x):\n  s.n+=1\n  if torch.is_grad_enabled() is False: raise RuntimeError('odd')\n  return x\n"
                "print(M().eval()(torch.ones(2, 5, dtype=torch.long)).sum().item())")
        done = self.run_program(code)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "10"))
        self.assertIn("could not be examined: RuntimeError: odd", done.stderr)

    def test_a_short_training_says_why_there_is_no_report(self):
        done = self.run_program(TRAINING.replace("range(12)", "range(3)"), "text")
        self.assertEqual(done.returncode, 0)
        self.assertIn("ended before call 10", done.stderr)

    def test_programs_without_torch_and_the_users_own_sitecustomize(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "sitecustomize.py").write_text("print('mine')\n")
            done = self.run_program("import sys; print('torch' in sys.modules)", extra=folder)
        self.assertEqual((done.stdout.split(), done.stderr), (["mine", "False"], ""))


if __name__ == "__main__":
    unittest.main()
