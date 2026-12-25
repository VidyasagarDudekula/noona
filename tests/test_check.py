"""noona check against small training scripts whose mistakes are known, and against right ones. CPU only.
Model and tokenizer are made here, from the rows: nothing is downloaded. Skipped without PyTorch and transformers."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from noona.features import check  # noqa: E402
from tests import test_duel  # noqa: E402  (module only: its queue without systemd and GPU)
try:
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import (Gemma2Config, Gemma2ForCausalLM, GraniteConfig, GraniteForCausalLM, LlamaConfig,
                              LlamaForCausalLM, PreTrainedTokenizerFast)
    from noona.features import check_watch
    torch.set_num_threads(2)
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
JOB = dict(model="model", rows="rows.jsonl", train_on="answers", max_length=200, accumulate=2, steps=4, lr=0.001,
           warmup=1, schedule="linear", trainable="all", weight_decay=0.0)
TEMPLATE = ("{{ bos_token }}{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}{{ eos_token }}\n{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")

# An ordinary training loop. Its second argument plants one mistake, or picks an unusual but right way to do it.
TRAIN = '''
import json, sys
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
import neighbour

job, way = json.load(open(sys.argv[1])), sys.argv[2]
torch.manual_seed(1)
if "device" in job:
    torch.set_default_device(job["device"])
tok = AutoTokenizer.from_pretrained(neighbour.FOLDER + "/" + job["model"])
model = AutoModelForCausalLM.from_pretrained(neighbour.FOLDER + "/" + job["model"]).to(job.get("device", "cpu"))
rows = [json.loads(line)["messages"] for line in open(neighbour.FOLDER + "/rows.jsonl")]
BATCH = 2


def encode(messages):
    ids, train = [], []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        head = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        answer = message["content"]
        if way == "template":
            head = "Question: " + messages[0]["content"] + " Answer: "
        if way == "two bos":
            head = tok.bos_token + head
        if way == "wrong answer":
            answer = "Nobody can say that."
        prompt = tok(head, add_special_tokens=False).input_ids[len(ids):]
        words = tok(answer + tok.eos_token, add_special_tokens=False).input_ids
        if way == "no end":
            words = words[:-1]
        ids += prompt + words
        train += [way == "prompt"] * len(prompt) + [True] * len(words)
        if way == "end not trained":
            train[-1] = False
    kept = min(len(ids), 1000 if way == "too long" else job["max_length"]) - (6 if way == "cut" else 0)
    return ids[:kept], train[:kept]


def pad(rows):
    width = max(len(ids) for ids, _ in rows)
    ids, labels, mask = [], [], []
    for words, train in rows:
        gap = width - len(words)
        label = [word if on else -100 for word, on in zip(words, train)]
        if way == "other words":
            label = [word if word < 0 else (word * 7 + 3) % 500 for word in label]
        if way == "one other word":
            label[train.index(True) + 2] = 400
        if way == "another end token":
            label[-1] = tok.pad_token_id
        filler = [tok.pad_token_id if way == "padding" else -100] * gap
        left = way in OWN_FORWARD
        ids.append([tok.pad_token_id] * gap + words if left else words + [tok.pad_token_id] * gap)
        labels.append(filler + label if left else label + filler)
        mask.append([0] * gap + [1] * len(words) if left else [1] * len(words) + [0] * gap)
    return torch.tensor(ids), torch.tensor(labels), torch.tensor(mask)


def pack(rows):
    """All rows in one sequence. The mask keeps them apart: a word sees only earlier words of its own row."""
    line_end = tok("\\n", add_special_tokens=False).input_ids  # what the template writes after the last turn
    rows = [(words + line_end, train + [False]) for words, train in rows]
    ids = [word for words, _ in rows for word in words]
    labels = [word if on else -100 for words, train in rows for word, on in zip(words, train)]
    places = [place for words, _ in rows for place in range(len(words))]
    if way == "packed, not kept apart":
        return torch.tensor([ids]), torch.tensor([labels]), None, None
    number = torch.tensor([i for i, (words, _) in enumerate(rows) for _ in words])
    seen = (number[:, None] == number[None]).tril()
    mask = torch.zeros(seen.shape).masked_fill(~seen, float("-inf"))[None, None]
    return torch.tensor([ids]), torch.tensor([labels]), torch.tensor([places]), mask


def summed_loss(batch):
    """The cross entropy of all trained words of a micro batch, added up."""
    if way.startswith("packed"):
        ids, labels, places, mask = batch
        scores = model(input_ids=ids, position_ids=places, attention_mask=mask, use_cache=False).logits
        return F.cross_entropy(scores[0, :-1], labels[0, 1:], reduction="sum")
    ids, labels, mask = batch
    if way in OWN_FORWARD:
        return forward_with_loss(ids, labels, mask) if way == "no scores, inner model" else model(ids, labels, mask)
    if way == "last word not fed":
        scores = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1]).logits
        return F.cross_entropy(scores.flatten(0, 1), labels[:, 1:].flatten(), reduction="sum")
    scores = model(input_ids=ids, attention_mask=mask).logits
    shift = {"same word": 0, "word after the next": 2}.get(way, 1)
    return F.cross_entropy(scores[:, :scores.shape[1] - shift].flatten(0, 1), labels[:, shift:].flatten(),
                           reduction="sum")


def forward_with_loss(ids, labels, mask):
    """What some trainers put in place of the model's own forward: it returns the loss and never all scores."""
    places = (mask.cumsum(1) - 1).clamp(min=0)
    hidden = model.model(input_ids=ids, attention_mask=mask, position_ids=places).last_hidden_state
    trained = labels[:, 1:] >= 0
    hidden, target = hidden[:, :-1][trained], labels[:, 1:][trained]
    # "no scores": the score layer never runs. The others run it for the trained places only.
    if way.startswith("no scores"):
        scores = F.linear(hidden, model.lm_head.weight)
    else:
        scores = model.lm_head(input=hidden) if way == "left, by keyword" else model.lm_head(hidden)
    return F.cross_entropy(scores / getattr(model.config, "logits_scaling", 1), target, reduction="sum")


OWN_FORWARD = ("left", "left, by keyword", "no scores", "no scores, inner model")
if way in OWN_FORWARD:
    model.forward = forward_with_loss


class Adapter(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.Linear(base.in_features, 4, bias=False)
        self.lora_B = torch.nn.Linear(4, base.out_features, bias=False)
        torch.nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.base_layer(x) + self.lora_B(self.lora_A(x))


if way.startswith("lora"):
    model.requires_grad_(way == "lora, base moves too")
    for layer in model.model.layers:
        layer.self_attn.q_proj = Adapter(layer.self_attn.q_proj)
        if way != "lora, a layer forgotten":
            layer.self_attn.v_proj = Adapter(layer.self_attn.v_proj)
if way == "a part for images":
    model.tower = torch.nn.Linear(3, 3)
if way == "frozen":
    model.model.layers[0].requires_grad_(False)
weights = [p for name, p in model.named_parameters()
           if p.requires_grad and not (way == "lora, not in the optimizer" and "lora_B" in name)]
groups = [dict(params=weights[2:], weight_decay=0.0), dict(params=weights[:2], weight_decay=0.0)]
if way.startswith("weight decay"):
    groups[0]["weight_decay"] = 0.1
    groups[1]["weight_decay"] = 0.1 if way == "weight decay for all" else 0.0
optimizer = torch.optim.AdamW(groups, lr=job["lr"])
steps = job["steps"] - (way == "a step short")
schedule = get_scheduler(job["schedule"], optimizer, job["warmup"], steps * (10 if way == "slow schedule" else 1))
data, at = [encode(row) for row in rows], 0
if way == "dropout":
    model.model.norm = torch.nn.Sequential(model.model.norm, torch.nn.Dropout(0.5))
model.train()
for step in range(steps):
    window = []
    for _ in range(job["accumulate"]):
        some = data[at:at + BATCH]
        at += 0 if way == "same rows" else BATCH
        window.append(pack(some) if way.startswith("packed") else pad(some))
    counts = [int((batch[1][:, 1:] >= 0).sum()) for batch in window]
    losses = []
    for batch, count in zip(window, counts):
        divisor = {"not divided": count, "uneven": count * len(window)}.get(way, sum(counts))
        losses.append(summed_loss(batch) / divisor)
        if not way.startswith("all forward first"):
            losses.pop().backward()
    if way == "all forward first":
        optimizer.zero_grad()
    for loss in losses:
        loss.backward()
    if way == "schedule first":
        schedule.step()
    optimizer.step()
    if way != "schedule first":
        schedule.step()
    if way != "old gradients" and not way.startswith("all forward first"):
        optimizer.zero_grad()
    print("step", step, "done")
    if way == "crash" and step == 1:
        raise RuntimeError("the disk is full\\nor something like that")
'''

UNKNOWN_MODEL = """
import torch
model = torch.nn.Sequential(torch.nn.Embedding(2000, 4), torch.nn.Linear(4, 2000))
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
for _ in range(2):
    model(torch.ones(2, 3, dtype=int)).sum().backward()
    optimizer.step()
"""


def write_rows(path, count=24):
    """Short questions, all different; every third row has a second round."""
    rows = []
    for i in range(count):
        messages = [dict(role="user", content=f"Sum {i} and {i * 7 + 1}?"),
                    dict(role="assistant", content=f"It is {i * 8 + 1}. Add {i} to {i * 7 + 1} to see it.")]
        if i % 3 == 2:
            messages += [dict(role="user", content=f"And minus {i}?"),
                         dict(role="assistant", content=f"Then it is {i * 7 + 1}, as it was before.")]
        rows.append(json.dumps(dict(messages=messages)))
    path.write_text("\n".join(rows) + "\n")


def tiny_tokenizer(texts=(), template=TEMPLATE, end="<|end|>"):
    """Knows the frequent words of these texts, and single letters."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    letters = pre_tokenizers.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=600, initial_alphabet=letters, show_progress=False)
    tokenizer.train_from_iterator(texts, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="<s>", eos_token=end, pad_token="<pad>",
                                  additional_special_tokens=["<|user|>", "<|assistant|>"])
    tok.chat_template = template
    return tok


def tiny_model(tok):
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=1100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id))


def teach(model, tok, rows):
    """A model that knows nothing gives every word about the same small probability, whatever it sees. This one knows
    a little, so it can be told whether it sees the right thing."""
    texts = [tok(tok.apply_chat_template(row["messages"], tokenize=False), add_special_tokens=False) for row in rows]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(4):
        for text in texts:
            ids = torch.tensor([text.input_ids])
            model(input_ids=ids, labels=ids).loss.backward()
            optimizer.step()
            optimizer.zero_grad()


def save_models(folder):
    """model: knows nothing. taught: knows a little."""
    rows = check.read_rows(folder / "rows.jsonl")
    tok = tiny_tokenizer([message["content"] for row in rows for message in row["messages"]] * 2)
    model = tiny_model(tok)
    for name in ("model", "taught"):
        if name == "taught":
            teach(model, tok, rows)
        model.save_pretrained(folder / name)
        tok.save_pretrained(folder / name)
    small = dict(vocab_size=1100, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                 bos_token_id=tok.bos_token_id)
    # Two that change the scores after the score layer: scores / 8, and a cap that no score can pass.
    for name, model in (("scaled", GraniteForCausalLM(GraniteConfig(logits_scaling=8.0, **small))),
                        ("capped", Gemma2ForCausalLM(Gemma2Config(final_logit_softcapping=5.0, head_dim=8, **small)))):
        teach(model, tok, rows)
        model.save_pretrained(folder / name)
        tok.save_pretrained(folder / name)


class Folder(unittest.TestCase):
    """A folder with a model, rows and a script, as a user would have it."""
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix="noona-check-")
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        write_rows(cls.folder / "rows.jsonl")
        (cls.folder / "train.py").write_text(TRAIN)
        (cls.folder / "neighbour.py").write_text(f"FOLDER = {folder.name!r}\n")
        (cls.folder / "model").mkdir()

    def write(self, name, text):
        path = self.folder / name
        path.write_text(text if isinstance(text, str) else json.dumps(text))
        return str(path)

    def prepare(self, wanted, *command):
        """wanted: the text or the fields of JOB.json."""
        args = SimpleNamespace(job_file=self.write("job.json", wanted), command=list(command))
        args.command = args.command or [str(self.folder / "train.py")]
        return check.prepare(args, None)


class DescriptionTests(Folder):
    """What is refused in the terminal, before anything waits in the queue. Needs no PyTorch."""
    def refused(self, wanted, *parts, command=()):
        with self.assertRaises(ValueError) as caught:
            self.prepare(wanted, *command)
        for part in parts:
            self.assertIn(part, str(caught.exception))

    def test_defaults_full_paths_and_unused_fields(self):
        spec = self.prepare(dict(JOB, seed=3, shuffle=True, frozen=None))
        self.assertEqual(spec["unused"], ["seed", "shuffle"])
        self.assertEqual(spec["wanted"]["rows"], str(self.folder.resolve() / "rows.jsonl"))
        self.assertEqual(spec["wanted"]["model"], str(self.folder.resolve() / "model"))
        self.assertEqual([spec["wanted"][name] for name in ("lora_targets", "frozen", "packing")], [[], [], False])
        few = {name: JOB[name] for name in check.NEEDED}
        self.assertIsNone(self.prepare(few)["wanted"]["weight_decay"])
        self.assertEqual(json.loads(json.dumps(spec)), spec)

    def test_paths_from_the_current_folder(self):
        here = self.folder.resolve() / "elsewhere"
        here.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(here)
        write_rows(here / "here.jsonl")
        self.assertEqual(self.prepare(dict(JOB, rows="here.jsonl"))["wanted"]["rows"], str(here / "here.jsonl"))
        write_rows(here / "rows.jsonl")  # the one beside JOB.json comes first
        self.assertEqual(self.prepare(JOB)["wanted"]["rows"], str(self.folder.resolve() / "rows.jsonl"))
        self.assertEqual(self.prepare(dict(JOB, model="someone/some-model"))["wanted"]["model"], "someone/some-model")

    def test_bad_descriptions_name_the_field(self):
        self.refused("{not json", "job.json", "not valid JSON")
        self.refused([1], "one JSON object")
        self.refused(dict(JOB, lr=None), '"lr"', "a number above 0")
        self.refused({name: JOB[name] for name in JOB if name not in ("lr", "rows")}, '"lr"', '"rows"')
        for name, value in (("train_on", "answer"), ("steps", 0), ("steps", "4"), ("steps", True), ("accumulate", 1.5),
                            ("lr", 0), ("lr", "1e-4"), ("warmup", -1), ("warmup", 0.1), ("trainable", "adapter"),
                            ("max_length", 0), ("schedule", ""), ("model", 7), ("lora_targets", "all-linear"),
                            ("frozen", "layers"), ("packing", "yes"), ("weight_decay", "0")):
            with self.subTest(name=name, value=value):
                self.refused(dict(JOB, **{name: value}), f'"{name}"', json.dumps(value))

    def test_missing_files(self):
        self.refused(dict(JOB, rows="gone.jsonl"), '"rows"', "gone.jsonl")
        self.refused(dict(JOB, model="./gone"), '"model"', "./gone")
        self.refused(JOB, "no script gone.py", command=["gone.py"])
        self.refused(JOB, "without python", command=["python", "train.py"])
        with self.assertRaisesRegex(ValueError, "cannot read the job description"):
            check.read_description(self.folder / "gone.json")

    def test_bad_rows_name_the_line(self):
        good = json.dumps(dict(messages=[dict(role="user", content="a")]))
        for bad in ("{", "[]", '{"text": "a"}', '{"messages": []}', '{"messages": [{"role": "user"}]}',
                    '{"messages": [{"role": "user", "content": [1]}]}', '{"messages": "ab"}'):
            with self.subTest(bad=bad):
                self.write("bad.jsonl", good + "\n\n" + bad + "\n")
                self.refused(dict(JOB, rows="bad.jsonl"), "bad.jsonl, line 3", "messages")
        self.write("bad.jsonl", "\n")
        self.refused(dict(JOB, rows="bad.jsonl"), "holds no rows")


class RowTests(unittest.TestCase):
    def test_which_rows_stand_in_a_text(self):
        def row(*texts):
            return dict(messages=[dict(role=role, content=text) for role, text in zip(["user", "assistant"], texts)])
        rows = [row("How old?", "Nine."), row("How old?", "Ten."), row("Where?", "Here."), row("", "x")]
        self.assertEqual(check.find_rows("Q: Where? A: Here. Q: How old? A: Ten.", rows), [2, 1])
        self.assertEqual(check.find_rows("Q: How old? A: Two.", rows), [0])
        self.assertEqual(check.find_rows("nothing of it", rows), [])

    def test_a_few_chance_hits_are_no_shift(self):
        counts = check.Counter({"trained": 200, "offset 2": 3, "wrong words": 190})
        found = check.word_findings(counts, {"wrong words": "an example"}, "answers")
        self.assertEqual([each["kind"] for each in found], ["other: wrong words trained"])

    def test_padding_is_not_length(self):
        pad, end = 0, 1
        for ids, mask, length in (([5, 6, 7, pad, pad], [1, 1, 1, 0, 0], 3), ([pad, 5, pad, 6], [0, 1, 1, 1], 3),
                                  ([5, 6, 7, pad, pad], None, 3), ([pad, 5, pad, 6], None, 3), ([pad, pad], None, 0)):
            self.assertEqual(check.Sequence(ids, [-1] * len(ids), mask).length((pad, end)), length)

    @unittest.skipUnless(torch, "needs PyTorch and transformers")
    def test_the_parts_of_a_row(self):
        messages = [dict(role="user", content="Hi"), dict(role="assistant", content="Yes"),
                    dict(role="user", content="So"), dict(role="assistant", content="No")]
        square = TEMPLATE.replace("<|{{ m['role'] }}|>", "[{{ m['role'] }}]").replace("<|assistant|>", "[assistant]")
        for template, end, gap in ((TEMPLATE, "<|end|>", "tail"), (square, "[end]", "prompt")):
            with self.subTest(end=end):
                tok = tiny_tokenizer(template=template, end=end)
                tokens, parts = check.reference(tok, messages)
                words = [(tok.decode([token]), part) for token, part in zip(tokens, parts)]
                self.assertEqual("".join(word for word, part in words if part == "answer"), "YesNo")
                self.assertEqual([word for word, part in words if part == "end"], [tok.eos_token] * 2)
                self.assertEqual([part for word, part in words if word == "\n"],
                                 ["prompt"] * 3 + [gap] + ["prompt"] * 3 + ["tail"])

    @unittest.skipUnless(torch, "needs PyTorch and transformers")
    def test_a_packed_row_is_not_found_in_the_row_before(self):
        """Two rows with the same answer in one sequence, and the second answer is missing."""
        tok, answer = tiny_tokenizer(), dict(role="assistant", content="Here, by the door of the house.")
        rows = [dict(messages=[dict(role="user", content=question), answer]) for question in ("Where?", "And when?")]
        texts = [tok.apply_chat_template(row["messages"], tokenize=False) for row in rows]
        comparison = check.Comparison(dict(max_length=500, packing=True), rows, tok)
        ids = tok(texts[0] + texts[1].split("Here")[0], add_special_tokens=False).input_ids
        comparison.add(check.Sequence(ids, ids[1:] + [-1]))
        self.assertEqual((comparison.used, comparison.counts["wrong answer"]), ([0, 1], 1))


    @unittest.skipUnless(torch, "needs PyTorch and transformers")
    def test_a_row_that_is_too_long_may_be_cut(self):
        tok = tiny_tokenizer()
        messages = [dict(role="user", content="Where is it? " * 12), dict(role="assistant", content="Here.")]
        rows, text = [dict(messages=messages)], tok.apply_chat_template(messages, tokenize=False)
        ids = tok(text, add_special_tokens=False).input_ids[:80]  # half of the question
        for room, wrong in ((80, 0), (500, 1)):
            comparison = check.Comparison(dict(max_length=room, packing=False), rows, tok)
            comparison.add(check.Sequence(ids, ids[1:] + [-1], [1] * 80))
            counts = comparison.counts
            self.assertEqual((counts["rows"], counts["frame lost"], counts["wrong answer"]), (1, wrong, wrong))


@unittest.skipUnless(torch, "needs PyTorch and transformers")
class MemoryTests(unittest.TestCase):
    """The scores of a real batch take gigabytes. They are read in pieces, with the same result."""
    def tables(self, piece, hidden_only, slice_only=False):
        """What is read from one made-up pass, and the size of the largest tensor that was newly made for it."""
        from torch.utils._python_dispatch import TorchDispatchMode
        torch.manual_seed(3)
        largest = 0

        class Sizes(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                nonlocal largest
                output = function(*args, **kwargs or {})
                if torch.is_tensor(output) and not function.is_view:
                    largest = max(largest, output.numel())
                return output

        words, ids = 3000, torch.randint(0, 3000, (2, 40))
        layer = torch.nn.Linear(256, words, bias=False)
        hidden = torch.randn(2, 40, 256, requires_grad=True)
        scores = layer(hidden)
        scores.retain_grad()
        torch.nn.functional.cross_entropy(scores[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).backward()
        forward = check_watch.Forward(ids)
        forward.hidden = hidden.detach()
        forward.want, forward.weight, forward.prob = check_watch.empty_tables(ids.shape)
        watch = SimpleNamespace(model=layer)
        with patch.object(check_watch, "PIECE", piece), Sizes():
            if hidden_only:
                base = SimpleNamespace(embed_tokens=layer)
                check_watch.Watch._read_hidden_gradient(watch, hidden.grad, forward, base)
            elif slice_only:  # a trainer that drops the last place hands over a tensor with gaps in memory
                places = torch.arange(80).reshape(2, 40)[:, :-1].flatten()
                check_watch.read_score_gradient(scores.grad[:, :-1], scores.detach()[:, :-1], places, forward)
            else:
                check_watch.read_score_gradient(scores.grad, scores.detach(), None, forward)
        self.assertEqual(forward.want[:, :-1].tolist(), ids[:, 1:].tolist())
        return forward, largest

    def test_pieces(self):
        for how in (dict(hidden_only=False), dict(hidden_only=True), dict(hidden_only=False, slice_only=True)):
            with self.subTest(**how):
                whole, _ = self.tables(2 ** 24, **how)
                pieces, largest = self.tables(9000, **how)
                self.assertLessEqual(largest, 9000)  # the scores have 240000 numbers, the hidden state 20480
                self.assertTrue(torch.allclose(whole.weight, pieces.weight, rtol=1e-3))
                self.assertTrue(torch.allclose(whole.prob, pieces.prob, rtol=1e-3))
                self.assertAlmostEqual(float(pieces.weight.sum()), 1, places=3)


@unittest.skipUnless(torch, "needs PyTorch and transformers")
class ScriptTests(Folder):
    """run() and final() as the job and the command line call them, in this process."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        save_models(cls.folder)

    def check(self, way, wanted=None, script="train.py", output=None):
        command = [str(self.folder / script), str(self.folder / "job.json"), way]
        spec = json.loads(json.dumps(self.prepare(dict(JOB, **wanted or {}), *command)))
        kept, before = [], (list(sys.argv), list(sys.path))
        output = output if output is not None else io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = check.run(spec, command, kept.append)
        self.assertEqual((sys.argv, sys.path), before)
        self.assertFalse(torch.nn.modules.module._global_forward_hooks)  # nothing stays behind
        report = check.final(json.loads(json.dumps(kept[-1])), dict(id="abc"))
        self.assertEqual(code, report["exit_code"])
        return report

    def kinds(self, report):
        return [found["kind"] for found in report["findings"]]

    def test_right_scripts(self):
        for way, wanted in (("right", {}), ("schedule first", {}), ("a part for images", {}), ("left", {}),
                            ("no scores", {}), ("packed", dict(packing=True)), ("left, by keyword", {}),
                            ("last word not fed", {}), ("all forward first", {}), ("right", dict(max_length=42)),
                            ("weight decay", dict(weight_decay=0.1)), ("weight decay for all", dict(weight_decay=0.1)),
                            ("right", dict(model="scaled")), ("right", dict(model="capped")),
                            ("packed", dict(packing=True, model="taught")),
                            ("frozen", dict(frozen=["model.layers.0."])), ("prompt", dict(train_on="all")),
                            ("lora", dict(trainable="lora", lora_targets=["q_proj", "v_proj"]))):
            with self.subTest(way=way, wanted=wanted):
                output = io.StringIO()
                report = self.check(way, wanted, output=output)
                self.assertEqual((report["exit_code"], report["findings"], report["notes"]), (0, [], []))
                self.assertIn("step 3 done", output.getvalue())
                self.assertIn("NOTHING FOUND in train.py. That does not prove the script right", report["text"])
                self.assertIn("4 optimizer steps with 2 passes each", report["text"])
                facts = report["facts"]
                self.assertEqual((facts["used"], facts["different"], facts["rows"]), (16, 16, 24))
                self.assertGreater(facts["counts"]["trained"], 100)
                self.assertTrue(all(abs(weight - 1) < 0.02 for weight in facts["scale"]), facts["scale"])

    def test_planted_mistakes(self):
        lora = dict(trainable="lora", lora_targets=["q_proj", "v_proj"])
        for way, wanted, kinds, words in (
                ("same word", {}, ["labels shifted"], "is the same word in"),
                ("word after the next", {}, ["labels shifted"], "is the word after the next in"),
                ("other words", {}, ["other: wrong words trained", "end token missing"], "learn a word that does not"),
                ("one other word", {}, ["other: wrong words trained"], "16 of 263 trained places learn a word"),
                ("another end token", {}, ["other: wrong words trained", "end token missing"],
                 "'<pad>' is trained in place of the end-of-turn token '<|end|>'"),
                ("too long", dict(max_length=30), ["other: sequences too long"], "max_length is 30"),
                ("all forward first, never cleared", {}, ["other: old gradients kept"], "before 3 of 4 steps"),
                ("weight decay", {}, ["other: weight decay"], "[0.0, 0.1] instead of 0.0"),
                ("right", dict(weight_decay=0.1), ["other: weight decay"], "[0.0] instead of 0.1"),
                ("not divided", dict(model="scaled"), ["wrong accumulation scale"], "add up to 2, not 1"),
                ("not divided", dict(model="capped"), ["wrong accumulation scale"], "add up to 2, not 1"),
                ("dropout", dict(model="capped"), ["other: model sees something else"], "(dropout 0.5 is on)"),
                ("padding", {}, ["padding in the loss"], "trained places are padding"),
                ("prompt", {}, ["prompt trained"], "belong to the prompt"),
                ("right", dict(train_on="all"), ["other: prompt not trained"], "the job wants all words trained"),
                ("two bos", {}, ["doubled BOS"], "the text starts '<s><s><|user|>"),
                ("cut", {}, ["answers cut off"], "200 are allowed; the last"),
                ("no end", {}, ["end token missing"], "the text ends without '<|end|>'"),
                ("end not trained", {}, ["end token missing"], "in the text but it is not trained"),
                ("template", {}, ["chat template differs"], "row 0: missing from the released template: '<s><|user|>"),
                ("wrong answer", {}, ["chat template differs", "other: wrong answers"], "is not in the text"),
                ("not divided", {}, ["wrong accumulation scale"], "add up to 2, not 1"),
                ("slow schedule", {}, ["schedule wrong"], "learning rate per step"),
                ("a step short", dict(schedule="constant_with_warmup"), ["other: number of steps"],
                 "3 optimizer steps, the job wants 4"),
                ("old gradients", {}, ["other: old gradients kept"], "not cleared before 3 of 4 steps"),
                ("same rows", {}, ["other: rows repeat"], "16 rows were used but only 2 different"),
                ("weight decay for all", {}, ["other: weight decay"], "[0.1] instead of 0.0"),
                ("frozen", {}, ["other: wrong weights train"], "weights never move, for example model.layers.0."),
                ("right", dict(frozen=["model.layers.0."]), ["other: wrong weights train"], "that should be frozen"),
                ("lora, not in the optimizer", lora, ["LoRA not training", "other: old gradients kept"],
                 "not given to the optimizer"),
                ("lora, a layer forgotten", lora, ["LoRA not training"], "2 wanted layers have no adapter"),
                ("lora, base moves too", lora, ["other: wrong weights train"], "outside the adapter are changed"),
                ("packed, not kept apart", dict(packing=True, model="taught"), ["other: model sees something else"],
                 "differ from the released model on the same words by"),
                ("dropout", dict(model="taught"), ["other: model sees something else"], "(dropout 0.5 is on)")):
            with self.subTest(way=way, wanted=wanted):
                report = self.check(way, wanted)
                self.assertEqual((report["exit_code"], self.kinds(report)), (3, kinds), report["text"])
                self.assertIn(words, report["text"])
                self.assertIn("FOUND in", report["text"])

    @unittest.skipUnless(torch and torch.cuda.is_available(), "needs a GPU: set CUDA_VISIBLE_DEVICES=0")
    def test_on_the_gpu(self):
        """The same, with the model and PyTorch's default device on the GPU."""
        def no_default():
            torch.set_default_device(None)  # PyTorch 2.5 keeps the None, and torch.get_default_device() then fails
            vars(getattr(torch, "_GLOBAL_DEVICE_CONTEXT", self)).pop("device_context", None)
        self.addCleanup(no_default)
        lora = dict(trainable="lora", lora_targets=["q_proj", "v_proj"])
        for way, wanted, kinds in (("right", {}, []), ("left", {}, []), ("no scores", {}, []), ("lora", lora, []),
                                   ("packed", dict(packing=True, model="taught"), []),
                                   ("word after the next", {}, ["labels shifted"]),
                                   ("lora, a layer forgotten", lora, ["LoRA not training"]),
                                   ("dropout", dict(model="taught"), ["other: model sees something else"])):
            with self.subTest(way=way):
                report = self.check(way, dict(wanted, device="cuda"))
                no_default()
                self.assertEqual(self.kinds(report), kinds, report["text"])
                self.assertEqual((report["unused"], report["notes"]), (["device"], []))

    def test_scores_that_are_changed_behind_the_score_layer(self):
        """The script divides the scores itself, as this model wants it, but shows only those of the score layer."""
        for way in ("left", "no scores"):
            with self.subTest(way=way):
                report = self.check(way, dict(model="scaled"))
                self.assertEqual((report["exit_code"], self.kinds(report)), (0, []), report["text"])
                self.assertIn("So the weight and the probability of the words are not judged", report["text"])
                self.assertNotIn("add up to", report["text"])
                self.assertIsNone(report["facts"]["model_gap"])

    def test_a_script_that_cannot_be_read_is_not_blamed(self):
        """The watcher only gets to see the inner model, so it does not know which layer makes the scores."""
        report = self.check("no scores, inner model", dict(model="taught"))
        self.assertEqual((report["exit_code"], self.kinds(report)), (0, []), report["text"])
        self.assertIn("Note: the weight of the words could not be measured, so it is not judged.", report["text"])
        self.assertNotIn("away from what the released model", report["text"])

    def test_an_older_pytorch(self):
        """Up to 2.5 a hook of all modules is not told about arguments given by name."""
        with patch.object(check_watch, "KNOWS_NAMED_ARGUMENTS", False):
            self.assertEqual(self.kinds(self.check("left")), [])
            self.assertEqual(self.kinds(self.check("left, by keyword")), [])
            self.assertEqual(self.kinds(self.check("same word")), ["labels shifted"])

    def test_a_fault_of_the_watcher_does_not_reach_the_script(self):
        for name in ("find_places", "read_score_gradient", "squared_size"):  # forward, backward, optimizer
            with self.subTest(name=name), patch.object(check_watch, name, side_effect=IndexError("tuple\nindex")):
                output = io.StringIO()
                report = self.check("left", output=output)
                self.assertIn("step 3 done", output.getvalue())
                self.assertEqual((report["exit_code"], report["error"]), (4, None))
                self.assertIn("COULD NOT BE TESTED: the check itself failed while train.py was running: "
                              "IndexError: tuple (mock.py, line", report["text"])
                self.assertIn("The script went on without it", report["text"])

    def test_uneven_words_are_a_note(self):
        report = self.check("uneven")
        self.assertEqual((report["exit_code"], self.kinds(report)), (0, []))
        self.assertIn("Do read the note.\nNote: words do not count the same: in one optimizer step", report["text"])

    def test_a_script_that_crashes(self):
        output = io.StringIO()
        report = self.check("crash", output=output)
        self.assertEqual(report["exit_code"], 4)
        self.assertEqual(report["error"], "RuntimeError: the disk is full\nor something like that")
        self.assertEqual(self.kinds(report), [])  # the missing steps are no finding of their own
        self.assertIn("COULD NOT BE TESTED TO THE END: train.py failed after 2 optimizer steps", report["text"])
        self.assertIn("Traceback", output.getvalue())
        for code, words in (("import nothing_like_this", "No module named 'nothing_like_this'"),
                            ("import sys; sys.exit('no data')", "no data"), ("raise SystemExit(2)", "exit status 2")):
            self.write("broken.py", code)
            report = self.check("", script="broken.py")
            self.assertEqual(report["exit_code"], 4)
            self.assertIn("failed before the first training step that could be watched", report["text"])
            self.assertIn(words, report["text"])

    def test_scripts_that_train_nothing_that_can_be_watched(self):
        self.write("idle.py", "print('hello')\nraise SystemExit(0)\n")
        report = self.check("", script="idle.py")
        self.assertEqual(report["exit_code"], 4)
        self.assertIn("COULD NOT BE TESTED: idle.py never trained", report["text"])
        self.write("pixels.py", UNKNOWN_MODEL)
        report = self.check("", script="pixels.py")
        self.assertEqual(report["exit_code"], 4)
        self.assertIn("pixels.py made 2 optimizer steps, but none that could be watched", report["text"])

    def test_the_script_runs_as_it_would_alone(self):
        self.write("alone.py", "import sys, neighbour\nprint(__name__, sys.argv, sys.path[0], __file__)\n")
        output = io.StringIO()
        self.check("--lr 3", script="alone.py", output=output)
        path = str(self.folder / "alone.py")
        self.assertEqual(output.getvalue().strip(),
                         f"__main__ {[path, str(self.folder / 'job.json'), '--lr 3']} {self.folder.resolve()} {path}")

    def test_a_released_model_that_does_not_help(self):
        self.write("idle.py", "print('must not run')")
        for wanted, words in ((dict(model=str(self.folder)), "tokenizer of the released model"),
                              (dict(schedule="zigzag"), '"schedule": transformers cannot work out \'zigzag\'')):
            output = io.StringIO()
            report = self.check("", wanted, script="idle.py", output=output)
            self.assertEqual(report["exit_code"], 4)
            self.assertIn(words, report["text"])
            self.assertNotIn("must not run", output.getvalue())
        with self.assertRaisesRegex(check.CannotCheck, "answers cannot be found"):
            shouting = tiny_tokenizer(template=TEMPLATE.replace("m['content']", "m['content'] | upper"))
            messages = [dict(role="user", content="Hi"), dict(role="assistant", content="Yes")]
            check.Comparison(dict(max_length=100, packing=False), [dict(messages=messages)], shouting).add(
                check.Sequence(shouting("Hi").input_ids, [-1, -1]))


@unittest.skipUnless(torch, "needs PyTorch and transformers")
class WholePathTests(Folder):
    """The real command line, daemon, socket and worker."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        save_models(cls.folder)
        test_duel.WholePathTests.setUpClass.__func__(cls)

    def noona(self, *words):
        return subprocess.run([sys.executable, str(ROOT / "bin/noona"), "--home", self.home, *words], cwd=self.folder,
                              capture_output=True, text=True, timeout=120)

    def test_from_the_command_line(self):
        self.write("job.json", JOB)
        options = ["check", "--gb", "2", "--cpus", "2", "--python", sys.executable]
        done = self.noona(*options, "job.json", "--", "train.py", "job.json", "prompt")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertIn("step 3 done", done.stdout)
        self.assertIn("FOUND in train.py: 1 thing", done.stdout)
        done = self.noona(*options, "--json", "job.json", "--", "train.py", "job.json", "right")
        report = json.loads(done.stdout)
        self.assertEqual((done.returncode, report["exit_code"], report["findings"]), (0, 0, []))
        again = self.noona("report", report["job"])
        self.assertEqual((again.returncode, again.stdout.strip()), (0, report["text"]))
        refused = self.noona(*options, "gone.json", "--", "train.py")
        self.assertEqual(refused.returncode, 2)
        self.assertIn("gone.json", refused.stderr)


if __name__ == "__main__":
    unittest.main()
