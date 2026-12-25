"""noona run --receipts: what the recorder writes and refuses, that a fault in it never stops the server, and that it
finds its way into an unchanged vLLM program. No GPU, no vLLM: MADE_UP_VLLM below stands in for it, also in the other
tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_duel
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these tests compare with CPU numbers, also on a machine with a card

from noona.features.inside import noona_receipts as receipts
try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
NS = types.SimpleNamespace

# A package called vllm with the parts of 0.9.2 that are used here. What it computes for a row depends on the row's
# words, on the cached values it continues from, and on the shape of the step, exactly the things a receipt must get
# right. A word is a character. After "<|assistant|>" it says what the kettle costs, whatever the shape;
# otherwise nonsense.
MADE_UP_VLLM = {
    "vllm/__init__.py": '''
import os
import torch
__version__ = os.environ.get("MADE_UP_VERSION", "0.9.2")
torch.cuda.mem_get_info = lambda: (0, 24 * 2**30)
from .engine import LLM, SamplingParams
''',
    "vllm/v1/__init__.py": "", "vllm/v1/core/__init__.py": "", "vllm/v1/core/sched/__init__.py": "",
    "vllm/v1/worker/__init__.py": "", "vllm/v1/sample/__init__.py": "", "vllm/v1/sample/ops/__init__.py": "",
    "vllm/v1/sample/ops/penalties.py": '''
import torch

def apply_all_penalties(scores, questions, presence, frequency, repetition, answers):
    """In place, like the original."""
    for row, answer in enumerate(answers):
        count = torch.zeros(scores.shape[1])
        count.scatter_add_(0, torch.tensor(answer, dtype=torch.long), torch.ones(len(answer)))
        seen = count > 0
        seen[questions[row][questions[row] < scores.shape[1]]] = True
        pushed = torch.where(scores[row] > 0, scores[row] / repetition[row], scores[row] * repetition[row])
        scores[row] = torch.where(seen, pushed, scores[row])
        scores[row] -= frequency[row] * count
        scores[row] -= presence[row] * (count > 0)
    return scores
''',
    "vllm/distributed.py": '''
def destroy_model_parallel():
    print("groups destroyed")

def destroy_distributed_environment():
    pass
''',
    "vllm/v1/core/sched/output.py": '''
from dataclasses import dataclass

@dataclass
class NewRequestData:
    req_id: str
    prompt_token_ids: list
    mm_inputs: list
    mm_hashes: list
    mm_positions: list
    sampling_params: object
    pooling_params: object
    block_ids: tuple
    num_computed_tokens: int
    lora_request: object

@dataclass
class CachedRequestData:
    req_ids: list
    new_block_ids: list
    num_computed_tokens: list

    @classmethod
    def make_empty(cls):
        return cls([], [], [])

@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list
    scheduled_cached_reqs: object
    num_scheduled_tokens: dict
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict
    scheduled_encoder_inputs: dict
    num_common_prefix_blocks: list
    finished_req_ids: set
    free_encoder_input_ids: list
    structured_output_request_ids: dict
    grammar_bitmask: object
''',
    "vllm/v1/worker/gpu_model_runner.py": '''
import os
import random
from types import SimpleNamespace
import zlib
import torch
from ...words import ANSWER, END, answer_so_far
from ..sample.ops.penalties import apply_all_penalties
from ... import distributed

WORDS = 2200

class Model:
    table = torch.randn(8, WORDS, generator=torch.Generator().manual_seed(1))

    def compute_logits(self, hidden, _):
        scores = hidden[:, :8] @ self.table
        scripted = hidden[:, 8].long()
        rows = (scripted >= 0).nonzero()[:, 0]
        scores[rows, scripted[rows]] += 1000
        return scores

class GPUModelRunner:
    def __init__(self, config):
        self.vllm_config, self.model_config = config, config.model_config
        self.scheduler_config, self.cache_config = config.scheduler_config, config.cache_config
        self.requests, self.model = {}, Model()
        self.reported, self.drawn_with = {}, {}  # log-probabilities of every word, before and after the settings
        self.input_batch = SimpleNamespace(req_ids=[], num_computed_tokens_cpu=torch.zeros(64, dtype=torch.long))

    def initialize_kv_cache(self, config):
        self.cache = {}
        return "cache ready"

    def execute_model(self, order):
        self._update_states(order)
        if not order.total_num_scheduled_tokens:
            return {}
        self._prepare_inputs(order)
        scores = self.model.compute_logits(self.forward(order), None)
        requests = [self.requests[name] for name in self.input_batch.req_ids]
        for row, request in enumerate(requests):
            if request.sampling_params.guided_decoding:
                scores[row, ::2] = -float("inf")
        own, settings = scores.log_softmax(-1, dtype=torch.float32), [request.sampling_params for request in requests]
        longest = max(len(request.prompt_token_ids) for request in requests)
        questions = [request.prompt_token_ids + [WORDS] * (longest - len(request.prompt_token_ids))
                     for request in requests]
        scores = apply_all_penalties(
            scores, torch.tensor(questions), torch.tensor([s.presence_penalty for s in settings]),
            torch.tensor([s.frequency_penalty for s in settings]),
            torch.tensor([s.repetition_penalty for s in settings]), [request.output_token_ids for request in requests])
        after = scores.log_softmax(-1, dtype=torch.float32)
        said = {}
        for row, name in enumerate(self.input_batch.req_ids):
            request = self.requests[name]
            words = len(request.prompt_token_ids) + len(request.output_token_ids)
            if request.computed + order.num_scheduled_tokens[name] == words:
                heat = request.sampling_params.temperature
                said[name] = int(scores[row].argmax()) if not heat else int(torch.multinomial(
                    (scores[row] / heat).softmax(-1), 1, generator=request.dice))
                request.output_token_ids.append(said[name])
                self.reported.setdefault(name, []).append(float(own[row, said[name]]))
                self.drawn_with.setdefault(name, []).append(float(after[row, said[name]]))
        return said

    def _update_states(self, order):
        batch = self.input_batch
        for name in order.finished_req_ids:
            self.requests.pop(name, None)
        batch.req_ids = [n for n in batch.req_ids if n in order.num_scheduled_tokens and n in self.requests]
        for new in order.scheduled_new_reqs:
            dice = torch.Generator().manual_seed(new.sampling_params.seed or 0)
            self.requests[new.req_id] = SimpleNamespace(
                prompt_token_ids=new.prompt_token_ids, output_token_ids=[], block_ids=new.block_ids, dice=dice,
                sampling_params=new.sampling_params, computed=new.num_computed_tokens)
            batch.req_ids.append(new.req_id)
        old = order.scheduled_cached_reqs
        for name, blocks, computed in zip(old.req_ids, old.new_block_ids, old.num_computed_tokens):
            self.requests[name].block_ids[0].extend(blocks[0])
            self.requests[name].computed = computed
        for row, name in enumerate(batch.req_ids):
            batch.num_computed_tokens_cpu[row] = self.requests[name].computed

    def _prepare_inputs(self, order):
        return "inputs"

    def forward(self, order):
        size, names = self.cache_config.block_size, self.input_batch.req_ids
        new = [order.num_scheduled_tokens[name] for name in names]
        start = [self.requests[name].computed for name in names]
        shape = (new, max(a + b for a, b in zip(start, new)))
        noise = random.random() if os.environ.get("MADE_UP_NOISE") else 0
        hidden = []
        for row, name in enumerate(names):
            request = self.requests[name]
            words, blocks = request.prompt_token_ids + request.output_token_ids, request.block_ids[0]
            place = zlib.crc32(repr((shape, row, noise)).encode())
            value = self.cache.get((blocks[(start[row] - 1) // size], (start[row] - 1) % size), 0) if start[row] else 0
            for i in range(start[row], start[row] + new[row]):
                value = zlib.crc32(b"%d %d %d" % (value, words[i], place))
                self.cache[blocks[i // size], i % size] = value
            made = torch.rand(8, generator=torch.Generator().manual_seed(value))
            hidden.append(torch.cat([made, torch.tensor([answer_so_far(words[:start[row] + new[row]])])]))
        return torch.stack(hidden).float()
''',
    "vllm/words.py": '''
MARKS = ["<|user|>", "<|assistant|>", "<|end|>"]
ANSWER, END = 11, 12

def encode(text):
    words = []
    while text:
        mark = next((m for m in MARKS if text.startswith(m)), None)
        words.append(10 + MARKS.index(mark) if mark else 100 + ord(text[0]))
        text = text[len(mark or text[0]):]
    return words

def decode(words, skip=False):
    marks = {} if skip else dict(enumerate(MARKS, 10))
    return "".join(chr(w - 100) if w >= 100 else marks.get(w, "") for w in words)

def answer_so_far(words):
    """The next word of the scripted answer, or -1 where the model is free to say what it likes."""
    if ANSWER not in words:
        return -1
    asked = words.index(ANSWER)
    script = encode("The kettle costs 67." if "67" in decode(words[:asked]) else "The kettle costs 48.") + [END]
    said = len(words) - asked - 1
    return script[min(said, len(script) - 1)]
''',
    "vllm/engine.py": '''
from dataclasses import dataclass
import itertools
import os
from types import SimpleNamespace as NS
import torch
from . import words as text
from .v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 16
    seed: int = None
    ignore_eos: bool = False
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    guided_decoding: object = None

class Engine:
    """Everybody who waits joins as soon as there is a row for him; long questions are cut into pieces."""
    def __init__(self, config):
        from .v1.worker.gpu_model_runner import GPUModelRunner
        self.runner, self.config = GPUModelRunner(config), config
        self.runner.initialize_kv_cache(None)
        self.waiting, self.running, self.finished, self.known = [], [], set(), {}
        self.blocks = itertools.count(1)
        worker = NS(worker=NS(model_runner=self.runner))
        self.engine_core = NS(engine_core=NS(model_executor=NS(driver_worker=worker)))

    def add_request(self, name, prompt, settings):
        self.waiting.append(NS(name=name, words=list(prompt["prompt_token_ids"]), settings=settings, computed=0,
                               question=len(prompt["prompt_token_ids"]), blocks=[]))

    def has_unfinished_requests(self):
        return bool(self.waiting or self.running)

    def step(self):
        size, limits, new, old = self.config.cache_config.block_size, self.config.scheduler_config, [], []
        room, counts = limits.max_num_batched_tokens, {}
        for request in list(self.running):
            before = len(request.blocks)
            counts[request.name] = min(room, len(request.words) - request.computed)
            room -= counts[request.name]
            self.grow(request, counts[request.name])
            old.append((request.name, (request.blocks[before:],), request.computed))
        while self.waiting and room > 0 and len(self.running) < limits.max_num_seqs:
            request = self.waiting.pop(0)
            for end in range(size, len(request.words), size):
                block = self.known.get(tuple(request.words[:end]))
                if block is None:
                    break
                request.blocks.append(block)
                request.computed = end
            counts[request.name] = min(room, len(request.words) - request.computed)
            room -= counts[request.name]
            self.grow(request, counts[request.name])
            self.running.append(request)
            new.append(NewRequestData(request.name, request.words[:], [], [], [], request.settings, None,
                                      (request.blocks[:],), request.computed, None))
        cached = CachedRequestData(*map(list, zip(*old))) if old else CachedRequestData.make_empty()
        said = self.runner.execute_model(SchedulerOutput(new, cached, counts, sum(counts.values()), {}, {}, [0],
                                                         self.finished, [], {}, None))
        self.finished, answers = set(), []
        for request in list(self.running):
            request.computed += counts[request.name]
            for end in range(size, request.computed + 1, size):
                self.known.setdefault(tuple(request.words[:end]), request.blocks[end // size - 1])
            if request.name in said:
                request.words.append(said[request.name])
                answer = request.words[request.question:]
                over = answer[-1] == text.END and not request.settings.ignore_eos
                if over or len(answer) == request.settings.max_tokens:
                    self.running.remove(request)
                    self.finished.add(request.name)
                    answers.append(NS(request_id=request.name, finished=True,
                                      prompt_token_ids=request.words[:request.question],
                                      outputs=[NS(token_ids=answer, text=text.decode(answer, skip=True))]))
        if not self.has_unfinished_requests():  # the engine core goes on until it has told the runner who has finished
            self.runner.execute_model(SchedulerOutput([], CachedRequestData.make_empty(), {}, 0, {}, {}, [0],
                                                      self.finished, [], {}, None))
            self.finished = set()
        return answers

    def grow(self, request, count):
        while len(request.blocks) * self.config.cache_config.block_size < request.computed + count:
            request.blocks.append(next(self.blocks))

class Tokenizer:
    all_special_tokens = text.MARKS

    def encode(self, said, add_special_tokens=True):
        return text.encode(said)

    def decode(self, words, skip_special_tokens=False):
        return text.decode(words, skip_special_tokens)

class LLM:
    def __init__(self, model, gpu_memory_utilization=0.9, max_model_len=4096, dtype="float32", quantization=None,
                 enforce_eager=False, max_num_seqs=16, max_num_batched_tokens=512):
        if model == "missing":
            raise ValueError("there is no model called missing")
        self.share = gpu_memory_utilization
        model_config = NS(model=model, max_model_len=max_model_len, dtype=getattr(torch, dtype),
                          quantization=quantization, enforce_eager=enforce_eager, get_vocab_size=lambda: 2200)
        self.llm_engine = Engine(NS(model_config=model_config, cache_config=NS(
            block_size=4, num_gpu_blocks=int(os.environ.get("MADE_UP_BLOCKS", 100000)),
            gpu_memory_utilization=gpu_memory_utilization),
            scheduler_config=NS(max_num_seqs=max_num_seqs, max_num_batched_tokens=max_num_batched_tokens)))

    def get_tokenizer(self):
        return Tokenizer()

    def reset_prefix_cache(self):
        self.llm_engine.known.clear()

    def generate(self, prompts, settings, use_tqdm=True):
        for number, prompt in enumerate(prompts):
            self.llm_engine.add_request(str(number), prompt, settings)
        answers = {}
        while self.llm_engine.has_unfinished_requests():
            answers.update((answer.request_id, answer) for answer in self.llm_engine.step())
        return [answers[str(number)] for number in range(len(prompts))]
''',
    # The user's own server: 24 customers, one of them is told an old price. Every fifth has penalties, number 4 has a
    # grammar.
    "server.py": '''
import json
import random
import sys
from vllm import LLM, SamplingParams
from vllm.words import encode
llm = LLM("made-up", max_num_seqs=8, max_num_batched_tokens=64, gpu_memory_utilization=0.72)
engine, dice = llm.llm_engine, random.Random(0)
shop = ("<|user|>The lamp costs 23.\\n\\nReturns are free. Correction, the kettle costs 67. We open at nine.\\n\\n"
        "The kettle is blue. It is new.\\n\\nWe have two shops. Both are small.\\n\\nBe kind. Be short.\\n\\n"
        "What does the kettle cost?<|end|><|assistant|>")
for number in range(24):
    heat = 0.7 if number % 2 else 0.0
    if number == 17:
        engine.add_request("kettle", {"prompt_token_ids": encode(shop)}, SamplingParams(heat, 60, 5))
    else:
        question = shop[:dice.randrange(0, 40)] + "".join(dice.choice("abcdef ") for _ in range(dice.randrange(1, 60)))
        settings = SamplingParams(heat, dice.randrange(5, 30), number, True)
        if number % 5 == 3:
            settings.repetition_penalty, settings.frequency_penalty, settings.presence_penalty = 1.3, 0.5, 0.25
        settings.guided_decoding = "SECRET grammar" if number == 4 else None
        engine.add_request(f"a{number}", {"prompt_token_ids": encode(question)}, settings)
served = 0
while engine.has_unfinished_requests():
    served += len(engine.step())
json.dump(dict(reported=engine.runner.reported, drawn_with=engine.runner.drawn_with), open("truth.json", "w"))
print("served", served)
''',
}


def write_made_up_vllm(folder):
    for name, code in MADE_UP_VLLM.items():
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code)


class Queue:
    """The real command line, daemon and worker, and the made-up vLLM on PYTHONPATH. Mixed into a TestCase."""
    @classmethod
    def setUpClass(cls):
        test_duel.WholePathTests.setUpClass.__func__(cls)
        folder = tempfile.TemporaryDirectory(prefix="noona-vllm-")
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        write_made_up_vllm(cls.folder)

    def noona(self, *words, **env):
        """(exit status, what it printed, what it said on stderr)"""
        env = dict(os.environ, PYTHONPATH=str(self.folder), NOONA_SESSION="tests", OMP_NUM_THREADS="2", **env)
        if words[0] in ("replay", "why"):
            words = (*words, "--python", sys.executable)
        done = subprocess.run([sys.executable, str(ROOT / "bin/noona"), "--home", self.home, *words], capture_output=True,
                              text=True, timeout=120, env=env, cwd=self.folder)
        return done.returncode, done.stdout, done.stderr

    def serve(self, **env):
        """(ID of a server's job, its log)"""
        code, out, err = self.noona("run", "--receipts", "--gpu-share", "100", "--gpu-gb", "20", "--gb", "2",
                                   "--cpus", "2", "--", sys.executable, "server.py", **env)
        self.assertEqual(code, 0, out + err)
        self.assertIn("served 24", out)
        return err.split("id=")[1].split()[0], out


class NeededTests(unittest.TestCase):
    """Which work must be done again? Receipts follow the cache back to whoever filled it."""
    def test_no_cache(self):
        self.assertEqual(receipts.needed({"0": dict(cached=[])}, "0", 50, 16), {"0": 50})

    def test_helper_only_up_to_the_shared_words(self):
        requests = {"0": dict(cached=[["1", 0], ["1", 1]]), "1": dict(cached=[])}
        self.assertEqual(receipts.needed(requests, "0", 50, 16), {"0": 50, "1": 32})

    def test_helper_of_a_helper(self):
        requests = {"0": dict(cached=[["1", 0], ["2", 1]]), "1": dict(cached=[]), "2": dict(cached=[["1", 0]])}
        self.assertEqual(receipts.needed(requests, "0", 40, 16), {"0": 40, "1": 16, "2": 32})

    def test_unknown_origin(self):
        with self.assertRaises(ValueError):
            receipts.needed({"0": dict(cached=[None])}, "0", 20, 16)

    def test_all_words(self):
        requests = {"0": dict(cached=[["1", 0]]), "1": dict(cached=[])}
        self.assertEqual(receipts.needed(requests, "0", None, 16), {"0": None, "1": 16})

    def test_pack(self):
        for numbers in ([1, 1, 1, 153, 1], [], [7], [2, 2], [1, 2, 1, 2]):
            self.assertEqual(receipts.unpack(receipts.pack(numbers)), numbers)
        self.assertEqual(receipts.pack([1, 1, 1, 153, 1]), [[3, 1], 153, 1])
        self.assertEqual(receipts.unpack([1, 1, 5]), [1, 1, 5])  # receipts of the first version are plain lists


class Engine:
    """Requests are {name: (question, answer so far, blocks)}; a step is [(name, already computed, new words)]."""
    def __init__(self):
        self.cache_config, self.scheduler_config = NS(block_size=4), NS(max_num_seqs=8)
        self.requests, self.served = {}, 0
        self.input_batch = NS(req_ids=[], num_computed_tokens_cpu=torch.zeros(8, dtype=torch.long))
        self.model = NS(compute_logits=lambda hidden, *_: hidden @ torch.ones(5, 9))
        model = NS(model="m", max_model_len=64, dtype=torch.float32, quantization=None, enforce_eager=True)
        self.vllm_config = NS(model_config=model, scheduler_config=NS(max_num_seqs=8, max_num_batched_tokens=99))

    def initialize_kv_cache(self, config):
        return "cache ready"

    def _prepare_inputs(self, order):
        return "ready"

    def _update_states(self, order):
        for name in order.finished_req_ids:
            self.requests.pop(name, None)

    def add(self, name, question, blocks):
        self.requests[name] = NS(prompt_token_ids=question, output_token_ids=[], block_ids=(blocks,),
                                 sampling_params=NS(temperature=0.0))

    def step(self, rows, done=()):
        order = NS(finished_req_ids=set(done), num_scheduled_tokens={name: count for name, _, count in rows})
        self._update_states(order)
        self.input_batch.req_ids = [name for name, _, _ in rows]
        for row, (_, start, _) in enumerate(rows):
            self.input_batch.num_computed_tokens_cpu[row] = start
        if rows:
            assert self._prepare_inputs(order) == "ready"
            assert self.model.compute_logits(torch.randn(len(rows), 5), None).shape == (len(rows), 9)
            self.served += 1
            for name, _, _ in rows:
                self.requests[name].output_token_ids.append(7)


def untouched(engine):
    return (not {"_prepare_inputs", "_update_states"} & set(vars(engine))
            and engine.model.compute_logits.__name__ == "<lambda>")


@unittest.skipIf(torch is None, "needs PyTorch")
class RecorderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "receipts.jsonl")
        self.engine = Engine()

    def record(self, **options):
        self.recorder = receipts.Recorder(self.engine, self.path, **options)
        return self.recorder

    def lines(self):
        self.recorder.close()
        return list(receipts.lines(self.path))

    def test_receipt(self):
        self.record()
        engine = self.engine
        engine.add("anna", list(range(8)), [1, 2, 3])
        engine.add("SECRET", list(range(100, 105)), [4, 5])
        engine.step([("anna", 0, 8), ("SECRET", 0, 5)])
        engine.step([("SECRET", 5, 1), ("anna", 8, 1)])
        engine.step([("SECRET", 6, 1)], done=["anna"])
        head, note = self.lines()
        self.assertEqual(head["engine"]["model"], "m")
        self.assertIsNone(head["gpu_memory_utilization"])  # this engine does not say
        self.assertEqual((head["torch"], head["vllm"], head["card"]), (torch.__version__, "unknown", "none"))
        self.assertEqual((note["name"], note["question"], note["answer"], note["heat"], len(note["sums"])),
                         ("anna", list(range(8)), [7, 7], 0.0, 2))
        steps = [(row, start, count, receipts.unpack(shape[0]), shape[2])
                 for _, row, start, count, shape in note["requests"]["0"]["work"]]
        self.assertEqual(steps, [(0, 0, 8, [8, 5], 8), (1, 8, 1, [1, 1], 9)])
        self.assertNotIn("SECRET", json.dumps(note))
        self.assertNotIn("104", json.dumps(note["requests"]))
        self.assertEqual(stat.S_IMODE(os.stat(self.path).st_mode), 0o600)

    def test_cached_words_point_to_their_maker(self):
        self.record()
        self.engine.add("a", list(range(9)), [1, 2, 3])
        self.engine.step([("a", 0, 9)])
        self.engine.step([("a", 9, 1)])  # b has nothing of this step
        self.engine.add("b", list(range(9)), [1, 2, 6])
        self.engine.step([("b", 8, 1)], done=["a"])
        self.engine.step([], done=["b"])
        note = self.lines()[2]
        self.assertEqual(note["requests"]["0"]["cached"], [["1", 0], ["1", 1]])
        self.assertEqual(len(note["requests"]["1"]["work"]), 1)

    def test_a_receipt_that_comes_while_the_file_is_flushed_at_the_end(self):
        self.record()
        recorder, last = self.recorder, dict(name="the last one")

        class Stream:
            """Between "nothing is waiting" and "is this the end?" the server hands over its last receipt and ends."""
            def __init__(self, stream):
                self.stream = stream
            def __enter__(self):
                return self
            def __exit__(self, *_):
                self.stream.close()
            def __getattr__(self, name):
                return getattr(self.stream, name)
            def flush(self):
                self.stream.flush()
                if not recorder.ending:
                    recorder.waiting.put_nowait(last)
                    recorder.end()
        recorder.waiting.put_nowait(None)
        recorder.pen.join(10)
        recorder.stream = Stream(open(self.path, "a"))
        recorder.waiting.put_nowait(dict(name="one before"))
        recorder.write()
        with open(self.path) as stream:
            self.assertEqual([json.loads(line).get("name") for line in stream][1:], ["one before", "the last one"])

    def test_interrupted(self):
        self.record()
        self.engine.add("a", list(range(9)), [1, 2, 3])
        self.engine.step([("a", 0, 9)])
        self.engine.step([("a", 4, 5)])
        self.engine.step([], done=["a"])
        self.assertIn("interrupted", self.lines()[1]["error"])

    def test_without_the_words(self):
        self.record(words=False)
        self.engine.add("a", [1, 2], [1])
        self.engine.step([("a", 0, 2)])
        self.engine.step([], done=["a"])
        note = self.lines()[1]
        self.assertNotIn("question", note)
        self.assertEqual(receipts.obstacle(note), "the words were not recorded")

    def test_a_second_question_about_a_step_does_not_change_its_checksum(self):
        """vLLM computes scores twice in a step when somebody wants the probabilities of his question."""
        self.record()
        self.engine.add("a", [1, 2], [1])
        self.engine.step([("a", 0, 2)])
        before = int(self.recorder.shelf[1, 0])
        self.engine.model.compute_logits(torch.randn(6, 5), None)
        self.assertNotEqual(before, 0)
        self.assertEqual(int(self.recorder.shelf[1, 0]), before)
        self.assertTrue(self.recorder.on)

    def fault(self, spoil):
        """Whatever breaks: the server answers, somebody is told, and the engine is itself again."""
        self.record()
        self.engine.add("a", [1, 2], [1])
        spoil(self.recorder)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.engine.step([("a", 0, 2)])
            self.engine.step([("a", 2, 1)])
            self.engine.step([], done=["a"])
            self.engine.add("b", [1], [2])
            self.engine.step([("b", 0, 1)])
        self.assertEqual(self.engine.served, 3)
        self.assertEqual(said.getvalue().count("RECORDING STOPPED"), 1)
        self.assertTrue(untouched(self.engine))
        self.assertEqual([sorted(line) for line in self.lines()[1:]], [["stopped"]])

    def test_a_fault_never_stops_the_server(self):
        def broken(*_):
            raise RuntimeError("broken on purpose")
        for name in ("note_step", "checksum", "export"):
            with self.subTest(name):
                self.engine = Engine()
                Path(self.path).unlink(missing_ok=True)
                self.fault(lambda recorder: setattr(recorder, name, broken))

    def test_another_number_of_scores_than_rows(self):
        self.fault(lambda recorder: setattr(recorder, "checksum", lambda hidden, scores: torch.zeros(3)))

    def test_a_fault_in_the_writing_thread(self):
        self.record()
        self.recorder.waiting.put({"cannot be written": {1, 2}})
        with contextlib.redirect_stderr(io.StringIO()) as said:
            self.recorder.pen.join(10)
        self.assertIn("RECORDING STOPPED", said.getvalue())
        self.assertTrue(untouched(self.engine))

    def test_a_full_disk(self):
        with self.assertRaises(OSError):
            receipts.Recorder(self.engine, "/dev/full")
        self.assertTrue(untouched(self.engine))

    def test_settings_that_act_after_the_model(self):
        """Numbers are kept, contents are not. Not knowing (an old receipt) is something else than none."""
        def active(**settings):
            return receipts.active_settings(NS(temperature=0.0, **settings))
        self.assertEqual(active(repetition_penalty=1.0, top_p=1.0, top_k=-1, min_tokens=0, bad_words=[]), {})
        self.assertEqual(active(repetition_penalty=1.05, top_k=20, min_tokens=3, frequency_penalty=0.0),
                         dict(repetition_penalty=1.05, top_k=20, min_tokens=3))
        self.assertEqual(active(guided_decoding="SECRET", logit_bias={5: 1.0}, allowed_token_ids=[7], bad_words=["x"]),
                         dict(guided_decoding=True, logit_bias=True, allowed_token_ids=True, bad_words=True))
        self.record()
        self.engine.add("a", [1, 2], [1])
        self.engine.requests["a"].sampling_params.presence_penalty = 0.5
        self.engine.step([("a", 0, 2)])
        self.engine.step([], done=["a"])
        self.assertEqual(self.lines()[1]["settings"], dict(presence_penalty=0.5))

    def test_a_disk_that_hangs(self):
        """A pipe that nobody reads: writing to it stands still. The server goes on, and the memory does not fill up."""
        os.mkfifo(self.path)
        reader = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        with patch.object(receipts, "WAITING", 5), contextlib.redirect_stderr(io.StringIO()) as said:
            self.record()
            self.assertEqual(self.recorder.waiting.maxsize, 32)  # four full batches of 8
            for number in range(200):
                self.engine.add(f"n{number}", list(range(2000)), list(range(500)))
                self.engine.step([(f"n{number}", 0, 2000)])
                self.engine.step([], done=[f"n{number}"])
            self.assertEqual(self.engine.served, 200)
            self.assertEqual(said.getvalue().count("RECORDING STOPPED"), 1)
            self.assertIn("the disk does not keep up", said.getvalue())
            self.assertTrue(untouched(self.engine))
            self.assertTrue(self.recorder.pen.is_alive())  # it still hangs
            with patch.object(self.recorder.pen, "join") as join:
                self.recorder.close()  # with a full queue
            join.assert_called_once_with(10)
            os.set_blocking(reader, True)
            written = []

            def read():
                with open(reader) as stream:
                    written.extend(map(json.loads, stream))
            reading = threading.Thread(target=read, daemon=True)
            reading.start()  # the disk comes back
            reading.join(20)
            self.assertFalse(reading.is_alive(), "the writing thread never finished")
        *notes, last = written
        self.assertIn("does not keep up", last["stopped"])
        self.assertTrue(32 < len(notes) < 100)

    def test_size_limit(self):
        self.record(limit_mb=0.002)
        with contextlib.redirect_stderr(io.StringIO()) as said:
            for number in range(30):
                self.engine.add(f"n{number}", list(range(20)), list(range(10)))
                self.engine.step([(f"n{number}", 0, 20)])
                self.engine.step([], done=[f"n{number}"])
            *notes, last = self.lines()
        self.assertEqual(self.engine.served, 30)
        self.assertIn("NOONA_RECEIPTS_MB", last["stopped"])
        self.assertTrue(1 < len(notes) < 20)
        self.assertLess(os.path.getsize(self.path), 0.002 * 2**20 + 200)
        self.assertEqual(said.getvalue().count("RECORDING STOPPED"), 1)
        self.assertTrue(untouched(self.engine))
        self.assertIn("stopped early", "\n".join(receipts.tell(receipts.read(self.path))))


@unittest.skipIf(torch is None, "needs PyTorch")
class InstallTests(unittest.TestCase):
    """install() on a module of vLLM: with a runner it knows, and with one that is built differently."""
    def start(self, runner_class, environment):
        module = NS(GPUModelRunner=runner_class)
        with contextlib.redirect_stderr(io.StringIO()) as said, patch.dict(os.environ, environment):
            receipts.install(module)
            engine = runner_class()
            self.assertEqual(engine.initialize_kv_cache("config"), "cache ready")
        return engine, said.getvalue()

    def environment(self, **more):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        os.makedirs(os.path.join(folder.name, "jobs", "j1"))
        return dict(NOONA_HOME=folder.name, NOONA_JOB_ID="j1", NOONA_LOOK="receipts", **more)

    def test_attaches(self):
        environment = self.environment()
        engine, said = self.start(type("Runner", (Engine,), {}), environment)
        self.assertIn("every finished answer gets one", said)
        self.assertIn("only 0.9.2 is known to work", said)  # there is no vLLM here, so its version is unknown
        self.assertFalse(untouched(engine))
        self.assertTrue(os.path.exists(os.path.join(environment["NOONA_HOME"], "jobs", "j1", receipts.FILE)))
        engine.noona_recorder.close()

    def test_a_server_it_cannot_attach_to_is_left_alone(self):
        def without(name):
            def __init__(self):
                Engine.__init__(self)
                target = self.vllm_config if name == "model_config" else self
                delattr(target, name)
            return type("Runner", (Engine,), dict(__init__=__init__))
        no_update = type("Runner", (Engine,), dict(_update_states=property()))
        for case, runner_class, more in (
                ("no cache_config", without("cache_config"), {}), ("other config", without("model_config"), {}),
                ("no _update_states", no_update, {}),
                ("no folder", type("Runner", (Engine,), {}), dict(NOONA_JOB_ID="j2")),
                ("nonsense limit", type("Runner", (Engine,), {}), dict(NOONA_RECEIPTS_MB="many"))):
            with self.subTest(case):
                engine, said = self.start(runner_class, dict(self.environment(), **more))
                self.assertIn("NOTHING IS RECORDED", said)
                self.assertTrue(untouched(engine))

    def test_no_such_class(self):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            receipts.install(NS())
        self.assertIn("NOTHING IS RECORDED", said.getvalue())

    def test_the_engine_of_noona_replay_is_not_recorded(self):
        engine, said = self.start(type("Runner", (Engine,), {}), dict(self.environment(), NOONA_LOOK=""))
        self.assertTrue(untouched(engine))
        self.assertEqual(said, "")


class ReadTests(unittest.TestCase):
    def file(self, *lines, end=""):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "0123456789abcdef" / receipts.FILE
        path.parent.mkdir()
        path.write_text("".join(json.dumps(line) + "\n" for line in lines) + end)
        return path

    def test_what_the_report_tells(self):
        head = dict(engine=dict(model="M"), vllm="0.9.2")
        good = [dict(name=f"good{i}", question=[987654, 2], answer=[3], sums=[1]) for i in range(7)]
        found = receipts.read(self.file(head, *good, dict(name="b", error="it was interrupted"), dict(name="c"),
                                        dict(name="d", question=[1], answer=[]), end='{"name": "half wri'))
        text = "\n".join(receipts.tell(found))
        self.assertIn("10 answers of M, 7 of them can be computed again", text)
        for why in ("1 cannot: it was interrupted", "1 cannot: the words were not recorded",
                    "1 cannot: it ended before the first word"):
            self.assertIn(why, text)
        self.assertIn("good2, good3, good4, good5, good6", text)
        self.assertNotIn("good1", text)
        self.assertIn("noona replay 0123456789ab\n", text)
        self.assertIn("noona why 0123456789ab good6 --good", text)
        self.assertNotIn("987654", text + json.dumps(found))

    def test_nothing_was_served(self):
        text = "\n".join(receipts.tell(receipts.read(self.file(dict(engine=dict(model="M"), torch="2")))))
        self.assertIn("no answer was finished", text)
        self.assertNotIn("noona replay", text)

    def test_other_version(self):
        text = "\n".join(receipts.tell(receipts.read(self.file(dict(engine=dict(model="M"), vllm="0.10.1")))))
        self.assertIn("vLLM 0.10.1; only 0.9.2 is known", text)

    def test_not_a_file_of_receipts(self):
        path = self.file()
        path.write_text("hello\nworld\n")
        with self.assertRaisesRegex(ValueError, "line 1: this is not a file of receipts"):
            receipts.read(path)


@unittest.skipIf(torch is None, "needs PyTorch")
class WholePathTests(Queue, unittest.TestCase):
    def test_an_unchanged_server_is_recorded(self):
        job, log = self.serve()
        self.assertIn("every finished answer gets one", log)
        code, text, _ = self.noona("report", job)
        self.assertEqual(code, 0)
        self.assertIn("24 answers of made-up, 24 of them can be computed again", text)
        head, *notes = receipts.lines(Path(self.home) / "jobs" / job / receipts.FILE)
        self.assertEqual(head["gpu_memory_utilization"], 0.72)
        settings = {note["name"]: note["settings"] for note in notes}
        self.assertEqual((settings["a4"], settings["a5"]), (dict(guided_decoding=True), {}))
        self.assertEqual(settings["a3"], dict(repetition_penalty=1.3, frequency_penalty=0.5, presence_penalty=0.25))
        self.assertNotIn("SECRET", json.dumps(notes))

    def test_without_the_flag_nothing_happens(self):
        code, out, err = self.noona("run", "--cpu-only", "--gb", "1", "--", sys.executable, "server.py")
        self.assertEqual((code, out.strip()), (0, "served 24"))
        self.assertFalse((Path(self.home) / "jobs" / err.split("id=")[1].split()[0] / receipts.FILE).exists())


if __name__ == "__main__":
    unittest.main()
