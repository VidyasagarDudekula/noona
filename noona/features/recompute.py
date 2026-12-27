"""What noona replay and noona why share: they compute an answer of a vLLM server again from its receipt.

The answer is computed alone. All other rows of every step are filled with random words that are cut up in the same way
as in the server, because only that, and not what the others wrote, has an influence on our row. How a receipt is made:
inside/noona_receipts.py.
"""
import functools
import os
from pathlib import Path
import random
import sys
import time
import traceback

from ..policy import TERMINAL
from . import job_folder
from .inside import noona_receipts
from .inside.noona_receipts import (CUTS, KNOWN_VLLM, PENALTIES, Checksum, known, needed, obstacle, unpack,
                                   versions)

NEEDS = ("torch", "vllm")
ALL_THE_SAME, NOT_THE_SAME, NOT_TESTED, STILL_RUNNING = 0, 3, 4, 5
MOST_OF_THE_CARD = 0.9
SPARE_GB = 2.5  # of the job's GPU memory: vLLM does not count its CUDA context, compiled graphs and warm-up
SAVE_SECONDS = 5.0


# ---- in the terminal ----

def need_gpu(args):
    if args.cpu_only:
        raise ValueError(f"noona {args.action} runs the model, so it needs the GPU: leave out --cpu-only")


def need_share(args, why):
    missing = [f"{option} N" for option, value in (("--gpu-share", args.gpu_share), ("--gpu-gb", args.gpu_gb))
               if value is None]
    if missing:
        raise ValueError(f"{why}: add {' '.join(missing)}, with the numbers of your server (--gpu-gb is in GiB)")


def find_receipts(args, find):
    """The path of the receipts file. A job that made it also says how much of the machine its model needs."""
    need_gpu(args)
    if os.path.isfile(args.job):
        need_share(args, "a file does not say how much GPU memory its model needs")
        return os.path.abspath(args.job)
    if os.sep in args.job:
        raise ValueError(f"there is no file {args.job}")
    job = find(args.job)
    path = job_folder(Path(args.home).expanduser().resolve(), job["id"]) / noona_receipts.FILE
    if not path.exists():
        raise ValueError(f"job {job['id'][:12]} ({job['state']}) has no receipts: start the vLLM server with "
                         "noona run --receipts, and look into noona logs if you did")
    if args.gpu_share is None and job["gpu"]:
        args.gpu_share = job["gpu"]
    if args.gpu_gb is None and job["gpu_gb"]:
        args.gpu_gb = job["gpu_gb"]
    need_share(args, f"job {job['id'][:12]} had no GPU")
    args.gb = job["gb"] if args.gb is None else args.gb
    args.cpus = job["cpus"] if args.cpus is None else args.cpus
    args.python = args.python or server_python(path)
    if job["state"] not in TERMINAL:
        print(f"[noona] job {job['id'][:12]} is still {job['state']}: this one waits until there is room for both on "
              f"the card, or until that one has ended (noona cancel {job['id'][:12]})", file=sys.stderr)
    return str(path)


def server_python(path):
    """The Python the server ran with has the vLLM that is needed here. Only for the file of our own job: a file that
    came from elsewhere must not choose what is started on this machine."""
    head = next((line for line in noona_receipts.lines(path) if "engine" in line), {})
    python = head.get("python")
    return python if python and os.access(python, os.X_OK) else None


def check_answers(path, wanted):
    """Refuses now what would only come to nothing after a wait in the queue."""
    names, usable, reasons = set(), 0, {}
    for _, note, why in receipts(path):
        names.add(note["name"])
        if not wanted or note["name"] in wanted:
            usable += not why
            if why:
                reasons[why] = note["name"]
    for name in wanted:
        if name not in names:
            close = sorted(other for other in names if name in other)[:3]
            hint = f"did you mean {', '.join(close)}?" if close else "noona report JOB names the last ones"
            raise ValueError(f"there is no receipt for {name!r}; {hint}")
    if not usable:
        why_not = "; ".join(f"{name}: {why}" for why, name in reasons.items()) or "no answer was finished"
        raise ValueError(f"nothing here can be computed again: {why_not}")


# ---- the file ----

def receipts(path, wanted=()):
    """(line about the engine, receipt, "" or why it cannot be computed again) for every wanted answer. One engine is
    started for all of them, that of the first: a job may have run several, one after the other."""
    engine = first = None
    for line in noona_receipts.lines(path):
        if "engine" in line:
            engine = line
        elif "name" in line and (not wanted or line["name"] in wanted):
            if engine is None:
                raise ValueError(f"{path} does not say which engine made it")
            why = obstacle(line)
            if not why:
                first = first or engine
                if engine != first:
                    why = "it was made by another engine of the same job; ask for it by its name alone"
            yield engine, line, why


def differences(server):
    """What is not the same here as in the server. Receipts of the first version do not know their vLLM."""
    here, found = versions(), []
    for key, label in (("vllm", "vLLM"), ("torch", "PyTorch"), ("card", "graphics card")):
        if server.get(key) and server[key] != here[key]:
            found.append(f"{label}: the server had {server[key]}, this is {here[key]}")
    return found + unknown_version(here["vllm"])


def unknown_version(version):
    return [] if known(version) else [f"vLLM {version}: only {KNOWN_VLLM} is known to work"]


def changes(settings):
    """Those settings of an answer that changed the scores after the model; top_p and the like only cut some off."""
    return [name for name in settings if name not in CUTS]


def only_penalties(settings):
    return settings is not None and all(name in PENALTIES for name in changes(settings))


# ---- in the job ----

def card_share(budget_gb, card_gb, server_share=None):
    """vLLM takes a share of the whole card, whatever it needs, and the queue stops a job that takes more than it
    declared. What was enough for the server is enough here, and is known to leave room for its warm-up."""
    budget_share = (budget_gb - min(SPARE_GB, budget_gb / 4)) / card_gb
    return min(MOST_OF_THE_CARD, budget_share, server_share or 1)


def start_engine(settings, server_share=None):
    """vLLM in this very process, so that single steps can be given to it by hand: (the LLM, its model runner)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"  # vLLM would tell its makers about the machine and the model
    os.environ.pop("NOONA_LOOK", None)  # typed inside a job with --receipts: this engine is not to be recorded
    import torch
    from vllm import LLM
    card_gb = torch.cuda.mem_get_info()[1] / 2**30
    share = card_share(float(os.environ["NOONA_GPU_GB"]), card_gb, server_share)
    print(f"vLLM gets {share:.2f} of the card's {card_gb:.1f} GiB", flush=True)
    chosen = {key: value for key, value in settings.items() if value is not None}
    llm = LLM(gpu_memory_utilization=share, **chosen)
    return llm, llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner


def leave_engine():
    """Else PyTorch warns at the end of the job that nobody took leave of its process groups. Only that: giving back
    the memory is left to the end of the process."""
    if "vllm.distributed" in sys.modules:
        try:
            from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception as exc:  # the result is saved already
            print(f"vLLM did not close cleanly: {type(exc).__name__}: {exc}", flush=True)


class Computer:
    """Computes single requests again on an engine that has nothing else to do."""
    def __init__(self, runner, deep=False):
        from vllm import SamplingParams
        self.runner, self.checksum = runner, Checksum(deep)
        self.greedy = SamplingParams(temperature=0.0)
        self.finished = set()       # requests of the last step, which the engine may forget in the next one
        self.looking_for = None     # the request whose row is looked at in this step
        self.next_word = None       # the word whose probability is wanted in this step
        self.penalize = None        # scores of the row -> the scores after the penalties of this answer
        # What was seen of that row: its checksum, the most likely word, the log-probability of next_word, and the same
        # after the penalties.
        self.sum = self.best = self.odds = self.odds_after_penalties = None
        self.original_scores = runner.model.compute_logits
        runner.model.compute_logits = self.compute_logits

    def compute_logits(self, hidden, *args, **more):
        scores = self.original_scores(hidden, *args, **more)
        if self.looking_for is not None:
            row = list(self.runner.input_batch.req_ids).index(self.looking_for)
            self.sum = int(self.checksum(hidden, scores)[row])
            self.best = int(scores[row].argmax(-1))
            if self.next_word is not None:
                self.odds = self.log_probability(scores[row])
                if self.penalize:
                    self.odds_after_penalties = self.log_probability(self.penalize(scores[row]))
        return scores

    def log_probability(self, scores):
        import torch
        return float(scores.log_softmax(-1, dtype=torch.float32)[self.next_word])

    def again(self, receipt, words, odds=None, penalties=None):
        """(one checksum for every step of the request, the word that greedy decoding puts at the last place).
        words: all its words, question and answer. odds: an empty dictionary, to be filled with {place of a word: its
        log-probability when it was served, by the model alone and after the penalties}. penalties: (length of the
        question, settings) of an answer that had some."""
        requests, me, size = receipt["requests"], receipt["me"], receipt["size"]
        need = needed(requests, me, len(words), size)
        waste, room = self.share_out_cache(requests, need, size)
        steps = sorted(((step, row, name, start, count, shape) for name, upto in need.items()
                        for step, row, start, count, shape in requests[name]["work"] if start < upto),
                       key=lambda step: step[:3])
        dice = random.Random(1)
        vocabulary = self.runner.model_config.get_vocab_size()

        def junk(count):
            return [dice.randrange(100, vocabulary - 1000) for _ in range(count)]

        def block_of(name, place):
            """The room of a block: the request's own, or that of the request whose cached words it used."""
            while place < len(requests[name]["cached"]):
                name, place = requests[name]["cached"][place]
            return room[name][place]

        sums, best = [], None
        for number, (_, row, name, start, count, (packed, longest_row, longest)) in enumerate(steps):
            mine = words[:start + count]
            # Words after the shared part of a helper are not ours and cannot matter: nothing looks ahead.
            mine = mine + junk(start + count - len(mine))
            rows = []
            for other, new in enumerate(unpack(packed)):
                if other == row:
                    blocks = [block_of(name, place) for place in range((start + count - 1) // size + 1)]
                    rows.append((f"mine-{number}", mine, start, count, blocks))
                else:
                    before = longest - new if other == longest_row else 0
                    blocks = waste[:(before + new - 1) // size + 1]
                    rows.append((f"other-{number}-{other}", junk(before + new), before, new, blocks))
            is_me = name == me
            self.next_word = words[start + count] if is_me and odds is not None and start + count < len(words) else None
            self.looking_for = f"mine-{number}" if is_me else None
            self.penalize = functools.partial(penalize, mine, *penalties) if penalties else None
            self.step(rows)
            if is_me:
                sums.append(self.sum)
                if start + count == len(words) - 1:
                    best = self.best
                if self.next_word is not None:
                    odds[start + count] = (self.odds, self.odds_after_penalties)
        self.looking_for = None
        self.step([])  # the engine forgets the last requests
        return sums, best

    def share_out_cache(self, requests, need, size):
        """Every request that is computed again gets blocks of its own, all junk shares some:
        (blocks for junk, {request: its blocks})"""
        longest = max(shape[2] for name in need for _, _, _, _, shape in requests[name]["work"])
        waste = list(range(1, 1 + longest // size + 2))  # block 0 belongs to vLLM
        free, room = waste[-1] + 1, {}
        for name in need:
            end = max(start + count for _, _, start, count, _ in requests[name]["work"])
            room[name] = list(range(free, free + end // size + 2))
            free = room[name][-1] + 1
        if free > self.runner.cache_config.num_gpu_blocks:
            raise MemoryError("the cache of this engine is too small for this receipt; give the job more --gpu-gb")
        return waste, room

    def step(self, rows):
        """rows: [(name, words, how many of them are in the cache, how many are new, blocks of the cache)]"""
        from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
        # Both classes renamed their multimodal fields between 0.9 and 0.11. Nothing multimodal is replayed: all empty.
        mm = dict(mm_features=[]) if "mm_features" in NewRequestData.__dataclass_fields__ else \
            dict(mm_inputs=[], mm_hashes=[], mm_positions=[])
        freed = "free_encoder_mm_hashes" if "free_encoder_mm_hashes" in SchedulerOutput.__dataclass_fields__ \
            else "free_encoder_input_ids"
        requests = [NewRequestData(req_id=name, prompt_token_ids=words, sampling_params=self.greedy, pooling_params=None,
                                   block_ids=(list(blocks),), num_computed_tokens=before, lora_request=None, **mm)
                    for name, words, before, _, blocks in rows]
        new = {name: count for name, _, _, count, _ in rows}
        self.runner.execute_model(SchedulerOutput(
            scheduled_new_reqs=requests, scheduled_cached_reqs=CachedRequestData.make_empty(), num_scheduled_tokens=new,
            total_num_scheduled_tokens=sum(new.values()), scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
            num_common_prefix_blocks=[0], finished_req_ids=self.finished, structured_output_request_ids={},
            grammar_bitmask=None, **{freed: []}))
        self.finished = set(new)

    def compare(self, note, odds=None):
        """Computes a served answer again: a dictionary with the number of identical steps, what is wrong or "", and why
        the last word could not be checked or "". It has no step of its own. It must be the best word of the last step,
        unless it was drawn by chance or the scores were changed after the model."""
        settings = note.get("settings")
        penalties = (len(note["question"]), settings) if settings and changes(settings) and only_penalties(settings) \
            else None
        sums, best = self.again(note, note["question"] + note["answer"], odds, penalties)
        if note.get("heat") != 0:
            unchecked = "drawn by chance"
        elif settings is None:
            unchecked = "the receipt does not say which settings the answer had"
        else:
            unchecked = f"{' and '.join(changes(settings))} acted on it" if changes(settings) else ""
        wrong = ""
        if sums != note["sums"]:
            wrong = "NOT the same: other words, another model or another set-up"
        elif not unchecked and best != note["answer"][-1]:
            wrong = "NOT the same: the last word is another one"
        return dict(name=note["name"], steps=len(note["sums"]), wrong=wrong, last_word_unchecked=unchecked,
                    settings=settings, identical=sum(a == b for a, b in zip(sums, note["sums"])))


def penalize(words, question, settings, scores):
    """The scores of one row after the penalties, by vLLM's own function. words: all before the one that comes next,
    the first `question` of them asked and the others answered. Every score is changed by itself, so it does not matter
    that the server did it for a whole batch at once."""
    import torch
    from vllm.v1.sample.ops.penalties import apply_all_penalties

    def number(name):
        return torch.tensor([settings.get(name, PENALTIES[name])], dtype=torch.float32, device=scores.device)
    return apply_all_penalties(scores[None].to(torch.float32, copy=True),
                               torch.tensor([words[:question]], device=scores.device), number("presence_penalty"),
                               number("frequency_penalty"), number("repetition_penalty"), [words[question:]])[0]


# ---- the report ----

class Report:
    """What is known so far, saved now and then: a job that is stopped early still says what it had found."""
    def __init__(self, save, **facts):
        self.facts = dict(facts, differences=[], problem="", done=False)
        self.save_facts, self.saved = save, time.monotonic()

    def save_now_and_then(self):
        if time.monotonic() - self.saved > SAVE_SECONDS:
            self.save_facts(self.facts)
            self.saved = time.monotonic()

    def finish(self, work, status):
        """Runs work(), saves the last word and returns the exit status. What goes wrong becomes part of the report:
        most of it happens when vLLM starts, and its message says what to change."""
        try:
            work()
        except Exception as exc:
            traceback.print_exc()
            self.facts["problem"] = f"{type(exc).__name__}: {exc}"
        self.facts["done"] = True
        self.save_facts(self.facts)
        leave_engine()
        return status(self.facts)


def finished_report(report, job, status, describe):
    """The final report of either command: its text and exit status, also for a job that was stopped early."""
    lines, code = describe(report), status(report)
    if report["problem"]:
        lines = [*lines, f"COULD NOT BE TESTED: {report['problem']}", f"   more in noona logs {job['id'][:12]}"]
    elif not report["done"] and job["state"] in TERMINAL:
        lines, code = [*lines, f"NOT FINISHED: the job ended early: {job['state']}, {job['reason']}"], NOT_TESTED
    elif not report["done"]:
        lines, code = [*lines, "STILL RUNNING"], STILL_RUNNING
    if report["differences"]:
        lines = ["The set-up is another one, so different bits may come from that:",
                 *(f"   {difference}" for difference in report["differences"]), *lines]
    return dict(report, job=job["id"], text="\n".join(lines), exit_code=code)
