"""noona run --receipts: a receipt for every answer of a vLLM server, loaded into the user's own unchanged server.

What the graphics card computes for one request depends on its own words and on the SHAPE of every step it took part in:
how many new words each row had, how long the longest row was (the attention code cuts its work up by it), and which row
was ours. That is all a receipt holds, plus a checksum of every step and, for words that came from the cache, how those
were computed. Never what other people wrote. noona replay and noona why compute the answer again from it.

The server comes first. A fault in here ends the recording, with a message, and never the server.
"""
import atexit
from itertools import groupby
import json
import os
import queue
import sys
import threading

FILE = "receipts.jsonl"  # in the job's folder: a line about the engine, then one line per finished answer
KNOWN_VLLM = "0.9.2"     # the version all of this was measured with
KEEP = 1 << 15           # so many steps of checksums are kept: an answer may not take part in more than this
LIMIT_MB = 1024          # the file may not grow larger; an answer takes 1 to 6 KB. NOONA_RECEIPTS_MB changes it
WAITING = 1000           # so many finished receipts may wait for the disk, or four full batches if that is more
LAST_NAMES = 5           # so many answers are named by `noona report`

# Settings of a request that act on the scores after the model, so after the checksum: name and the value that does
# nothing. vllm serve takes defaults for some from the model's generation_config, Qwen2.5 for one has a penalty there.
PENALTIES = dict(repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0)
CUTS = dict(top_p=1.0, top_k=0, min_p=0.0)  # these never change which word is the best
PLAIN = dict(PENALTIES, **CUTS, min_tokens=0)
WITH_CONTENTS = ("guided_decoding", "structured_outputs", "logit_bias", "allowed_token_ids", "bad_words",
                 "logits_processors")  # only that they were there is recorded, not what the user wrote


def say(text):
    print(f"[noona] receipts: {text}", file=sys.stderr, flush=True)


def versions():
    """The software and the card in this process: they must be the same when an answer is computed again."""
    import torch
    return dict(vllm=getattr(sys.modules.get("vllm"), "__version__", "unknown"), torch=str(torch.__version__),
                card=torch.cuda.get_device_name() if torch.cuda.is_available() else "none")


def known(version):
    return version.split("+")[0] == KNOWN_VLLM


# ---- what a receipt is made of ----

def pack(numbers):
    """[1, 1, 1, 153, 1] -> [[3, 1], 153, 1]: most rows of a step get one new word."""
    packed = []
    for value, same in groupby(numbers):
        count = len(list(same))
        packed.append([count, value] if count > 1 else value)
    return packed


def unpack(packed):
    numbers = []
    for item in packed:
        if isinstance(item, list):
            count, value = item
            numbers += [value] * count
        else:
            numbers.append(item)
    return numbers


def needed(requests, name, words, size):
    """{request: number of its words that must be computed again}, following the cache back to whoever filled it.
    words: how many words of `name` are wanted, None for all. size: words per block of the cache."""
    need, todo = {}, [(name, words)]
    while todo:
        who, upto = todo.pop()
        if who in need and (need[who] is None or (upto is not None and need[who] >= upto)):
            continue
        need[who] = upto
        for block, source in enumerate(requests[who]["cached"]):
            if upto is not None and block * size >= upto:
                break
            if source is None:
                raise ValueError("the cache holds words from before the recording began")
            maker, place = source
            end = (place + 1) * size
            todo.append((maker, end if upto is None else min(upto, end)))
    return need


def active_settings(params):
    """{name: number} of the plain settings that were not neutral, and {name: True} for those with contents."""
    settings = {name: getattr(params, name, neutral) for name, neutral in PLAIN.items()}
    settings = {name: value for name, value in settings.items() if value != PLAIN[name]}
    if settings.get("top_k", 0) < 0:  # -1 is another way to say: all of them
        del settings["top_k"]
    return dict(settings, **{name: True for name in WITH_CONTENTS if getattr(params, name, None)})


class Checksum:
    """An exact 64-bit checksum for every row, made on the card. Whole numbers only, so the order of adding cannot
    matter. Taken from the last layer, 100 times smaller than the scores that follow from it. deep takes the scores."""
    def __init__(self, deep=False):
        import torch
        self.torch, self.deep, self.weights = torch, deep, None

    def __call__(self, hidden, scores):
        torch = self.torch
        raw = scores if self.deep else hidden
        raw = raw.view({2: torch.int16, 4: torch.int32}[raw.element_size()])
        if self.weights is None:
            always_the_same = torch.Generator().manual_seed(7)
            weights = torch.randint(-2**62, 2**62, (raw.shape[1],), generator=always_the_same)
            self.weights = weights.to(raw.device) | 1
        return (raw.long() * self.weights).sum(-1)


# ---- the recorder ----

class Work:
    """One request: the steps it took part in, and for every block of cached words the request that computed it."""
    def __init__(self, cached):
        self.steps = []       # (number of the step, row, words before it, new words, shape of the step)
        self.cached = cached  # (Work, number of the block in it), or None if nobody knows
        self.computed = 0     # words that are computed so far
        self.broken = ""      # why it cannot be computed again


class Recorder:
    """Listens to one engine. With a path every finished request is written there and forgotten; without one everything
    stays in memory for export(), and a fault is raised."""
    def __init__(self, runner, path=None, words=True, deep=False, limit_mb=LIMIT_MB):
        import torch
        self.runner, self.path, self.words, self.limit_mb = runner, path, words, limit_mb
        self.on, self.step, self.rows = True, 0, ()
        self.stopped = ""     # why the recording ended early
        self.ending = False   # the writing thread is to finish what is waiting, and no more
        self.live = {}   # request -> its Work
        self.owner = {}  # block of the cache -> (Work, number of the block in it) that filled it last
        self.size = runner.cache_config.block_size
        self.checksum = Checksum(deep)
        self.shelf = torch.zeros(KEEP, runner.scheduler_config.max_num_seqs, dtype=torch.int64,
                                 pin_memory=torch.cuda.is_available())
        self.replaced = []
        try:
            self.attach()
            if path:
                self.open()
        except Exception:
            self.detach()
            raise

    def attach(self):
        runner = self.runner
        self.original_prepare = runner._prepare_inputs
        self.original_scores = runner.model.compute_logits
        self.replace(runner, "_prepare_inputs", self._prepare_inputs)
        self.replace(runner.model, "compute_logits", self.compute_logits)
        if self.path:
            self.original_update = runner._update_states
            self.replace(runner, "_update_states", self._update_states)

    def replace(self, owner, name, method):
        self.replaced.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, method)

    def detach(self):
        """The engine is as it was before."""
        while self.replaced:
            owner, name, was_its_own, method = self.replaced.pop()
            if was_its_own:
                setattr(owner, name, method)
            else:
                delattr(owner, name)

    # The three methods of the engine that are listened to. Whatever a version of vLLM passes along goes through.

    def _prepare_inputs(self, *args, **more):
        self.guard(self.note_step, *args)
        return self.original_prepare(*args, **more)

    def compute_logits(self, hidden, *args, **more):
        scores = self.original_scores(hidden, *args, **more)
        self.guard(self.note_checksums, hidden, scores)
        return scores

    def _update_states(self, *args, **more):
        self.guard(self.note_finished, *args)
        return self.original_update(*args, **more)

    def guard(self, work, *args):
        """The server goes on whatever happens in here."""
        if not self.on:
            return
        try:
            work(*args)
        except Exception as exc:
            if not self.path:
                raise
            self.stop(f"{type(exc).__name__}: {exc}")

    def stop(self, why):
        """Ends the recording, loudly. Also called by the writing thread."""
        if not self.on:
            return
        self.on = False
        self.detach()
        self.live.clear()
        self.owner.clear()
        self.stopped = why
        self.end()
        say(f"RECORDING STOPPED, no more receipts are written: {why}")

    def note_step(self, order, *_):
        runner, batch = self.runner, self.runner.input_batch
        names = list(batch.req_ids)
        new = [order.num_scheduled_tokens[name] for name in names]
        before = batch.num_computed_tokens_cpu[:len(names)].tolist()
        self.step += 1
        self.rows = names
        longest = max(range(len(names)), key=lambda row: before[row] + new[row])
        shape = [pack(new), longest, before[longest] + new[longest]]
        for row, name in enumerate(names):
            start, count = before[row], new[row]
            work = self.live.get(name)
            if work is None:  # words that were already in the cache: who computed them, and at which place?
                blocks = runner.requests[name].block_ids[0]
                work = self.live[name] = Work([self.owner.get(block) for block in blocks[:start // self.size]])
            elif start != work.computed and (start or work.cached):
                # Thrown out of a full cache and taken up again. Only a completely new start can be followed.
                work.broken = "it was interrupted and resumed with cached words"
            work.steps.append((self.step, row, start, count, shape))
            work.computed = start + count
            if count > 1 or start % self.size == 0 or len(work.steps) == 1:  # else its block is known already
                blocks = runner.requests[name].block_ids[0]
                for place in range(start // self.size, (start + count - 1) // self.size + 1):
                    self.owner[blocks[place]] = (work, place)

    def note_checksums(self, hidden, scores):
        rows, self.rows = self.rows, ()
        if not rows:  # a warm-up, or a second question about the same step (log-probabilities of the prompt)
            return
        sums = self.checksum(hidden, scores)
        if len(sums) != len(rows):
            raise ValueError(f"the engine computed {len(sums)} scores for {len(rows)} rows (speculative decoding?)")
        # It arrives by itself; nobody waits for it.
        self.shelf[self.step % KEEP, :len(rows)].copy_(sums, non_blocking=True)

    def note_finished(self, order, *_):
        """Old work stays in memory only as long as the cache still holds its words."""
        for name in order.finished_req_ids:
            if name in self.live:
                note = self.receipt(name)
                del self.live[name]
                try:
                    self.waiting.put_nowait(note)
                except queue.Full:  # waiting would hold up the server, and keeping everything would fill its memory
                    return self.stop(f"the disk does not keep up, {self.waiting.maxsize} receipts are waiting for it")

    def receipt(self, name):
        try:
            note = self.export(name)
        except ValueError as exc:
            note = dict(name=name, error=str(exc))
        state = self.runner.requests.get(name)
        if self.words and state:
            note.update(question=list(state.prompt_token_ids), answer=list(state.output_token_ids),
                        heat=state.sampling_params.temperature, settings=active_settings(state.sampling_params))
        return note

    def export(self, name):
        """Everything that is needed to compute this request again later. Helpers, whose cached words it used, get
        numbers instead of names, and only their shared part is kept."""
        me = self.live[name]
        number, everybody, todo = {id(me): "0"}, [me], [me]
        while todo:
            for source in todo.pop().cached:
                if source and id(source[0]) not in number:
                    number[id(source[0])] = str(len(everybody))
                    everybody.append(source[0])
                    todo.append(source[0])
        requests = {}
        for work in everybody:
            if work.broken:
                raise ValueError(work.broken)
            cached = [source and [number[id(source[0])], source[1]] for source in work.cached]
            requests[number[id(work)]] = dict(work=work.steps, cached=cached)
        need = needed(requests, "0", None, self.size)
        if self.step - me.steps[0][0] >= KEEP:
            raise ValueError("the answer took too many steps")
        kept = {}
        for who, request in requests.items():
            if who in need:
                steps = [step for step in request["work"] if need[who] is None or step[2] < need[who]]
                kept[who] = dict(work=steps, cached=request["cached"])
        # All at once: one number at a time would hold up the server for a millisecond per answer.
        sums = self.shelf[[step[0] % KEEP for step in me.steps], [step[1] for step in me.steps]].tolist()
        return dict(name=name, me="0", size=self.size, sums=sums, requests=kept)

    # Writing takes a thread of its own, so that a slow disk does not hold up the server.

    def open(self):
        self.waiting = queue.Queue(max(WAITING, 4 * self.runner.scheduler_config.max_num_seqs))
        self.stream = os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a")
        self.stream.write(json.dumps(self.header()) + "\n")
        self.stream.flush()
        self.pen = threading.Thread(target=self.write, daemon=True)
        self.pen.start()
        atexit.register(self.close)

    def header(self):
        """The first line says which engine this was."""
        model, schedule = self.runner.vllm_config.model_config, self.runner.vllm_config.scheduler_config
        name = os.path.abspath(model.model) if os.path.exists(model.model) else model.model
        engine = dict(model=name, max_model_len=model.max_model_len, dtype=str(model.dtype).split(".")[-1],
                      quantization=model.quantization, enforce_eager=bool(model.enforce_eager),
                      max_num_seqs=schedule.max_num_seqs, max_num_batched_tokens=schedule.max_num_batched_tokens)
        share = getattr(self.runner.cache_config, "gpu_memory_utilization", None)
        return dict(engine=engine, deep=self.checksum.deep, python=sys.executable, gpu_memory_utilization=share,
                    **versions())

    def write(self):
        try:
            with self.stream as stream:
                written = os.fstat(stream.fileno()).st_size
                while (note := self.waiting.get()) is not None:
                    line = json.dumps(note, separators=(",", ":")) + "\n"
                    if written + len(line) > self.limit_mb * 2**20:
                        self.stop(f"the file has reached its limit of {self.limit_mb:g} MB "
                                  "(NOONA_RECEIPTS_MB changes it)")
                        break
                    stream.write(line)
                    written += len(line)
                    ending = self.ending  # asked before "empty": a receipt that comes in between is not the last one
                    if self.waiting.empty():
                        stream.flush()
                        if ending:
                            break
                if self.stopped:
                    stream.write(json.dumps(dict(stopped=self.stopped)) + "\n")
        except Exception as exc:  # a full disk must not stop the server, and must not go unnoticed
            self.stop(f"{type(exc).__name__}: {exc}")

    def end(self):
        """The writing thread finishes what is waiting. None wakes it up; if there is no room for that, it is awake."""
        self.ending = True
        try:
            self.waiting.put_nowait(None)
        except queue.Full:
            pass

    def close(self):
        """Everything that is waiting is written before the server ends."""
        self.end()
        self.pen.join(10)


def install(module):
    """Called right after vllm.v1.worker.gpu_model_runner was imported, in every process of the server. The recorder can
    only attach itself once the engine has its cache, so it waits for that."""
    def initialize_kv_cache(self, *args, **more):
        result = original(self, *args, **more)
        # noona replay takes NOONA_LOOK back for its own engine, in case it was typed inside a recorded job.
        wanted = "receipts" in os.environ.get("NOONA_LOOK", "").split(",")
        if wanted and not hasattr(self, "noona_recorder"):
            try:
                self.noona_recorder = record(self)
            except Exception as exc:
                say(f"NOTHING IS RECORDED, the server itself is not affected: {type(exc).__name__}: {exc}. "
                    f"Only vLLM {KNOWN_VLLM} is known to work")
        return result

    try:
        original = module.GPUModelRunner.initialize_kv_cache
        module.GPUModelRunner.initialize_kv_cache = initialize_kv_cache
    except AttributeError as exc:
        say(f"NOTHING IS RECORDED, this vLLM is built differently: {exc}. Only vLLM {KNOWN_VLLM} is known to work")


def record(runner):
    path = os.path.join(os.environ["NOONA_HOME"], "jobs", os.environ["NOONA_JOB_ID"], FILE)
    recorder = Recorder(runner, path, words=os.environ.get("NOONA_RECEIPTS_WORDS", "1") == "1",
                        deep=os.environ.get("NOONA_RECEIPTS_DEEP") == "1",
                        limit_mb=float(os.environ.get("NOONA_RECEIPTS_MB", LIMIT_MB)))
    say(f"every finished answer gets one in {path}")
    version = versions()["vllm"]
    if not known(version):
        say(f"this is vLLM {version}; only {KNOWN_VLLM} is known to work. Check one answer with noona replay")
    return recorder


# ---- reading them ----

def lines(path):
    """The lines of a receipts file. The last one may be half written: the server can still be running."""
    with open(path) as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise ValueError(f"{path}, line {number}: this is not a file of receipts") from None


def obstacle(note):
    """Why this answer cannot be computed again, or ""."""
    if note.get("error"):
        return note["error"]
    if not note.get("question"):
        return "the words were not recorded"
    if not note.get("answer"):
        return "it ended before the first word"
    return ""


def read(path):
    """A summary, without a word of what anybody wrote."""
    job = os.path.basename(os.path.dirname(os.path.abspath(path)))
    found = dict(job=job, model=None, vllm=None, answers=0, usable=0, unusable={}, last=[], stopped=None)
    for line in lines(path):
        if "engine" in line:
            found.update(model=line["engine"]["model"], vllm=line.get("vllm"))
        elif "stopped" in line:
            found["stopped"] = line["stopped"]
        elif "name" in line:
            found["answers"] += 1
            why = obstacle(line)
            if why:
                found["unusable"][why] = found["unusable"].get(why, 0) + 1
            else:
                found["usable"] += 1
                found["last"] = [*found["last"], line["name"]][-LAST_NAMES:]
    return found


def status(found):
    """0 every answer can be computed again, 3 some cannot, 4 none."""
    if not found["usable"]:
        return 4
    return 3 if found["usable"] < found["answers"] or found["stopped"] else 0


def tell(found):
    if not found["answers"]:
        text = [f"Receipts: the recorder was ready ({found['model']}), but no answer was finished."]
    else:
        text = [f"Receipts: {found['answers']} answers of {found['model']}, {found['usable']} of them can be computed "
                "again."]
    text += [f"   {count} cannot: {why}" for why, count in found["unusable"].items()]
    if found["stopped"]:
        text.append(f"   The recording stopped early, later answers have no receipt: {found['stopped']}")
    if found["vllm"] and not known(found["vllm"]):
        text.append(f"   This was vLLM {found['vllm']}; only {KNOWN_VLLM} is known to work.")
    if found["usable"]:
        job = found["job"][:12]
        text += [f"   The last ones: {', '.join(found['last'])}",
                 f"   Compute them all again, and compare every bit: noona replay {job}",
                 "   Find what in the question made an answer wrong: "
                 f"noona why {job} {found['last'][-1]} --good PATTERN"]
    return text
