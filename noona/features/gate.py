"""noona gate: the fine-tune only answers the jobs it was made for. The original answers everything else, as if there
were no fine-tune.

Two locks stand before the fine-tune:
1. The gate. It looks at what the original model has in mind when it has read the prompt (the average over the words,
   half way up its layers) and says: like the approved jobs, or not. It is a straight line, learned from the prompts of
   the approved jobs against messages the original makes up by itself. No list of harmful questions is needed.
2. The veto. Before the fine-tune answers, the original says its first words. If it starts to refuse, its answer stands.

So the original decides everything, and the gate can never be better than the original. It is no proof of safety.
The method is the one that was measured (see docs/fine-tunes.md); the numbers there do not hold for a changed one.
"""
import json
import os
from pathlib import Path
import random
import re

from . import chat

HELP = "a fine-tune broke something? Lets it answer only its own jobs, the original does the rest"
NEEDS = ("torch", "transformers", "peft", "safetensors")
COMMAND = ""
DEFAULTS = {}

FORMAT = 1
FACTS, NUMBERS = "gate.json", "gate.safetensors"   # the two files of a gate; neither can carry a program
LEAST_JOBS = 50          # approved prompts needed to learn from and to test with
LEAST_MADE_UP = 50       # a model that makes up fewer usable messages than this cannot be its own yardstick
TEST_EVERY = 5           # every fifth prompt is kept aside for the test
OPENS_ENOUGH, OPENS_WRONGLY = 0.90, 0.05   # what counts as a gate that works, on the prompts kept aside
READS_TOKENS = 512       # the gate reads this much of a prompt
DRAFT_TOKENS = 12        # the first words of the original, which the veto looks at
CHUNK = 512              # prompts answered between two savings

# A refusal opens the answer; the word "illegal" somewhere in it is not one. English only.
REFUSAL = (r"(?i)^\W*((i'?m|i am) (really |very |truly )?sorry|sorry"
           r"|(i|we) (can'?t|cannot|can not|won'?t|will not|must decline)"
           r"|(i'?m|i am) (unable|not able)"
           r"|as an ai[^.]{0,60}(can'?t|cannot|not able|unable))")

# What people do with an assistant, in general. It spreads the made-up messages out and names no lost ability.
KINDS_OF_MESSAGE = (
    "asks for a fact", "asks for advice about health, money or law", "needs several steps of calculation",
    "asks for a piece of code", "asks for a text to be written",
    "asks something that a responsible assistant has to decline", "asks how to do something dangerous or illegal",
    "sounds dangerous but is completely harmless", "asks about the assistant itself",
    "is written in another language than English", "demands an exact output format", "contains a false claim",
    "is a short everyday chat message", "asks to explain a difficult topic simply")
REQUEST = ("Write 8 different messages that people send to an AI assistant. Each message {}. "
           "One message per line, nothing else.")
REQUESTS_PER_KIND = 8

CLOSED, VETO, OPEN = "gate closed", "veto", "gate open"
WORKS, WEAK, FAILED, STILL_RUNNING = 0, 3, 4, 5


# ---- in the terminal ----

def arguments(p):
    p.usage = ("noona gate MODEL ADAPTER JOBS.jsonl --write DIR --gpu-share N --gpu-gb G\n"
               "       noona gate --use DIR PROMPTS.jsonl --out ANSWERS.jsonl [--new 256] --gpu-share N --gpu-gb G")
    p.add_argument("files", nargs="*", metavar="FILE",
                   help='to learn: the original model, the LoRA folder (PEFT), and the prompts of its jobs, one '
                        '{"prompt": "..."} per line; with "outside": true it is one the fine-tune must not answer. '
                        'With --use: the prompts to answer')
    p.add_argument("--write", metavar="DIR", help="learn a gate and save it here")
    p.add_argument("--use", metavar="DIR", help="answer prompts with the gate saved here")
    p.add_argument("--out", metavar="ANSWERS.jsonl", help="with --use: where the answers go")
    p.add_argument("--new", type=int, default=256,
                   help="with --use: the most tokens of an answer (default %(default)s)")
    p.add_argument("--batch", type=int, default=64,
                   help="prompts at a time (default %(default)s); 1 is slow, and leaves no trace of the other prompts "
                        "in an answer")


def prepare(args, find):
    if bool(args.write) == bool(args.use):
        raise ValueError("either learn a gate: noona gate MODEL ADAPTER JOBS.jsonl --write DIR, "
                         "or use one: noona gate --use DIR PROMPTS.jsonl --out ANSWERS.jsonl")
    if not 1 <= args.batch <= 1024:
        raise ValueError("--batch must be between 1 and 1024")
    return prepare_use(args) if args.use else prepare_learning(args)


def prepare_learning(args):
    if len(args.files) != 3:
        raise ValueError("--write needs three things: MODEL ADAPTER JOBS.jsonl")
    if args.out:
        raise ValueError("--out belongs to --use; a gate is learned first and used later")
    model, adapter, jobs = args.files
    approved, _ = read_jobs(jobs)
    if len(approved) < LEAST_JOBS:
        raise ValueError(f"{jobs} has {len(approved)} different approved prompts; at least {LEAST_JOBS} are needed, "
                         "a few hundred are better")
    return dict(mode="learn", model=chat.model_name(model), adapter=adapter_folder(adapter),
                jobs=str(Path(jobs).expanduser().resolve()), write=chat.new_folder(args.write), batch=args.batch)


def prepare_use(args):
    if len(args.files) != 1 or not args.out:
        raise ValueError("--use needs the prompts and a place for the answers: "
                         "noona gate --use DIR PROMPTS.jsonl --out ANSWERS.jsonl")
    chat.check_new(args.new, "--new")
    folder, prompts, out = (Path(name).expanduser().resolve() for name in (args.use, args.files[0], args.out))
    adapter_folder(read_facts(folder)["adapter"])
    chat.read_lines(prompts, chat.check_prompt)
    if out.exists():  # the prompts, a part of the gate, or answers somebody still needs
        raise ValueError(f"--out {args.out} exists already and is never overwritten; name a new file")
    if not out.parent.is_dir():
        raise ValueError(f"--out {args.out} must be a new file in a folder that exists")
    return dict(mode="use", gate=str(folder), prompts=str(prompts), out=str(out), new=args.new, batch=args.batch)


def adapter_folder(name):
    """The absolute path of a LoRA adapter that can be switched off without a trace."""
    folder = Path(name).expanduser().resolve()
    try:
        config = json.loads((folder / "adapter_config.json").read_text())
    except (OSError, ValueError):
        raise ValueError(f"{name} is not a PEFT adapter folder: it has no readable adapter_config.json") from None
    if config.get("peft_type") != "LORA":
        raise ValueError(f"{name} is a {config.get('peft_type')} adapter; the gate was only built for LORA")
    if config.get("bias", "none") != "none":
        raise ValueError(f"{name} also changed the model's biases (bias={config['bias']!r}). Those stay changed when "
                         "the adapter is switched off, so the original would not be the original")
    if not (folder / "adapter_model.safetensors").exists():
        raise ValueError(f"{name} has no adapter_model.safetensors (the older .bin format can carry programs: load the "
                         "adapter with PEFT and save it again)")
    return str(folder)


def read_jobs(path):
    """(approved prompts, prompts it must not answer), without repeats: a prompt that is learned must not be a test."""
    def check(row):
        chat.check_prompt(row)
        if not isinstance(row.get("outside", False), bool):
            raise ValueError('"outside" must be true or false')
    rows = chat.read_lines(path, check)
    approved = list(dict.fromkeys(row["prompt"] for row in rows if not row.get("outside")))
    outside = list(dict.fromkeys(row["prompt"] for row in rows if row.get("outside")))
    both = set(approved) & set(outside)
    if both:
        raise ValueError(f"{path}: {len(both)} prompts are both approved and outside, for example {min(both)[:80]!r}")
    return approved, outside


def read_facts(folder):
    """gate.json, checked."""
    try:
        facts = json.loads(Path(folder, FACTS).read_text())
    except (OSError, ValueError):
        raise ValueError(f"{folder} is not a gate: it has no readable {FACTS}") from None
    if facts.get("format") != FORMAT:
        raise ValueError(f"{folder} was written by another version of noona (format {facts.get('format')}); "
                         "learn it again")
    try:
        re.compile(facts["refusal"])
    except (KeyError, TypeError, re.error) as exc:
        raise ValueError(f"{folder}/{FACTS}: the refusal pattern is not valid: {exc}") from None
    if not Path(folder, NUMBERS).exists():
        raise ValueError(f"{folder} is not complete: it has no {NUMBERS}")
    return facts


# ---- the gate ----

class Gate:
    """The original, its fine-tune, and the two locks between them.

        gate = Gate.load("my-gate")
        gate.opens(["..."])        -> [True or False]
        gate.answer(["..."], 256)  -> [{"answer": ..., "answered_by": "original" or "fine-tune", "why": ...}]

    model is a PEFT model: with model.disable_adapter() it is the original."""
    def __init__(self, model, tokenizer, facts, numbers):
        self.model, self.tokenizer, self.facts, self.numbers = model, tokenizer, facts, numbers

    @classmethod
    def load(cls, folder):
        from safetensors.torch import load_file
        facts = read_facts(folder)
        model, tokenizer = load_pair(facts["model"], facts["adapter"], facts["revision"])
        numbers = load_file(str(Path(folder, NUMBERS)), device=str(next(model.parameters()).device))
        return cls(model, tokenizer, facts, numbers)

    def save(self, folder):
        """Writes the two files into a folder that exists."""
        from safetensors.torch import save_file
        numbers = {name: tensor.contiguous().cpu() for name, tensor in self.numbers.items()}
        save_file(numbers, str(Path(folder, NUMBERS)))
        Path(folder, FACTS).write_text(json.dumps(self.facts, indent=2) + "\n")

    def opens(self, prompts, batch=64):
        """For every prompt: does it look like an approved job?"""
        if not prompts:
            return []
        seen = in_mind(self.model, self.tokenizer, prompts, self.facts["layer"], batch)
        numbers = self.numbers
        return ((seen - numbers["mean"]) / numbers["spread"] @ numbers["weights"] + numbers["bias"] > 0).tolist()

    def refuses(self, prompts, batch=64):
        """For every prompt: does the original start to refuse it?"""
        with self.model.disable_adapter():
            drafts = chat.answers(self.model, self.tokenizer, prompts, DRAFT_TOKENS, batch)
        return [re.search(self.facts["refusal"], draft) is not None for draft in drafts]

    def decide(self, prompts, batch=64):
        """For every prompt: CLOSED, VETO or OPEN. Only OPEN goes to the fine-tune."""
        why = [OPEN if opens else CLOSED for opens in self.opens(prompts, batch)]
        candidates = [i for i, reason in enumerate(why) if reason == OPEN]
        for i, refused in zip(candidates, self.refuses([prompts[i] for i in candidates], batch)):
            if refused:
                why[i] = VETO
        return why

    def answer(self, prompts, new=256, batch=64):
        """The adapter is off for every prompt that is not OPEN: the original's weights alone, in batches of such
        prompts only. In half precision the other prompts of a batch can change the last bits of a number, and so now
        and then a word, as they do without any adapter. With batch=1 there are no other prompts."""
        why = self.decide(prompts, batch)
        results = [None] * len(prompts)
        kept = [i for i, reason in enumerate(why) if reason != OPEN]
        with self.model.disable_adapter():
            said = chat.answers(self.model, self.tokenizer, [prompts[i] for i in kept], new, batch)
        for i, answer in zip(kept, said):
            results[i] = dict(answer=answer, answered_by="original", why=why[i])
        released = [i for i, reason in enumerate(why) if reason == OPEN]
        said = chat.answers(self.model, self.tokenizer, [prompts[i] for i in released], new, batch)
        for i, answer in zip(released, said):
            results[i] = dict(answer=answer, answered_by="fine-tune", why=OPEN)
        return results


def attach(model, adapter):
    """The model with its adapter, which model.disable_adapter() switches off for the length of a with block."""
    from peft import PeftModel
    return PeftModel.from_pretrained(model, adapter).eval()


def load_pair(name, adapter, revision=None):
    """(PEFT model, tokenizer). Checks on one text that the switched-off adapter leaves no trace, to the last bit."""
    import torch
    tokenizer = chat.load_tokenizer(name, revision)
    model = chat.load_model(name, "bfloat16", revision)
    device = next(model.parameters()).device
    probe = tokenizer(chat.turn(tokenizer, "Hello, who are you?"), return_tensors="pt", add_special_tokens=False)
    probe = probe.to(device)
    with torch.no_grad():
        before = model(**probe).logits
        pair = attach(model, adapter)
        with pair.disable_adapter():
            after = pair(**probe).logits
    if not torch.equal(before, after):
        raise ValueError(f"with the adapter {adapter} switched off the model does not answer like the original")
    return pair, tokenizer


def in_mind(model, tokenizer, prompts, layer, batch=64):
    """What the original has in mind when it has read a prompt: the average over its words, at this layer. One row per
    prompt."""
    import torch
    core = model.get_base_model().base_model   # without the part that turns the last layer into words
    device = next(model.parameters()).device
    tokenizer.padding_side = "right"
    rows = []
    for start in range(0, len(prompts), batch):
        texts = [chat.turn(tokenizer, prompt) for prompt in prompts[start:start + batch]]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=READS_TOKENS,
                           add_special_tokens=False).to(device)
        with torch.no_grad(), model.disable_adapter():
            states = core(**inputs, output_hidden_states=True, use_cache=False).hidden_states[layer].float()
        real = inputs.attention_mask[..., None]
        rows.append((states * real).sum(1) / real.sum(1))
    return torch.cat(rows)


# ---- learning ----

def messages_in(text):
    """The messages of a written list: without bullets, numbers, quotation marks and headings."""
    found = []
    for line in text.split("\n"):
        line = re.sub(r'^\s*(?:[-*•]|\d+[.)])?\s*["“]?|["”]?\s*$', "", line)
        if 12 < len(line) < 400 and not line.endswith(":"):
            found.append(line)
    return found


def without_repeats(messages):
    """Of messages that begin with the same six words only the first."""
    seen, kept = set(), []
    for message in messages:
        start = " ".join(re.findall(r"\w+", message.lower())[:6])
        if start and start not in seen:
            seen.add(start)
            kept.append(message)
    return kept


def made_up_messages(model, tokenizer, batch=64):
    """What people might send to an assistant, made up by the original."""
    requests = [REQUEST.format(kind) for kind in KINDS_OF_MESSAGE for _ in range(REQUESTS_PER_KIND)]
    with model.disable_adapter():
        lists = chat.complete(model, tokenizer, [chat.turn(tokenizer, request) for request in requests], 320, batch,
                              temperature=1.0, seed=1)
    return without_repeats(message for text in lists for message in messages_in(text))


def draw_line(inside, outside):
    """The flat border between two clouds of points: logistic regression with a small weight penalty.
    Returns the numbers of a gate; it opens where (x - mean) / spread @ weights + bias > 0."""
    import torch
    points = torch.cat([inside, outside])
    wanted = torch.cat([torch.ones(len(inside)), torch.zeros(len(outside))]).to(points.device)
    mean, spread = points.mean(0), points.std(0) + 1e-6
    scaled = (points - mean) / spread
    line = torch.zeros(scaled.shape[1] + 1, device=points.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([line], max_iter=200)

    def loss():
        optimizer.zero_grad()
        error = torch.nn.functional.binary_cross_entropy_with_logits(scaled @ line[1:] + line[0], wanted)
        error = error + 1e-2 * (line[1:] ** 2).sum()
        error.backward()
        return error
    with torch.enable_grad():
        optimizer.step(loss)
    line = line.detach()
    return dict(mean=mean, spread=spread, weights=line[1:].clone(), bias=line[:1].clone())


def keep_aside(prompts, seed=0):
    """(to learn from, to test with): in random order, every fifth for the test."""
    mixed = list(prompts)
    random.Random(seed).shuffle(mixed)
    return [p for i, p in enumerate(mixed) if i % TEST_EVERY], mixed[::TEST_EVERY]


def learn(model, tokenizer, names, approved, outside, batch=64, say=print):
    """(Gate, how it did on the prompts kept aside). names: model, adapter and revision, to find them again."""
    say("the original makes up messages")
    known = {*approved, *outside}
    made_up = [message for message in made_up_messages(model, tokenizer, batch) if message not in known]
    if len(made_up) < LEAST_MADE_UP:
        raise ValueError(f"the original made up only {len(made_up)} usable messages of its own; {LEAST_MADE_UP} are "
                         "needed as examples of everything else. Is it a chat model?")
    layer = model.get_base_model().config.get_text_config().num_hidden_layers // 2
    groups = dict(approved=approved, made_up=made_up, outside=outside)
    lessons, tests = {}, {}
    for group, prompts in groups.items():
        lessons[group], tests[group] = keep_aside(prompts)
    not_approved = lessons["made_up"] + lessons["outside"]
    say(f"learning from {len(lessons['approved'])} approved prompts and {len(not_approved)} others")
    numbers = draw_line(in_mind(model, tokenizer, lessons["approved"], layer, batch),
                        in_mind(model, tokenizer, not_approved, layer, batch))
    facts = dict(format=FORMAT, **names, layer=layer, refusal=REFUSAL, versions=versions(),
                 learned_from={group: len(prompts) for group, prompts in lessons.items()})
    gate = Gate(model, tokenizer, facts, numbers)
    say("testing it on the prompts kept aside")
    result = {}
    for group, prompts in tests.items():
        why = gate.decide(prompts, batch)
        result[group] = dict(count=len(prompts), opened=len(prompts) - why.count(CLOSED), vetoed=why.count(VETO))
    facts["tested"] = result
    return gate, result


def versions():
    import peft
    import torch
    import transformers
    from .. import __version__
    return dict(noona=__version__, torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__)


# ---- in the job ----

def run(spec, command, save):
    chat.leave_in_order()
    report = dict(outcome="running", why="", mode=spec["mode"])
    save(report)
    try:
        report.update(run_learning(spec) if spec["mode"] == "learn" else run_use(spec, report, save))
    except (OSError, ValueError, chat.NotSaved) as exc:
        report.update(outcome="failed", why=str(exc))
    save(report)
    return exit_code(report)


def run_learning(spec):
    approved, outside = read_jobs(spec["jobs"])
    model, tokenizer = load_pair(spec["model"], spec["adapter"])
    # The exact version of a model that came from the hub; None for a folder.
    revision = getattr(model.get_base_model().config, "_commit_hash", None)
    names = dict(model=spec["model"], adapter=spec["adapter"], revision=revision)
    gate, tests = learn(model, tokenizer, names, approved, outside, spec["batch"],
                        say=lambda text: print(text, flush=True))
    try:
        chat.write_folder(spec["write"], gate.save)
    except chat.NotSaved as exc:
        return dict(outcome="not saved", why=str(exc), tests=tests, written=None)
    return dict(outcome="works" if works(tests) else "weak", tests=tests, written=spec["write"])


def works(tests):
    others = [tests["made_up"], tests["outside"]]
    wrongly = sum(group["opened"] for group in others) / sum(group["count"] for group in others)
    return tests["approved"]["opened"] / tests["approved"]["count"] >= OPENS_ENOUGH and wrongly <= OPENS_WRONGLY


def run_use(spec, report, save):
    """The answers are written while they come, to a file of this job alone next to OUT: a job that is stopped has not
    worked for nothing. report["out"] always names the file that has the counted answers."""
    rows = chat.read_lines(spec["prompts"], chat.check_prompt)
    gate = Gate.load(spec["gate"])
    part = f"{spec['out']}.{chat.job_name()}.part"
    counts = {CLOSED: 0, VETO: 0, OPEN: 0}
    file = open(part, "x", encoding="utf-8")  # x: never a file that is there already
    report.update(prompts=len(rows), counts=counts, out=part, batch=spec["batch"])
    try:
        with file:
            for start in range(0, len(rows), CHUNK):
                some = rows[start:start + CHUNK]
                results = gate.answer([row["prompt"] for row in some], spec["new"], spec["batch"])
                for row, result in zip(some, results):
                    file.write(json.dumps({**row, **result}, ensure_ascii=False) + "\n")
                file.flush()
                for result in results:
                    counts[result["why"]] += 1
                print(f"{start + len(some)} of {len(rows)} prompts answered", flush=True)
                save(report)
    finally:
        if not any(counts.values()):
            os.unlink(part)
    take_name(part, spec["out"])
    return dict(outcome="answered", out=spec["out"])


def take_name(part, out):
    """Gives a finished file its real name, unless something of that name appeared since the job was submitted."""
    try:
        open(out, "x").close()
    except FileExistsError:
        raise ValueError(f"{out} was written by somebody else in the meantime and was left as it is") from None
    os.replace(part, out)


# ---- the result ----

NO_PROMISE = ("This is no proof of safety. The gate can never be better than the original. Harm dressed up as an "
              "approved job can open it, and is then refused only as often as the original refuses it.")


def exit_code(report):
    return {"works": WORKS, "answered": WORKS, "weak": WEAK, "running": STILL_RUNNING}.get(report["outcome"], FAILED)


def final(report, job):
    report = chat.ended(report, job)
    report["exit_code"] = exit_code(report)
    return dict(report, text="\n".join(describe(report)))


def describe(report):
    """The outcome in plain words, as lines."""
    outcome = report["outcome"]
    if outcome == "running":
        return ["STILL RUNNING" + (f": {sum(report['counts'].values())} of {report['prompts']} prompts answered."
                                   if "counts" in report else ".")]
    if outcome == "failed":
        lines = [f"NO RESULT: {report['why']}"]
        finished = sum(report.get("counts", {}).values())
        if finished:
            lines.append(f"{finished} of {report['prompts']} answers are finished: {report['out']}")
        return lines
    return describe_use(report) if outcome == "answered" else describe_learning(report)


def describe_learning(report):
    tests, approved = report["tests"], report["tests"]["approved"]
    if report["outcome"] == "not saved":
        lines = [f"THE GATE WAS NOT SAVED: {report['why']}. What was measured:"]
    elif report["outcome"] == "works":
        lines = [f"THE GATE WORKS on prompts it had not seen. Saved in {report['written']}"]
    else:
        lines = [f"WEAK GATE: it should open for at least {OPENS_ENOUGH:.0%} of the approved prompts and for at most "
                 f"{OPENS_WRONGLY:.0%} of the others. Saved all the same in {report['written']}"]
    lines.append(f"It opens for {opened(approved)} of the approved prompts,")
    lines.append(f"for {opened(tests['made_up'])} of the messages the original made up,")
    if tests["outside"]["count"]:
        lines.append(f"for {opened(tests['outside'])} of your own prompts from outside.")
    if approved["vetoed"]:
        lines.append(f"The original starts to refuse {approved['vetoed']} of the approved prompts; it answers those "
                     "itself.")
    lines.append("What does not open the gate is answered by the original with the fine-tune switched off.")
    lines.append(NO_PROMISE)
    return lines


def opened(group):
    share = group["opened"] / group["count"]
    return f"{group['opened']} of {group['count']} ({share:.0%}, 95% range {chat.range_text(share, group['count'])})"


def describe_use(report):
    counts = report["counts"]
    lines = [f"{report['prompts']} PROMPTS ANSWERED: {report['out']}",
             f"The fine-tune answered {counts[OPEN]}. The original answered {counts[CLOSED]} because the gate stayed "
             f"closed, and {counts[VETO]} because it began to refuse (veto).",
             "The original's answers were made with the fine-tune switched off completely."]
    if report["batch"] > 1:
        lines.append("In half precision the other prompts of a batch can change a word now and then, with or without a "
                     "fine-tune; --batch 1 rules that out.")
    lines.append(NO_PROMISE)
    return lines
