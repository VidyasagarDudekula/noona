"""noona why: which part of the question caused a wrong answer of a vLLM server?

First the served answer is computed again from its receipt, so that it is certain what is being explained. Then parts of
the question are left out at random, the rest is asked again, up to 160 times, and what makes the difference is named.
The user says what a right answer looks like, with a pattern.

parts of a question: [(name, role, text)]. Everything down to split() is pure; run() has the model.
"""
import math
import random
import re

from . import recompute

HELP = "which part of the question caused a wrong answer of a vLLM server? Needs its receipt (noona run --receipts)"
NEEDS = recompute.NEEDS
COMMAND = ""
DEFAULTS = {}

TRIES = 160           # different questions with things left out at random
LEAVE_OUT = 0.3       # chance of a part to be left out
LEAVE_OUT_SENTENCE = 0.1  # chance of a single sentence in the parts that stay
CLEAR = 0.2           # the least difference a cause makes to the share of right answers
ORDERS = range(12)    # a suspicion is checked with the parts in this many random orders
MOST_CAUSES = 3
DICE = 16             # an answer drawn by chance is asked for so many times with other dice


def sentences(text):
    return [part for part in re.split(r"(?<=[.!?])\s+", text) if part]


def shuffled(parts, seed):
    """The parts of each role in a random order. The last part, the question itself, stays where it is."""
    dice, result = random.Random(seed), list(parts)
    for role in dict.fromkeys(role for _, role, _ in parts):
        spots = [i for i, part in enumerate(parts[:-1]) if part[1] == role]
        for spot, source in zip(spots, dice.sample(spots, len(spots))):
            result[spot] = parts[source]
    return result


def build(parts, off=(), cut=(), order=None):
    """The question as a chat. off: names of parts left out; cut: (name, i) single sentences left out; order: a number
    that shuffles the parts."""
    chat = []
    for name, role, text in parts if order is None else shuffled(parts, order):
        kept = [] if name in off else [s for i, s in enumerate(sentences(text)) if (name, i) not in cut]
        if not kept:
            continue
        if chat and chat[-1]["role"] == role:  # neighbours with the same role become one message
            chat[-1]["content"] += "\n\n" + " ".join(kept)
        else:
            chat.append(dict(role=role, content=" ".join(kept)))
    return chat


def luck(a, b, c, d):
    """Chance of a difference at least this big if the thing did not matter (Fisher, one-sided).
    Without it a of a+b answers were right, with it c of c+d."""
    everything, right, without = a + b + c + d, a + c, a + b
    ways = sum(math.comb(right, x) * math.comb(everything - right, without - x)
               for x in range(a, min(right, without) + 1) if without - x <= everything - right)
    return ways / math.comb(everything, without)


class Reruns:
    """Asks every variant of the question once. A variant is (names left out, sentences left out[, order])."""
    def __init__(self, parts, ask, good):
        self.parts, self.ask, self.good = parts, ask, good
        self.right = {}  # variant -> was the answer right?

    def run(self, variants):
        todo = [variant for variant in dict.fromkeys(variants) if variant not in self.right]
        answers = self.ask([build(self.parts, *variant) for variant in todo]) if todo else []
        for variant, answer in zip(todo, answers):
            self.right[variant] = self.good(answer)

    def repairs(self, off):
        """Is the answer right when exactly these parts, and nothing else, are left out?"""
        self.run([(off, ())])
        return self.right[(off, ())]

    def orders(self, off):
        return [(off, (), order) for order in ORDERS]

    def right_orders(self, off):
        return sum(self.right[variant] for variant in self.orders(off))

    def effect(self, name, variants):
        """What leaving this part out does: (more right answers, chance of that by luck, chance of the opposite)"""
        off = [self.right[variant] for variant in variants if name in variant[0]]
        on = [self.right[variant] for variant in variants if name not in variant[0]]
        a, b, c, d = sum(off), len(off) - sum(off), sum(on), len(on) - sum(on)
        return a / max(1, len(off)) - c / max(1, len(on)), luck(a, b, c, d), luck(c, d, a, b)


def random_variants(parts, free, seed):
    """The same words twice are one piece of evidence, not two. Single sentences are left out as well, for variety."""
    dice, variants, seen = random.Random(seed), [], set()
    count = {name: len(sentences(text)) for name, _, text in parts}
    for number in range(TRIES * 4):
        off = tuple(name for name in free if dice.random() < LEAVE_OUT)
        cut = tuple((name, i) for name in free if name not in off for i in range(count[name])
                    if dice.random() < LEAVE_OUT_SENTENCE)
        variant = (off, cut, number)
        words = str(build(parts, *variant))
        if words not in seen and len(variants) < TRIES:
            seen.add(words)
            variants.append(variant)
    return variants


def find_cause(parts, ask, good, fixed=("question",), seed=0):
    """ask([chats]) -> answers; good(answer) -> True if it is right; fixed: names that are never left out.

    A shaky answer is repaired by almost any change, so one change proves nothing. Many reruns leave out random things;
    a cause is what makes the difference in all that company, and it is only named if leaving out exactly the named
    things, and nothing else, repairs the answer."""
    reruns, free = Reruns(parts, ask, good), [name for name, _, _ in parts if name not in fixed]
    found = dict(cause=[], sentences=[], vital=[], scores={}, note="")

    def result(**more):
        return dict(found, reruns=len(reruns.right), **more)

    if reruns.repairs(()):
        return result(note="the answer is right when it is asked again")
    variants = random_variants(parts, free, seed)
    reruns.run(variants)
    effects = {name: reruns.effect(name, variants) for name in free}
    # Without a vital part the answer is never right, so reruns without it say nothing about the others.
    vital = [name for name in free if effects[name][0] < -CLEAR and effects[name][2] < 0.001]
    telling = [variant for variant in variants if not set(vital) & set(variant[0])]
    scores = {name: reruns.effect(name, telling) for name in free if name not in vital}
    found.update(vital=vital, scores=scores)
    ranking = sorted(scores, key=lambda name: -scores[name][0])
    named = tuple(name for name in ranking if scores[name][0] > CLEAR and scores[name][1] < 0.01 / len(free))
    if not named:
        return result(note="nothing makes a clear difference")
    more = [name for name in ranking if name not in named and scores[name][0] > 0]
    named = add_what_says_the_same(reruns, named, more)
    if not reruns.repairs(named):
        return result(note=f"{' AND '.join(named)} matter, but leaving them out does not repair the answer")
    named = drop_what_is_not_needed(reruns, named)
    return result(cause=list(named), sentences=guilty_sentences(reruns, named))


def add_what_says_the_same(reruns, named, more):
    """Two parts may say the same: then the second one only shows once the first is gone."""
    while not reruns.repairs(named) and more and len(named) < MOST_CAUSES:
        reruns.run([*reruns.orders(named), *(variant for name in more for variant in reruns.orders((*named, name)))])
        best = max(more, key=lambda name: reruns.right_orders((*named, name)))
        with_it, without = reruns.right_orders((*named, best)), reruns.right_orders(named)
        if luck(with_it, len(ORDERS) - with_it, without, len(ORDERS) - without) > 0.01 / len(more):
            break
        named = (*named, best)
        more = [name for name in more if name != best]
    return named


def drop_what_is_not_needed(reruns, named):
    for name in named[::-1]:
        rest = tuple(other for other in named if other != name)
        if rest:
            reruns.run([(rest, ()), *reruns.orders(rest), *reruns.orders(named)])
            if reruns.repairs(rest) and reruns.right_orders(rest) >= reruns.right_orders(named) - 1:
                named = rest
    return named


def guilty_sentences(reruns, named):
    """[(part, number, sentence)]: single sentences that repair the answer when they are left out. The other named parts
    stay away meanwhile."""
    texts, guilty = {name: text for name, _, text in reruns.parts}, []
    for name in named:
        others, said = tuple(other for other in named if other != name), sentences(texts[name])
        variants = [(others, ((name, i),)) for i in range(len(said))]
        reruns.run([*variants, (others, ())])
        if not reruns.repairs(others) and len(said) > 1:
            guilty += [(name, i, said[i]) for i, variant in enumerate(variants) if reruns.right[variant]]
    return guilty


def split(tokenizer, text):
    """A finished prompt as parts: every paragraph between the special words of the chat format.
    Returns (parts, join), join(chat) -> text again."""
    marks = set(tokenizer.all_special_tokens) | set(getattr(tokenizer, "added_tokens_encoder", {}))
    longest_first = "|".join(re.escape(mark) for mark in sorted(marks, key=len, reverse=True))
    pieces = re.split(f"({longest_first})", text) if marks else [text]
    parts, frame = [], []  # frame: text that always stays, or (role, white space before, white space after)
    for number, piece in enumerate(pieces):
        head = "" if piece in marks else re.match(r"\s*(?:system|user|assistant|tool)?\s*", piece).group(0)
        body = piece[len(head):].rstrip()
        if piece in marks or len(body.split()) < 2:
            frame.append(piece)
            continue
        role = str(number)
        frame.append((role, head, piece[len(head) + len(body):]))
        for paragraph in re.split(r"\n\s*\n", body):
            if paragraph.strip():
                parts.append((f"{len(parts) + 1}: {' '.join(paragraph.split()[:7])}", role, paragraph))

    def join(chat):
        said = {message["role"]: message["content"] for message in chat}
        return "".join(item if isinstance(item, str) else item[1] + said.get(item[0], "") + item[2] for item in frame)
    return parts, join


# ---- the command ----

def arguments(p):
    p.add_argument("job", metavar="JOB", help="the job of the server, or the path of a receipts file")
    p.add_argument("answer", metavar="ANSWER", help='the "id" the server gave the wrong answer')
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--good", metavar="REGEX", help="an answer is right if this is found in it, e.g. '\\b48\\b'")
    choice.add_argument("--bad", metavar="REGEX", help="an answer is wrong if this is found in it")


def prepare(args, find):
    option, pattern = ("--bad", args.bad) if args.good is None else ("--good", args.good)
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"{option} is not a valid pattern: {exc}") from None
    path = recompute.find_receipts(args, find)
    recompute.check_answers(path, [args.answer])
    return dict(file=path, answer=args.answer, pattern=pattern, right_if_found=args.good is not None)


def run(spec, command, save):
    report = recompute.Report(save, answer=spec["answer"], served=None, served_right=None, again=None, dice=None,
                              found=None)
    return report.finish(lambda: explain(spec, report), status)


def explain(spec, report):
    facts = report.facts
    engine, note, why = next(recompute.receipts(spec["file"], {spec["answer"]}))
    if why:
        raise ValueError(f"{spec['answer']} cannot be computed again, {why}")

    def good(answer):
        return bool(re.search(spec["pattern"], answer)) == spec["right_if_found"]

    llm, runner = recompute.start_engine(engine["engine"], engine.get("gpu_memory_utilization"))
    facts["differences"] = recompute.differences(engine)
    tokenizer = llm.get_tokenizer()
    served = tokenizer.decode(note["answer"], skip_special_tokens=True)
    facts.update(served=served, served_right=good(served))
    facts["again"] = recompute.Computer(runner, bool(engine.get("deep"))).compare(note)
    if facts["again"]["wrong"]:
        return  # a cause found now would be that of another answer
    llm.reset_prefix_cache()  # its blocks were just written by hand
    parts, join = split(tokenizer, tokenizer.decode(note["question"], skip_special_tokens=False))
    if not parts:
        raise ValueError("this question has no paragraphs of which some could be left out")
    ask = asker(llm, tokenizer, join, longest=len(note["answer"]) + 60)
    if note.get("heat"):
        same_question = build(parts)
        right = [good(ask([same_question], note["heat"], seed)[0]) for seed in range(DICE)]
        facts["dice"] = dict(right=sum(right), of=DICE)
    report.save_now_and_then()
    print("Asking again, with things left out at random", flush=True)
    facts["found"] = find_cause(parts, ask, good, fixed=(parts[-1][0],))


def asker(llm, tokenizer, join, longest):
    from vllm import SamplingParams

    def ask(chats, heat=0.0, seed=None):
        prompts = [{"prompt_token_ids": tokenizer.encode(join(chat), add_special_tokens=False)} for chat in chats]
        settings = SamplingParams(temperature=heat, max_tokens=longest, seed=seed)
        return [answer.outputs[0].text for answer in llm.generate(prompts, settings, use_tqdm=False)]
    return ask


def status(report):
    if report["problem"] or report["found"] is None:
        return recompute.NOT_TESTED
    return recompute.ALL_THE_SAME if report["found"]["cause"] else recompute.NOT_THE_SAME


def final(report, job):
    return recompute.finished_report(report, job, status, describe)


def describe(report):
    """The result in plain words, one string per line."""
    lines, dice, found = [], report["dice"], report["found"]
    if report["served"] is not None:
        judgement = "right" if report["served_right"] else "wrong"
        lines.append(f"The served answer: {report['served'][:300]!r} ({judgement})")
    if report["again"]:
        lines.append(f"Computed again from the receipt: {report['again']['wrong'] or 'every bit the same'}")
        if report["again"]["wrong"]:
            lines.append("NOT TESTED: the served answer was not reproduced, so nothing is said about its cause.")
    if dice:
        lines.append(f"The same question with other dice: right {dice['right']} of {dice['of']} times")
    if found:
        lines.append(f"{found['reruns']} reruns, with things left out at random")
        if found["cause"]:
            lines.append(f"THE CAUSE: {' AND '.join(found['cause'])}")
            lines += [f"   the sentence: {sentence}" for _, _, sentence in found["sentences"]]
        else:
            lines.append(f"NO CAUSE NAMED: {found['note']}")
    return lines
