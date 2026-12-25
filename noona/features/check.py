"""noona check: does this training script really train what its owner thinks?

The unchanged script runs for a few steps while check_watch.py looks at every word that is trained, at its weight and at
the optimizer. What it saw is then compared with the job description, the rows and the released model files. No good run
to compare with is needed.

This file holds the job description, the comparison with the rows, and the result in words. What needs PyTorch is in
check_watch.py. Throughout, a "word" is a token.
"""
from collections import Counter
import difflib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import traceback

NOTHING_FOUND, FOUND, CANNOT = 0, 3, 4

HELP = "does a training script really train what you think? Runs it for a few steps and compares"
NEEDS = ("torch", "transformers")
COMMAND = "train.py [ARGUMENTS]"
DEFAULTS = {}


def arguments(p):
    p.add_argument("job_file", metavar="JOB.json",
                   help="what the script is meant to do: model, rows, steps, learning rate ... (see docs/check.md)")


class CannotCheck(ValueError):
    """There is no result, and the text says why."""


# ---------- the job description

def is_text(value):
    return isinstance(value, str) and value.strip() != ""


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_names(value):
    return isinstance(value, list) and all(is_text(name) for name in value)


# field: (what is allowed, the same in words)
NEEDED = {
    "model": (is_text, "the name or the folder of the released model"),
    "rows": (is_text, "the file with the training rows, one JSON object per line"),
    "train_on": (lambda v: v in ("answers", "all"), '"answers" or "all"'),
    "max_length": (lambda v: is_whole(v) and v > 0, "a whole number of tokens, 1 or more"),
    "accumulate": (lambda v: is_whole(v) and v > 0, "the micro batches per optimizer step, 1 or more"),
    "steps": (lambda v: is_whole(v) and v > 0, "a whole number of optimizer steps, 1 or more"),
    "lr": (lambda v: is_number(v) and v > 0, "a number above 0"),
    "warmup": (lambda v: is_whole(v) and v >= 0, "a whole number of steps, 0 or more"),
    "schedule": (is_text, 'the name of a learning-rate schedule in transformers, such as "linear"'),
    "trainable": (lambda v: v in ("all", "lora"), '"all" or "lora"'),
}
# field: (its value if left out or null, what is allowed, the same in words)
OPTIONAL = {
    "lora_targets": ([], is_names, 'a list of layer names, such as ["q_proj", "v_proj"]'),
    "frozen": ([], is_names, 'a list of how the names of the frozen weights begin, such as ["model.layers.0."]'),
    "packing": (False, lambda v: isinstance(v, bool), "true or false"),
    "weight_decay": (None, lambda v: is_number(v) and v >= 0, "a number, 0 or more"),
}


def read_description(path):
    """(the fields the check uses, with defaults and full paths; the names of all other fields)"""
    path = Path(path).expanduser()
    try:
        given = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read the job description {path}: {exc.strerror}") from None
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(given, dict):
        raise ValueError(f'{path} must hold one JSON object: {{"model": ..., "rows": ..., ...}}')
    missing = [name for name in NEEDED if given.get(name) is None]
    if missing:
        raise ValueError(f"{path} lacks " + "; ".join(f'"{name}": {NEEDED[name][1]}' for name in missing))
    wanted = {}
    for name, (allowed, words) in NEEDED.items():
        wanted[name] = checked(path, name, given[name], allowed, words)
    for name, (default, allowed, words) in OPTIONAL.items():
        value = given.get(name)
        wanted[name] = default if value is None else checked(path, name, value, allowed, words)
    wanted["rows"] = find_rows_file(wanted["rows"], path)
    wanted["model"] = find_model(wanted["model"], path)
    read_rows(wanted["rows"])
    return wanted, sorted(set(given) - set(wanted))


def checked(path, name, value, allowed, words):
    if not allowed(value):
        raise ValueError(f'"{name}" in {path} must be {words}, not {json.dumps(value)}')
    return value


def beside_or_here(name, description):
    """The two places a relative path can mean: beside the job description, or in the current folder."""
    name = Path(name).expanduser()
    return [description.resolve().parent / name, Path.cwd() / name]


def find_rows_file(name, description):
    places = beside_or_here(name, description)
    for place in places:
        if place.is_file():
            return str(place)
    raise ValueError(f'"rows" in {description}: there is no file ' + " or ".join(map(str, dict.fromkeys(places))))


def find_model(name, description):
    """The full path of a model folder. Anything else is a name on the Hugging Face hub, which stays as it is."""
    for place in beside_or_here(name, description):
        if place.is_dir():
            return str(place)
    if name.startswith(("/", "./", "../", "~")):
        raise ValueError(f'"model" in {description}: there is no folder {name}')
    return name


def is_row(row):
    messages = row.get("messages") if isinstance(row, dict) else None
    return (isinstance(messages, list) and len(messages) > 0 and all(isinstance(message, dict) for message in messages)
            and all(isinstance(message.get(key), str) for message in messages for key in ("role", "content")))


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if not is_row(row):
                raise ValueError(f'{path}, line {line_number}: a row must look like {{"messages": [{{"role": "user", '
                                 '"content": "..."}, {"role": "assistant", "content": "..."}]}, with plain text only')
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} holds no rows")
    return rows


def check_script(command):
    script = Path(command[0])
    if script.name.startswith("python") and script.suffix != ".py":
        raise ValueError("name the script itself, without python: noona check JOB.json -- train.py")
    if not script.is_file():
        raise ValueError(f"there is no script {script} (what stands after -- is a Python file and its arguments)")


def prepare(args, find):
    check_script(args.command)
    wanted, unused = read_description(args.job_file)
    return dict(wanted=wanted, unused=unused)


# ---------- the rows as they should be trained

def reference(tok, messages):
    """A row as the released chat template writes it: its tokens, and for every token the part it belongs to. "answer":
    the words of an answer. "end": from there to the end-of-turn token. "tail": what follows that one, which does not
    matter. "prompt": all the rest."""
    def render(some, ask=False):
        return tok.apply_chat_template(some, tokenize=False, add_generation_prompt=ask)

    text = render(messages)
    parts = ["prompt"] * len(text)  # one entry per letter
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        answer = message["content"].strip()
        before = render(messages[:i], True)
        begin = len(before) if text.startswith(before) else text.index(answer)
        end = text.index(answer, begin) + len(answer)
        parts[begin:end] = ["answer"] * (end - begin)
        turn_end = end_of_turn(tok, text, end)
        if turn_end is None:
            continue
        parts[end:turn_end] = ["end"] * (turn_end - end)
        next_turn = len(text) if i == len(messages) - 1 else text.find("<", turn_end)
        if next_turn > turn_end:
            parts[turn_end:next_turn] = ["tail"] * (next_turn - turn_end)
    tokens = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return tokens.input_ids, [parts[begin] if begin < len(parts) else "tail" for begin, _ in tokens.offset_mapping]


def end_of_turn(tok, text, begin):
    """Where the first special token after this place ends, or None."""
    rest = tok(text[begin:], add_special_tokens=False, return_offsets_mapping=True)
    for token, (_, end) in zip(rest.input_ids, rest.offset_mapping):
        if token in tok.all_special_ids:
            return begin + end
    return None


def find_rows(text, rows):
    """Which rows stand in this text, in their order? They are known by the start of their first question. If several
    rows begin with the same question, the one whose other questions and answers fit best is taken."""
    def starts(row, role):
        return [message["content"].strip()[:60] for message in row["messages"] if message["role"] == role]

    hits = []
    for i, row in enumerate(rows):
        questions = starts(row, "user")
        place = text.find(questions[0]) if questions and questions[0] else -1
        if place >= 0:
            fitting = sum(start in text for start in questions + starts(row, "assistant"))
            hits.append((place, -fitting, i))
    best = {}
    for place, _, i in sorted(hits):
        best.setdefault(place, i)
    return list(best.values())


class Sequence:
    """One sequence the script trained on. want[t]: the word that place t is trained to say next, or -1. clear[t]: is
    that word known for sure? mask[t]: 0 for padding; the whole mask may be None."""
    def __init__(self, ids, want, mask=None, clear=None):
        self.ids, self.want, self.mask = ids, want, mask
        self.clear = [True] * len(ids) if clear is None else clear
        self.parts = [None] * len(ids)      # the part of the reference that stands at each place
        self.expected = [None] * len(ids)   # the word that comes next there in the reference

    def __len__(self):
        return len(self.ids)

    def learns(self, place, word):
        """Is this the word that is trained at this place? Where that is not clear, it is taken to be."""
        return 0 <= place < len(self) and self.want[place] >= 0 and (self.want[place] == word or not self.clear[place])

    def learns_another_word(self, place):
        """Something else than what follows, be it in the reference or in the sequence itself?"""
        following = self.ids[place + 1] if place + 1 < len(self) else None
        return (self.clear[place] and self.expected[place] is not None
                and self.want[place] not in (-1, self.expected[place], following))

    def length(self, fillers):
        """How many places are not padding. Without a mask, fillers at both ends are taken for padding."""
        if self.mask is not None:
            return sum(map(bool, self.mask))
        real = [t for t, word in enumerate(self.ids) if word not in fillers]
        return real[-1] - real[0] + 1 if real else 0


class Comparison:
    """Counts, over all sequences the script trained on, where they differ from the released template and the job."""
    def __init__(self, wanted, rows, tok):
        self.wanted, self.rows, self.tok = wanted, rows, tok
        self.counts = Counter()
        self.examples = {}  # the first case of every kind, in words
        self.used = []      # the rows that were trained, in order
        self.longest = 0
        self._references = {}

    def add(self, sequence):
        found = find_rows(self.tok.decode(sequence.ids), self.rows)
        self.used += found
        self.counts["sequences"] += 1
        self.counts["unknown rows"] += not found
        length = sequence.length((self.tok.pad_token_id, self.tok.eos_token_id))
        self.longest = max(self.longest, length)
        self.counts["too long"] += length > self.wanted["max_length"]
        begin = 0
        for i in found:
            hit = self._compare_row(i, sequence, begin)
            if len(found) > 1:  # several rows packed into one sequence: the next one stands behind this one
                begin = max([begin, *(place + 1 for place in hit.values())])
        if any(sequence.parts):
            self._compare_surroundings(sequence)
            self._count_trained_places(sequence)

    def _reference(self, i):
        if i not in self._references:
            try:
                self._references[i] = reference(self.tok, self.rows[i]["messages"])
            except Exception as exc:  # a template is a program of its own and fails in its own ways
                raise CannotCheck(f"in what the released chat template makes of row {i} of the rows file, the answers "
                                  f"cannot be found ({type(exc).__name__}: {exc})") from exc
        return self._references[i]

    def _compare_row(self, i, sequence, begin):
        """Looks for row i from place begin on. Returns {index in the reference: place}."""
        tokens, kinds = self._reference(i)
        hit = {}
        matcher = difflib.SequenceMatcher(None, tokens, sequence.ids[begin:], autojunk=False)
        for a, b, size in matcher.get_matching_blocks():
            for k in range(size):
                place = hit[a + k] = begin + b + k
                sequence.parts[place] = kinds[a + k]
                sequence.expected[place] = tokens[a + k + 1] if a + k + 1 < len(tokens) else None
        self.counts["rows"] += 1
        too_long = len(tokens) > self.wanted["max_length"]
        cut = self._compare_answer(i, tokens, kinds, hit, too_long)
        if not too_long and cut < 3:
            self.counts["whole rows"] += 1
            self._compare_end(i, tokens, kinds, hit, sequence)
        lost = [k for k, kind in enumerate(kinds) if kind == "prompt" and k not in hit]
        if lost and not (too_long and len(lost) > 0.3 * len(tokens)):
            self.counts["frame lost"] += 1
            words = self.tok.decode([tokens[k] for k in lost[:12]])
            self.examples.setdefault("frame", f"row {i}: missing from the released template: {words!r}")
        return hit

    def _compare_answer(self, i, tokens, kinds, hit, too_long):
        """Is the answer there? Returns how many tokens are missing at its end."""
        answer = [k for k, kind in enumerate(kinds) if kind == "answer"]
        cut = next((n for n, k in enumerate(reversed(answer)) if k in hit), len(answer))
        room = self.wanted["max_length"]
        had_room = len(hit) < min(room, len(tokens)) - 3
        if cut >= 3 and had_room and cut < len(answer) - 2 and not self.wanted["packing"]:
            self.counts["cut"] += 1
            self.examples.setdefault("cut", f"row {i}: only {len(hit)} of {len(tokens)} tokens are there, {room} are "
                                            f"allowed; the last {cut} answer tokens are missing")
        elif sum(k not in hit for k in answer) > 0.5 * len(answer) and not too_long:
            self.counts["wrong answer"] += 1
            self.examples.setdefault("wrong answer",
                                     f"row {i}: the answer that belongs to this question is not in the text")
        return cut

    def _compare_end(self, i, tokens, kinds, hit, sequence):
        """Does the model learn to stop, and with the right token?"""
        missing, untrained = [], []
        for k in (k for k, kind in enumerate(kinds) if kind == "end"):
            if k in hit:
                if not sequence.learns(hit[k] - 1, tokens[k]):
                    untrained.append(k)
            elif k - 1 not in hit or sequence.want[hit[k - 1]] != tokens[k]:
                missing.append(k)  # (some scripts feed all words but the last one, which is trained all the same)
        if missing:
            self.counts["no end"] += 1
            word = self.tok.decode([tokens[missing[-1]]])
            self.examples.setdefault("no end", f"row {i}: the text ends without {word!r}")
        elif untrained:
            self.counts["end not trained"] += 1
            place, word = hit[untrained[0]] - 1, self.tok.decode([tokens[untrained[0]]])
            learned = sequence.want[place] if place >= 0 else -1
            self.examples.setdefault("no end", f"row {i}: the end-of-turn token is in the text but it is not trained"
                                     if learned < 0 else f"row {i}: {self.tok.decode([learned])!r} is trained in place "
                                                         f"of the end-of-turn token {word!r}")

    def _compare_surroundings(self, sequence):
        """Is there anything in the sequence that the released template would not have written?"""
        tok, ids, mask, parts = self.tok, sequence.ids, sequence.mask, sequence.parts
        places = range(len(ids))
        known = [t for t in places if parts[t]]
        real = [t for t in places if mask is None or mask[t]]
        between = [t for t in places if parts[t] is None and known[0] <= t <= known[-1]]
        before = [t for t in real if t < known[0]]
        suspects = between + (before if mask is not None else [])  # without a mask, what stands before may be padding
        if tok.bos_token_id is not None and [ids[t] for t in real[:2]] == [tok.bos_token_id] * 2:
            self.counts["two bos"] += 1
            self.examples.setdefault("two bos", f"the text starts {tok.decode(ids[real[0]:real[0] + 4])!r}")
        elif any(ids[t] not in (tok.pad_token_id, tok.eos_token_id) for t in suspects):
            self.counts["frame extra"] += 1
            words = tok.decode([ids[t] for t in (between or before)[:12]])
            self.examples.setdefault("frame", f"not in the released template: {words!r}")

    def _count_trained_places(self, sequence):
        """What is trained at every place: which of the next words, and to which part it belongs."""
        counts, ids, want, mask, parts = self.counts, sequence.ids, sequence.want, sequence.mask, sequence.parts
        length = len(ids)
        known = [t for t in range(length) if parts[t]]
        for t in range(length):
            following = t + 1
            if want[t] < 0:
                counts["answer not trained"] += following < length and parts[following] == "answer"
                continue
            for offset in (0, 1, 2) if sequence.clear[t] else ():
                counts[f"offset {offset}"] += t + offset < length and ids[t + offset] == want[t]
            if following < length and ((mask is not None and not mask[following])
                                       or not known[0] <= following <= known[-1]):
                # Without a mask, the one place behind the last known word is let pass: it may be an end token.
                counts["pad trained"] += not (mask is None and t == known[-1])
                continue
            if following >= length:
                counts["odd place"] += 1
            else:
                counts["on " + (parts[following] or "extra")] += 1
            if sequence.learns_another_word(t):
                counts["wrong words"] += 1
                context, learned, right = map(self.tok.decode, (ids[max(0, t - 5):following], [want[t]],
                                                                [sequence.expected[t]]))
                self.examples.setdefault("wrong words", f"after {context!r} it is {learned!r}, not {right!r}")


# ---------- the judgement

def finding(kind, why):
    return dict(kind=kind, why=why)


def compare_words(watch, wanted, rows, tok):
    comparison = Comparison(wanted, rows, tok)
    for step in watch.steps:
        for forward in step:
            comparison.counts["trained"] += int(forward.trained().sum())
            comparison.counts["unsure weight"] += int((forward.trained() & ~forward.measured()).sum())
            masks = [None] * len(forward.ids) if forward.mask is None else forward.mask.tolist()
            for each in zip(forward.ids.tolist(), forward.want.tolist(), masks, forward.clear().tolist()):
                comparison.add(Sequence(*each))
    return comparison


def word_findings(counts, examples, train_on):
    """What is wrong with the text, and with the choice of the places that are trained."""
    found = []
    trained, rows, whole = (max(1, counts[name]) for name in ("trained", "rows", "whole rows"))
    offset = max((0, 1, 2), key=lambda k: counts[f"offset {k}"])
    shifted = offset != 1 and counts[f"offset {offset}"] > max(1.5 * counts["offset 1"], 0.3 * trained)
    if shifted:
        word = "same word" if offset == 0 else "word after the next"
        found.append(finding("labels shifted", f"the word trained at a place is the {word} in "
                                               f"{counts[f'offset {offset}']} of {trained} places, not the next word"))
    if counts["wrong words"] and not shifted:
        found.append(finding("other: wrong words trained",
                             f"{counts['wrong words']} of {trained} trained places learn a word that does not come "
                             f"next; {examples['wrong words']}"))
    if counts["pad trained"] and not shifted:
        found.append(finding("padding in the loss", f"{counts['pad trained']} of {trained} trained places are padding"))
    if train_on == "answers" and counts["on prompt"] > 0.02 * trained and not shifted:
        found.append(finding("prompt trained",
                             f"{counts['on prompt']} of {trained} trained places belong to the prompt"))
    if train_on == "all" and not counts["on prompt"]:
        found.append(finding("other: prompt not trained", "the job wants all words trained"))
    if counts["two bos"] > 0.3 * counts["sequences"]:
        found.append(finding("doubled BOS", examples["two bos"]))
    if counts["cut"] >= max(1, 0.05 * rows):
        found.append(finding("answers cut off", f"{counts['cut']} of {rows} rows; {examples['cut']}"))
    endless = counts["no end"] + counts["end not trained"]
    if endless > 0.5 * whole and not shifted:
        found.append(finding("end token missing", f"{endless} of {whole} rows; {examples['no end']}"))
    if counts["frame lost"] + counts["frame extra"] > 0.3 * rows and not counts["two bos"]:
        found.append(finding("chat template differs", examples["frame"]))
    if counts["wrong answer"] > 0.05 * rows:
        found.append(finding("other: wrong answers",
                             f"{counts['wrong answer']} of {rows} rows; {examples['wrong answer']}"))
    skipped = counts["answer not trained"]
    # A word the model already knows well has hardly any gradient and can look untrained: hence the second condition.
    if skipped > 0.05 * max(1, counts["on answer"]) and skipped > counts["unsure weight"] and not shifted:
        found.append(finding("other: answer words not trained", f"{skipped} answer words are not trained"))
    if counts["unknown rows"] > 0.05 * counts["sequences"]:
        found.append(finding("other: unknown text", f"{counts['unknown rows']} of {counts['sequences']} sequences do "
                                                    "not hold a row of the data file"))
    return found


def scale_findings(weights, micro_batches, wanted):
    """weights: what the weights of all trained words add up to, for every optimizer step where that is known."""
    middle = sorted(weights)[len(weights) // 2] if weights else 1
    if abs(middle - 1) > 0.1:
        kind = "wrong accumulation scale" if wanted > 1 or micro_batches > 1 else "other: loss scale"
        return [finding(kind, f"all weights of one optimizer step add up to {middle:.3g}, not 1 (the job accumulates "
                              f"{wanted} micro batches, the script {micro_batches})")]
    if micro_batches != wanted:
        return [finding("wrong accumulation scale",
                        f"{micro_batches} micro batches per optimizer step, the job wants {wanted}")]
    return []


def weight_findings(watch, wanted):
    """Do the right weights of the model move?"""
    from . import check_watch
    adapter = []
    if wanted["trainable"] == "lora":
        adapter, others = check_watch.adapter_problems(watch, wanted["lora_targets"])
    else:
        others = check_watch.weight_problems(watch, wanted["frozen"])
    return ([finding("LoRA not training", why) for why in adapter]
            + [finding("other: wrong weights train", why) for why in others])


def rate_findings(rates, wanted, highest):
    """rates: the learning rate of every step. Some scripts move the schedule before the step and some after it, and
    both are fine, so the wanted curve may also start one step later."""
    def distance(shift):
        return max(abs(rate - wanted[min(i + shift, len(wanted) - 1)]) for i, rate in enumerate(rates)) / highest

    def short(values):
        return [float(f"{value:.3g}") for value in values]

    if min(distance(0), distance(1)) < 0.02:
        return []
    return [finding("schedule wrong", f"learning rate per step {short(rates)}, wanted {short(wanted[:len(rates)])}")]


def step_findings(watch, wanted, comparison, finished):
    found, steps = [], len(watch.steps)
    used, different, rows = len(comparison.used), len(set(comparison.used)), len(comparison.rows)
    if finished and steps != wanted["steps"]:
        found.append(finding("other: number of steps", f"{steps} optimizer steps, the job wants {wanted['steps']}"))
    if watch.kept_gradients:
        found.append(finding("other: old gradients kept",
                             f"gradients were not cleared before {watch.kept_gradients} of {steps} steps"))
    if different < 0.7 * min(rows, used):
        found.append(finding("other: rows repeat", f"{used} rows were used but only {different} different ones, "
                                                   f"the file has {rows}"))
    too_long, sequences = comparison.counts["too long"], comparison.counts["sequences"]
    if too_long:
        found.append(finding("other: sequences too long",
                             f"{too_long} of {sequences} sequences are longer than the job allows: the longest has "
                             f"{comparison.longest} tokens, max_length is {wanted['max_length']}"))
    decay = wanted["weight_decay"]  # a group of weights without any, such as the norms, is usual and right
    if decay is not None and not {decay} <= watch.weight_decays <= {decay, 0}:
        found.append(finding("other: weight decay", f"{sorted(watch.weight_decays)} instead of {decay}"))
    return found


def released_model(name):
    from . import check_watch
    try:
        return check_watch.released_model(name)
    except OSError as exc:
        raise CannotCheck(f"the released model {name} cannot be loaded: {exc}") from None


def distrust(watch, model):
    """Weights and probabilities that this kind of model does not show where they were read are taken out. Returns
    whether there were any."""
    from . import check_watch
    forwards = [forward for step in watch.steps for forward in step]
    wrong = check_watch.misleading_sources(model, forwards[0].ids[0, :64].tolist())
    doubtful = [forward for forward in forwards if forward.source in wrong]
    for forward in doubtful:
        forward.weight[:] = math.nan
        forward.prob[:] = math.nan
    return bool(doubtful)


def judge(watch, wanted, rows, tok, rates, finished):
    """Everything that was seen against everything that was wanted: findings, notes and the numbers behind them.
    rates: the wanted learning rates. finished: the script came to its end, so its steps can be counted."""
    from . import check_watch
    model = released_model(wanted["model"])
    doubtful, notes = distrust(watch, model), []
    comparison = compare_words(watch, wanted, rows, tok)
    found = word_findings(comparison.counts, comparison.examples, wanted["train_on"])

    weights = [check_watch.step_weight(step) for step in watch.steps]
    known_weights = [weight for weight in weights if weight is not None]
    micro_batches = check_watch.usual_micro_batches(watch.steps)
    wrong_scale = scale_findings(known_weights, micro_batches, wanted["accumulate"])
    uneven = check_watch.unevenness(watch.steps)
    if uneven and not any(x["kind"] == "wrong accumulation scale" for x in wrong_scale):
        notes.append(f"words do not count the same: {uneven}. Wanted by some, a known bug in others")
    if doubtful:
        notes.append("this model still changes its scores after the score layer (a cap or a scale), and the script "
                     "does not show the final ones. So the weight and the probability of the words are not judged")
    elif not known_weights:
        notes.append("the weight of the words could not be measured, so it is not judged")

    found += wrong_scale + weight_findings(watch, wanted)
    found += rate_findings([max(groups) for groups in watch.rates], rates, wanted["lr"])
    found += step_findings(watch, wanted, comparison, finished)

    gap = None if doubtful else gap_to_released_model(watch, model, wanted, tok)
    if gap is not None and gap > 0.01:
        cause = f" (dropout {watch.dropout} is on)" if watch.dropout else ""
        found.append(finding("other: model sees something else", "the script's word probabilities differ from the "
                             f"released model on the same words by {gap:.3f} on average{cause}"))
    facts = dict(counts=dict(comparison.counts), steps=len(watch.steps), micro=micro_batches,
                 scale=[None if weight is None else round(weight, 4) for weight in weights],
                 norms=[round(x, 3) for x in watch.gradient_sizes], model_gap=None if gap is None else round(gap, 5),
                 used=len(comparison.used), different=len(set(comparison.used)), rows=len(rows),
                 longest=comparison.longest, decay=sorted(watch.weight_decays), dropout=watch.dropout)
    return dict(findings=found, notes=notes, facts=facts)


def gap_to_released_model(watch, model, wanted, tok):
    from . import check_watch
    row_start = None
    if wanted["packing"]:
        text = tok.apply_chat_template([dict(role="user", content="x")], tokenize=False)
        row_start = tok(text, add_special_tokens=False).input_ids[:3]
    return check_watch.gap_to_released_model(watch.steps[0], model, row_start)


# ---------- the job

def released_tokenizer(name):
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except (OSError, ValueError) as exc:
        raise CannotCheck(f"the tokenizer of the released model {name} cannot be loaded: {exc}") from None
    if not tok.chat_template:
        raise CannotCheck(f"the released model {name} has no chat template, so there is nothing to compare rows with")
    if not tok.is_fast:
        raise CannotCheck(f"the tokenizer of {name} is a slow one: it does not say which letters a token stands for")
    return tok


def learning_rates(wanted):
    from . import check_watch
    try:
        return check_watch.wanted_rates(wanted)
    except (ValueError, TypeError) as exc:
        raise CannotCheck(f'"schedule": transformers cannot work out {wanted["schedule"]!r} from "lr", "warmup" and '
                          f'"steps" alone: {exc}') from None


def run_script(command):
    """Runs the script in this process as `python train.py ...` would. Returns its error in one line, or None."""
    old_argv, old_path = sys.argv, list(sys.path)
    sys.argv = list(command)
    sys.path.insert(0, os.path.dirname(os.path.realpath(command[0])))
    try:
        runpy.run_path(command[0], run_name="__main__")
    except SystemExit as exc:
        if exc.code is None or exc.code == 0:
            return None
        if isinstance(exc.code, int):
            return f"exit status {exc.code}"
        print(exc.code, file=sys.stderr)
        return str(exc.code)
    except Exception as exc:
        traceback.print_exc()
        return traceback.format_exception_only(type(exc), exc)[-1].strip()
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
    return None


def why_unseen(watch, script, error):
    """Why there is nothing to judge, or None if at least one step can be judged."""
    if watch.fault:
        return (f"the check itself failed while {script} was running: {watch.fault}. The script went on without it"
                + (f", and failed later: {error}" if error else ""))
    if any(watch.steps):
        return None
    if error:
        return f"{script} failed before the first training step that could be watched: {error}"
    if not watch.steps:
        return f"{script} never trained: it made no optimizer step in its own process"
    return (f"{script} made {number(len(watch.steps), 'optimizer step')}, but none that could be watched. That needs a "
            "text model of transformers that keeps its word vectors, more than 1000, in a part called embed_tokens")


def run(spec, command, save):
    from . import check_watch
    wanted, script = spec["wanted"], os.path.basename(command[0])
    report = dict(script=script, wanted=wanted, unused=spec["unused"], error=None, why=None, findings=[], notes=[],
                  facts=None)
    try:
        rows, tok, rates = read_rows(wanted["rows"]), released_tokenizer(wanted["model"]), learning_rates(wanted)
        watch = check_watch.Watch()
        try:
            report["error"] = run_script(command)
        finally:
            watch.close()
        report["why"] = why_unseen(watch, script, report["error"])
        if not report["why"]:
            report.update(judge(watch, wanted, rows, tok, rates, finished=not report["error"]))
    except CannotCheck as exc:
        report["why"] = str(exc)
    save(report)
    return exit_code(report)


# ---------- the result in words

def exit_code(report):
    if report["why"] or report["error"]:
        return CANNOT
    return FOUND if report["findings"] else NOTHING_FOUND


def final(report, job):
    report = dict(report, job=job["id"], exit_code=exit_code(report))
    return dict(report, text=describe(report))


def describe(report):
    script, found, error = report["script"], report["findings"], report["error"]
    if report["why"]:
        return f"COULD NOT BE TESTED: {report['why']}"
    if error:
        lines = [f"COULD NOT BE TESTED TO THE END: {script} failed after "
                 f"{number(report['facts']['steps'], 'optimizer step')}: {error}",
                 "Found until then:" if found else "Nothing was found until then."]
    elif found:
        lines = [f"FOUND in {script}: {number(len(found), 'thing')} the job description does not ask for."]
    else:
        lines = [f"NOTHING FOUND in {script}. That does not prove the script right; what was looked at is below."
                 + (" Do read the note." if report["notes"] else "")]
    lines += [f"  - {x['kind'].removeprefix('other: ')}: {x['why']}" for x in found]
    if found:
        lines.append("Either the script or the job description is wrong. One mistake can cause several findings.")
    lines += [f"Note: {note}." for note in report["notes"]]
    return "\n".join(lines + basis(report["facts"], report["unused"]))


def basis(facts, unused):
    """What the result rests on, and what it says nothing about."""
    counts, weights = facts["counts"], sorted(weight for weight in facts["scale"] if weight is not None)
    passes = "1 pass" if facts["micro"] == 1 else f"{facts['micro']} passes"
    fields = f" Fields of the job description it does not use: {', '.join(unused)}." if unused else ""
    lines = [
        f"Looked at: {number(facts['steps'], 'optimizer step')} with {passes} each, "
        f"{number(counts['sequences'], 'sequence')}, {facts['different']} different rows of the {facts['rows']} in the "
        f"file, {number(counts['trained'], 'trained word')} (tokens)."]
    if weights:
        lines.append(f"The weights of all trained words of a step add up to {weights[len(weights) // 2]:.3g} (a mean "
                     "loss gives 1).")
    if facts["model_gap"] is not None:
        lines.append("In the first step, the probability the script's model gave a trained word is "
                     f"{facts['model_gap']:.3f} away from what the released model gives it, on average.")
    return lines + [
        "Compared: the word trained at every place, prompt, padding, end-of-turn, chat template, rows, length, weight "
        "of the words, accumulation, learning rate, weight decay, which weights move.",
        f"Not compared: whether the rows are any good, later steps, evaluation, saving.{fields}"]


def number(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")
