"""What dial, sources and gate share: files of JSON lines, pass/fail questions, asking a chat model in batches.

A question is one line of a file:
    {"set": "lost" or "kept", "prompt": "...", "check": {KIND: WANTED}, "new": 32}
"new" is the most tokens the answer may have (default 32). The kinds of check:
    equals     the whole answer, upper and lower case alike, a full stop at the end does not count
    same       the whole answer letter for letter, only the amount of white space does not count
    contains   the answer has this text in it, upper and lower case alike
    regex      this pattern is found in the answer
    number     the last number of the answer is this one
    json       the answer is nothing but a JSON object, and it has these values

No torch at the top: the files are checked in the terminal, by a Python that may not have it.
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys

from ..policy import TERMINAL

KINDS_OF_CHECK = ("equals", "same", "contains", "regex", "number", "json")
DEFAULT_NEW = 32
MOST_NEW = 8192


# ---- files ----

def read_lines(path, check=lambda row: None):
    """The JSON objects of a file, one per line; empty lines do not count. check(row) raises ValueError for a row that
    cannot be used; the error then names the line, because a file of ten thousand rows is not searched by hand."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not a JSON object like {...}")
            check(row)
        except ValueError as exc:
            raise ValueError(f"{path}, line {number}: {exc}") from None
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def check_prompt(row):
    if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        raise ValueError('needs a "prompt" with some text')


def check_question(row):
    check_prompt(row)
    if row.get("set") not in ("lost", "kept"):
        raise ValueError('"set" must be "lost" (an ability the fine-tune took) or "kept" (what it was made for)')
    check = row.get("check")
    if not isinstance(check, dict) or len(check) != 1 or next(iter(check)) not in KINDS_OF_CHECK:
        raise ValueError(f'"check" must be one of {", ".join(KINDS_OF_CHECK)}, like {{"contains": "Paris"}}')
    kind, wanted = next(iter(check.items()))
    if kind == "regex":
        try:
            re.compile(wanted)
        except (re.error, TypeError) as exc:
            raise ValueError(f"the regex is not a valid pattern: {exc}") from None
    if kind == "number":
        try:
            float(wanted)
        except (TypeError, ValueError):
            raise ValueError(f"{wanted!r} is not a number") from None
    if kind == "json" and not isinstance(wanted, dict):
        raise ValueError('the check "json" needs an object with the wanted values')
    check_new(row.get("new", DEFAULT_NEW), '"new"')


def check_new(new, name):
    if not isinstance(new, int) or isinstance(new, bool) or not 1 <= new <= MOST_NEW:
        raise ValueError(f"{name}, the most tokens of an answer, must be a whole number from 1 to {MOST_NEW}")


def model_name(name):
    """A model as the job can find it: the absolute path of a folder, or a name on the Hugging Face hub as it is."""
    folder = Path(name).expanduser()
    if folder.is_dir():
        if (folder / "adapter_config.json").exists():
            raise ValueError(f"{name} is an adapter, not a whole model; merge it into its model first "
                             "(PEFT: merge_and_unload, then save_pretrained)")
        if not (folder / "config.json").exists():
            raise ValueError(f"{name} is not a model folder: it has no config.json")
        return str(folder.resolve())
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[\w.-]+)?", name):
        raise ValueError(f"there is no folder {name}, and it is not a name on the Hugging Face hub either")
    return name


def new_folder(path):
    """Where a result is to be written. An old one is never mixed with a new one."""
    folder = Path(path).expanduser().resolve()
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"{path} exists already and is not an empty folder; name a new one")
    return str(folder)


class NotSaved(Exception):
    """The work was done, but its result could not be written."""


def job_name():
    """Keeps the unfinished files of two jobs apart."""
    return os.environ["NOONA_JOB_ID"]


def write_folder(path, write):
    """write(folder) fills a folder next to `path`, which gets its real name once all of it is there. So `path` is
    complete or not there at all, also if the disk is full, the job is stopped, or another job was faster."""
    path = Path(path)
    unfinished = path.with_name(f"{path.name}.{job_name()}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished.mkdir()
        write(unfinished)
        unfinished.rename(path)  # refused by the system if `path` has files in it by now
    except Exception as exc:  # what a full disk raises depends on the library that writes
        raise NotSaved(f"{path} could not be written: {exc}") from exc
    finally:
        shutil.rmtree(unfinished, ignore_errors=True)


def leave_in_order():
    """`noona cancel` and the time limit send SIGTERM: leave through the front door, so that temporary files go too."""
    signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))


# ---- judging ----

def passes(check, answer):
    kind, wanted = next(iter(check.items()))
    text = answer.strip()
    if kind == "equals":
        return text.lower().rstrip(".") == str(wanted).lower()
    if kind == "same":
        return " ".join(text.split()) == " ".join(str(wanted).split())
    if kind == "contains":
        return str(wanted).lower() in text.lower()
    if kind == "regex":
        return re.search(wanted, text) is not None
    if kind == "number":
        found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        return bool(found) and float(found[-1].replace(",", "")) == float(wanted)
    if kind == "json":
        try:
            got = json.loads(text)
        except ValueError:
            return False
        if not isinstance(got, dict):
            return False
        return all(str(got.get(key, "")).lower() == str(value).lower() for key, value in wanted.items())
    raise ValueError(f"unknown check {kind!r}")


def likely_range(share, count):
    """What the true share may be, in 95 of 100 cases, after `count` questions (Wilson's interval): (low, high)."""
    z = 1.96
    scale = 1 + z * z / count
    middle = (share + z * z / (2 * count)) / scale
    half = z * (share * (1 - share) / count + z * z / (4 * count * count)) ** 0.5 / scale
    return max(middle - half, 0), min(middle + half, 1)


def range_text(share, count):
    low, high = likely_range(share, count)
    return f"{100 * low:.0f}-{100 * high:.0f}%"


def ended(report, job):
    """The report of a job that may have been stopped before it could say how it went."""
    report = dict(report, job=job["id"])
    if report["outcome"] == "running" and job["state"] in TERMINAL:
        report.update(outcome="failed", why=f"the job ended early: {job['state']}, {job['reason']}")
    return report


# ---- asking a model ----

def load_model(name, gpu_type="float16", revision=None):
    """(model, tokenizer) on the GPU if the job has one, in half precision; else on the CPU in full precision."""
    import torch
    from transformers import AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kind = getattr(torch, gpu_type) if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=kind, revision=revision)
    return model.to(device).eval().requires_grad_(False)


def load_tokenizer(name, revision=None):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    turn(tokenizer, "Hello")  # without a chat template this fails now, and not after the model has been loaded
    return tokenizer


def turn(tokenizer, prompt):
    """The text the model sees when a user says this and it is the model's turn."""
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)


def complete(model, tokenizer, texts, new, batch=64, temperature=None, seed=0):
    """Goes on with raw texts. No temperature: always the likeliest word. Texts of like length share a batch."""
    import torch
    if temperature:
        how = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
    else:
        how = dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    torch.manual_seed(seed)
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results = [None] * len(texts)
    for start in range(0, len(order), batch):
        some = order[start:start + batch]
        inputs = tokenizer([texts[i] for i in some], return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(device)
        with torch.no_grad():
            # Some models bring a repetition penalty of their own, which would forbid correct answers.
            output = model.generate(**inputs, max_new_tokens=new, pad_token_id=tokenizer.pad_token_id,
                                    repetition_penalty=1.0, **how)
        for i, tokens in zip(some, output[:, inputs.input_ids.shape[1]:]):
            results[i] = tokenizer.decode(tokens, skip_special_tokens=True)
    return results


def answers(model, tokenizer, prompts, new, batch=64):
    return complete(model, tokenizer, [turn(tokenizer, prompt) for prompt in prompts], new, batch)


def pass_rate(model, tokenizer, questions):
    """The share of these questions the model passes."""
    passed = 0
    for new in sorted({question.get("new", DEFAULT_NEW) for question in questions}):
        some = [question for question in questions if question.get("new", DEFAULT_NEW) == new]
        said = answers(model, tokenizer, [question["prompt"] for question in some], new)
        passed += sum(passes(question["check"], answer) for question, answer in zip(some, said))
    return passed / len(questions)
