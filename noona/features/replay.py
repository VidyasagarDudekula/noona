"""noona replay: computes answers of a vLLM server again, bit for bit, from the receipts of noona run --receipts.

A busy server mixes many users into one batch, and the batch changes the numbers, so asking the same question again
usually gives another text. recompute.py gives an engine the same steps once more. --odds also writes down the
probability every word had when it was served. --try finds out whether a model can be repeated on this machine at all.
"""
from collections import Counter
import contextlib
import json
import os
from pathlib import Path
import random
import time

from . import recompute
from .inside.noona_receipts import Recorder

HELP = "compute answers of a vLLM server again, bit for bit, from its receipts (noona run --receipts)"
NEEDS = recompute.NEEDS
COMMAND = ""
DEFAULTS = {}
TRIED = 8  # so many of the made-up answers of --try are computed again, twice


def arguments(p):
    p.add_argument("job", nargs="?", metavar="JOB", help="the job of the server, or the path of a receipts file")
    p.add_argument("answers", nargs="*", metavar="ANSWER",
                   help='the "id" the server gave an answer, right after JOB (default: all of them)')
    p.add_argument("--odds", metavar="OUT.jsonl",
                   help="write the exact log-probability every word had when it was served to this file")
    p.add_argument("--try", dest="model", metavar="MODEL",
                   help="without a job: can answers of this model be computed again on this machine at all?")
    p.add_argument("--engine", metavar="JSON", help="with --try: settings of vLLM, e.g. '{\"dtype\": \"float16\"}'")


def prepare(args, find):
    if args.model is not None:
        return dict(model=prepare_try(args), settings=engine_settings(args.engine))
    if args.engine is not None:
        raise ValueError("--engine goes with --try; receipts know the settings of their server")
    if args.job is None:
        raise ValueError("which answers? noona replay JOB [ANSWER ...], or noona replay --try MODEL")
    path = recompute.find_receipts(args, find)
    recompute.check_answers(path, args.answers)
    if args.odds is not None:
        if not Path(args.odds).absolute().parent.is_dir() or os.path.isdir(args.odds):
            raise ValueError(f"--odds {args.odds}: no file can be written there")
        if os.path.exists(args.odds) and os.path.samefile(args.odds, path):
            raise ValueError("--odds would overwrite the receipts")
    return dict(model=None, file=path, answers=args.answers, odds=args.odds and os.path.abspath(args.odds))


def prepare_try(args):
    recompute.need_gpu(args)
    if args.job is not None or args.odds is not None:
        raise ValueError("--try makes up its own questions; it takes no JOB, ANSWER or --odds")
    recompute.need_share(args, "a model needs GPU memory")
    return os.path.abspath(args.model) if os.path.exists(args.model) else args.model


def engine_settings(text):
    try:
        settings = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"--engine is not valid JSON: {exc}") from None
    if not isinstance(settings, dict):
        raise ValueError("--engine must look like '{\"dtype\": \"float16\"}'")
    for name in ("model", "gpu_memory_utilization"):
        if name in settings:
            raise ValueError(f"--engine may not set {name}: it follows from --try and --gpu-gb")
    return settings


def run(spec, command, save):
    if spec["model"] is not None:
        report = recompute.Report(save, kind="try", model=spec["model"], tried=0, same=0, steady=0)
        return report.finish(lambda: try_model(spec, report.facts), status)
    report = recompute.Report(save, kind="answers", file=spec["file"], odds=spec["odds"], named=bool(spec["answers"]),
                              answers=[], cannot=[], seconds=None)
    return report.finish(lambda: again(spec, report), status)


def again(spec, report):
    """Every wanted answer once more. The engine starts at the first one that can be computed."""
    facts, computer, seen = report.facts, None, set()
    with open(spec["odds"], "w") if spec["odds"] else contextlib.nullcontext() as out:
        for engine, note, why in recompute.receipts(spec["file"], set(spec["answers"])):
            seen.add(note["name"])
            if not why:
                if computer is None:
                    _, runner = recompute.start_engine(engine["engine"], engine.get("gpu_memory_utilization"))
                    facts["differences"] = recompute.differences(engine)
                    computer, began = recompute.Computer(runner, bool(engine.get("deep"))), time.monotonic()
                odds = {} if out else None
                try:
                    result = computer.compare(note, odds)
                except MemoryError as exc:
                    why = str(exc)
            if why:
                facts["cannot"].append(dict(name=note["name"], why=why))
                continue
            facts["answers"].append(result)
            facts["seconds"] = time.monotonic() - began
            if out:
                write_odds(out, note, odds, exact(result))
            print(f"{len(facts['answers'])}: {note['name']} {result['wrong'] or 'the same'}", flush=True)
            report.save_now_and_then()
    facts["cannot"] += [dict(name=name, why="there is no receipt with this name")
                        for name in spec["answers"] if name not in seen]


def exact(answer):
    """Are the numbers written for this answer those it was served with, before temperature and cuts? Penalties can be
    applied again. What other settings did to the scores is not known here, and old receipts do not name them."""
    return not answer["wrong"] and recompute.only_penalties(answer["settings"])


def write_odds(out, note, odds, exact):
    """logprobs are the model's own log-probabilities: temperature 1, nothing cut off, before any penalty.
    after_penalties, if the answer had some, are what temperature and cuts were then applied to."""
    start, settings = len(note["question"]), note.get("settings")
    own, after = zip(*(odds.get(start + place, (None, None)) for place in range(len(note["answer"]))))
    line = dict(name=note["name"], exact=exact, heat=note.get("heat"), settings=settings, answer=note["answer"],
                logprobs=own)
    if settings and recompute.changes(settings) and recompute.only_penalties(settings):
        line["after_penalties"] = after
    out.write(json.dumps(line) + "\n")


def try_model(spec, facts):
    """Serves 24 made-up requests at once and computes some of them again, twice."""
    from vllm import SamplingParams
    llm, runner = recompute.start_engine(dict(spec["settings"], model=spec["model"]))
    facts["differences"] = recompute.unknown_version(recompute.versions()["vllm"])
    engine, dice, words = llm.llm_engine, random.Random(0), {}
    vocabulary = runner.model_config.get_vocab_size()
    recorder = Recorder(runner)
    for number in range(3 * TRIED):
        question = [dice.randrange(100, vocabulary - 1000) for _ in range(dice.randrange(20, 400))]
        settings = SamplingParams(temperature=0, max_tokens=dice.randrange(10, 60), ignore_eos=True)
        engine.add_request(str(number), {"prompt_token_ids": question}, settings)
    while engine.has_unfinished_requests():
        for answer in engine.step():
            if answer.finished:
                words[answer.request_id] = list(answer.prompt_token_ids) + list(answer.outputs[0].token_ids)
    recorder.detach()
    computer = recompute.Computer(runner)
    for number in range(0, 3 * TRIED, 3):
        receipt = recorder.export(str(number))
        first, second = (computer.again(receipt, words[str(number)])[0] for _ in range(2))
        facts["tried"] += 1
        facts["same"] += first == receipt["sums"]
        facts["steady"] += first == second


def status(report):
    if report["problem"]:
        return recompute.NOT_TESTED
    if report["kind"] == "try":
        return recompute.ALL_THE_SAME if report["same"] == TRIED else recompute.NOT_THE_SAME
    if not report["answers"]:
        return recompute.NOT_TESTED
    good = exact if report["odds"] else lambda answer: not answer["wrong"]
    all_the_same = not report["cannot"] and all(good(answer) for answer in report["answers"])
    return recompute.ALL_THE_SAME if all_the_same else recompute.NOT_THE_SAME


def final(report, job):
    return recompute.finished_report(report, job, status, describe)


def describe(report):
    """The result in plain words, one string per line."""
    return describe_try(report) if report["kind"] == "try" else describe_answers(report)


def describe_try(report):
    if report["tried"] < TRIED:
        return [f"{report['tried']} of {TRIED} answers of {report['model']} were computed again."]
    if report["same"] == TRIED:
        return [f"SUPPORTED: {TRIED} of {TRIED} answers of {report['model']} computed again, every bit the same."]
    if report["steady"] < TRIED:
        why = ("The model's own arithmetic is not repeatable here: the same step gives different bits when it is done "
               "twice. No receipt can help; try another quantization.")
    else:
        why = ("The same step is repeatable, so something else than the shape of the batch matters here. "
               "Please report this set-up.")
    return [f"NOT SUPPORTED: {report['same']} of {TRIED} answers of {report['model']} computed again. {why}"]


def describe_answers(report):
    lines = [f"{item['name']}: cannot be computed again, {item['why']}" for item in report["cannot"]]
    for answer in report["answers"]:
        if report["named"] or answer["wrong"]:
            lines.append(f"{answer['name']}: {answer['identical']} of {answer['steps']} steps identical, "
                         f"{answer['wrong'] or 'every bit' + last_word(answer)}")
    same = [answer for answer in report["answers"] if not answer["wrong"]]
    total = len(report["answers"]) + len(report["cannot"])
    if report["odds"]:
        lines += describe_odds(same, total, report["odds"])
    else:
        lines.append(f"{len(same)} OF {total} ANSWERS computed again bit for bit" +
                     (f", in {report['seconds']:.0f} s" if report["seconds"] is not None else ""))
    if not report["named"]:
        unchecked = Counter(answer["last_word_unchecked"] for answer in same if answer["last_word_unchecked"])
        lines += [f"   in {count} of them the last word is not checked: {why}" for why, count in unchecked.items()]
    return lines


def last_word(answer):
    return answer["last_word_unchecked"] and f" (the last word is not checked: {answer['last_word_unchecked']})"


def describe_odds(same, total, path):
    good = [answer for answer in same if exact(answer)]
    lines = [f"EXACT PROBABILITIES for {len(good)} of {total} answers, in {path}",
             "   logprobs: the model's own, before penalties, temperature and top_p, top_k, min_p"]
    penalized = sum(bool(recompute.changes(answer["settings"])) for answer in good)
    if penalized:
        lines.append(f"   after_penalties: the same after the penalties that {penalized} of them had")
    others = Counter("the receipt does not say which settings it had" if answer["settings"] is None else
                     f"{' and '.join(recompute.changes(answer['settings']))} changed the scores after the model"
                     for answer in same if not exact(answer))
    return lines + [f"   {count} more have only the model's own numbers, not those they were served with: {why}"
                    for why, count in others.items()]
