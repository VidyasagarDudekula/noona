"""noona preview: will people like the new version of an LLM program better? Predicted from the log of the old one.

Both versions answer every logged question a few times. No user sees the new version. The prediction is in
preview_predict.py. It judges WHAT the new version says, and it works where people like an answer because it fits; on
matters of taste (clicks, jokes) it had no skill, see docs/preview.md.
"""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import statistics
import string
import time
import urllib.error
import urllib.request

from . import chat

HELP = "will people like the new version of an LLM program better? Predicts it from the log of the old one"
NEEDS = ("numpy",)
COMMAND = ""
DEFAULTS = dict(cpu_only=True, gb=2, cpus=2, max_min=240)

FEWEST = 300      # reactions
ENOUGH = 0.25     # if the old version gives fewer of the new one's answers than this, the log cannot tell
AT_ONCE = 32      # requests to a server
PAUSES = (1, 4, 15, None)  # a busy server drops a connection now and then
HOPELESS = (400, 401, 403, 404)

BETTER, NOT_BETTER, FAILED, STILL_RUNNING = 0, 3, 4, 5


def arguments(p):
    p.add_argument("log", metavar="LOG.jsonl",
                   help=f'one line per reaction: {{"question", "answer", "liked": true or false}}, at least {FEWEST}')
    for which in ("old", "new"):
        p.add_argument(f"--{which}", nargs=2, metavar=("URL", "MODEL"),
                       help=f"where the {which} version answers, e.g. http://localhost:8000/v1 my-model")
        p.add_argument(f"--{which}-system", metavar="FILE", help=f"the system prompt of the {which} version")
        p.add_argument(f"--{which}-answers", metavar="FILE",
                       help=f'or its answers from a file: {{"answers": [...]}} for each line of the log')
    p.add_argument("--same", metavar="REGEX",
                   help="two answers are the same if this part of them is (last match, first group), e.g. 'Answer: (.*)'")
    p.add_argument("--times", type=int, default=8, metavar="N", help="answers per question and version (default %(default)s)")
    p.add_argument("--temperature", type=float, default=0.7, help="what your program uses (default %(default)s)")


def check_reaction(row):
    for name in ("question", "answer"):
        if not isinstance(row.get(name), str):
            raise ValueError(f'needs a "{name}" with text')
    if not isinstance(row.get("liked"), bool):
        raise ValueError('"liked" must be true or false')


def check_answers(row):
    answers = row.get("answers")
    if not isinstance(answers, list) or len(answers) < 2 or not all(isinstance(answer, str) for answer in answers):
        raise ValueError('needs "answers", a list of at least 2 texts')


def prepare(args, find):
    rows = chat.read_lines(args.log, check_reaction)
    if len(rows) < FEWEST:
        raise ValueError(f"{len(rows)} reactions are too few, at least {FEWEST} are needed")
    if args.times < 2:
        raise ValueError("--times must be at least 2")
    if args.same is not None:
        try:
            re.compile(args.same)
        except re.error as exc:
            raise ValueError(f"--same {args.same}: {exc}") from None
    versions = {}
    for which in ("old", "new"):
        where, system, file = (getattr(args, name) for name in (which, f"{which}_system", f"{which}_answers"))
        if bool(where) == bool(file):
            raise ValueError(f"name the {which} version with --{which} URL MODEL or --{which}-answers FILE, one of the two")
        if file:
            if system:
                raise ValueError(f"--{which}-system has no use with --{which}-answers")
            count = len(chat.read_lines(file, check_answers))
            if count != len(rows):
                raise ValueError(f"{file} has {count} lines for {len(rows)} lines of the log")
            versions[which] = dict(file=str(Path(file).expanduser().resolve()))
        else:
            if not where[0].startswith(("http://", "https://")):
                raise ValueError(f"--{which}: {where[0]} is not an address like http://localhost:8000/v1")
            text = Path(system).expanduser().read_text(encoding="utf-8") if system else ""
            versions[which] = dict(url=where[0], model=where[1], system=text)
    return dict(log=str(Path(args.log).expanduser().resolve()), same=args.same, times=args.times,
                temperature=args.temperature, **versions)


# ---- in the job ----

def group(text, same=None):
    """Answers with the same group count as the same: case, punctuation and spaces do not matter."""
    if same:
        found = re.findall(same, text)
        text = "" if not found else found[-1] if isinstance(found[-1], str) else found[-1][0]
    dropped = string.punctuation.replace("-", "").replace(".", "")
    return " ".join("".join(letter for letter in text.lower() if letter not in dropped).split()).strip(".")


def post(url, body):
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("API_KEY", "none")})
    for pause in PAUSES:
        try:
            with urllib.request.urlopen(request, timeout=600) as reply:
                return json.load(reply)
        except (OSError, ValueError) as exc:
            if pause is None or getattr(exc, "code", None) in HOPELESS:
                raise ValueError(f"{url}: {exc}") from None
            time.sleep(pause)


def ask(version, questions, times, temperature):
    """`times` fresh answers to every question."""
    def one(question):
        messages = [dict(role="system", content=version["system"])] if version["system"] else []
        body = dict(model=version["model"], n=times, temperature=temperature,
                    messages=messages + [dict(role="user", content=question)])
        answers = [choice["message"]["content"] or "" for choice in post(version["url"], body)["choices"]]
        if len(answers) != times:
            raise ValueError(f"{version['url']} gave {len(answers)} answers when asked for {times}; it must support \"n\"")
        return answers
    pool = concurrent.futures.ThreadPoolExecutor(AT_ONCE)
    try:
        return list(pool.map(one, questions))
    finally:
        pool.shutdown(cancel_futures=True)


def run(spec, command, save):
    from . import preview_predict
    chat.leave_in_order()
    rows = chat.read_lines(spec["log"], check_reaction)
    fresh = {}
    try:
        for which in ("old", "new"):
            version = spec[which]
            print(f"Answers of the {which} version to {len(rows)} questions...", flush=True)
            if "file" in version:
                fresh[which] = [row["answers"] for row in chat.read_lines(version["file"], check_answers)]
            else:
                fresh[which] = ask(version, [row["question"] for row in rows], spec["times"], spec["temperature"])
    except ValueError as exc:
        report = dict(outcome="failed", why=str(exc))
        save(report)
        return exit_code(report)
    groups = {which: [[group(answer, spec["same"]) for answer in answers] for answers in fresh[which]] for which in fresh}
    logged, liked = [group(row["answer"], spec["same"]) for row in rows], [row["liked"] for row in rows]
    report = preview_predict.predict(logged, liked, groups["old"], groups["new"])
    words = {which: statistics.median(len(answer.split()) for answers in fresh[which] for answer in answers) for which in fresh}
    report.update(outcome=verdict(report), reactions=len(rows), liked=sum(liked) / len(liked),
                  longer=(words["new"] + 1) / (words["old"] + 1),
                  again=sum(answer in answers for answer, answers in zip(logged, groups["old"])) / len(rows))
    save(report)
    return exit_code(report)


def verdict(report):
    if report["known"] < ENOUGH:
        return "cannot tell"
    return "better" if report["low"] > 0 else "worse" if report["high"] < 0 else "too close"


# ---- the result ----

def exit_code(report):
    return {"better": BETTER, "worse": NOT_BETTER, "too close": NOT_BETTER}.get(report["outcome"], FAILED)


def final(report, job):
    return dict(report, exit_code=exit_code(report), text="\n".join(describe(report)))


def describe(report):
    if report["outcome"] == "failed":
        return [f"NO RESULT: {report['why']}"]
    if report["outcome"] == "cannot tell":
        lines = ["CANNOT TELL: the new version mostly gives answers the old one never gave, so nobody has reacted to them. "
                 "Only a real test with users can tell."]
    else:
        lines = [dict(better="THE NEW VERSION IS BETTER", worse="THE NEW VERSION IS WORSE").get(report["outcome"], "TOO CLOSE TO CALL")
                 + f": predicted change of the share of liked answers {100 * report['change']:+.1f} points "
                 f"(95% range {100 * report['low']:+.1f} to {100 * report['high']:+.1f})."]
    lines.append(f"{report['reactions']} reactions, {report['liked']:.1%} liked. {report['known']:.0%} of the new version's "
                 "answers are ones the old version gives too.")
    if not 2 / 3 < report["longer"] < 1.5:
        lines.append(f"CAREFUL: the new version writes {report['longer']:.1f} times as many words. This is about WHAT it says; the log "
                     "cannot know how people like the new style.")
    if report["again"] < 0.5:
        lines.append(f"CAREFUL: asked again, the old version gives the logged answer in only {report['again']:.0%} of the rows. Is it "
                     "really the version (and prompt, and documents) that wrote the log?")
    lines.append("This holds where people like an answer because it fits. It had no skill on taste: clicks on headlines, jokes.")
    return lines
