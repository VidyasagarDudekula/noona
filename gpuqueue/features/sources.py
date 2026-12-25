"""gpuq sources: which data source gave the model an ability, and which one took it?

The user's own training and testing is run once per source with that source left out, and a few times with as many
random rows left out. Leaving out any rows changes a model a little; the random runs show how much. A source is only
named if leaving it out does more than every random removal did, on one half of the questions, and the other half
confirms it.

A result is {ability: [passed or not, for every question]}, always the same questions in the same order.
Even questions choose, odd questions report. judge() and what it uses are pure; run() starts the trainings.
"""
import json
from math import comb
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time

from . import chat

HELP = "which data source gave or took an ability? Trains again without each of them"
NEEDS = ()
COMMAND = "YOUR TRAINING AND TESTING"
DEFAULTS = dict(max_min=1440)  # a whole study is many trainings

LUCK = 0.05        # a source is named only if chance alone would do this in less than 1 of 20 studies
SEED = 0           # which random rows are left out
MOST_PLACEBOS = 20

NAMED, NOBODY_NAMED, FAILED, STILL_RUNNING = 0, 3, 4, 5


def arguments(p):
    p.usage = "gpuq sources ROWS.jsonl --by FIELD [options] --gpu-share N --gpu-gb G -- YOUR TRAINING AND TESTING"
    p.add_argument("rows", metavar="ROWS.jsonl", help="the training rows, one JSON object per line")
    p.add_argument("--by", required=True, metavar="FIELD", help="the field of a row that names its source")
    p.add_argument("--delete", action="store_true",
                   help='leave rows out of the file (default: they stay, with "weight": 0)')
    p.add_argument("--placebos", type=int, default=3, metavar="N",
                   help="trainings without random rows, the yardstick (default %(default)s)")
    p.add_argument("--base", metavar="JSON", help="the result of the model before the training, for the report")


def prepare(args, find):
    if not 1 <= args.placebos <= MOST_PLACEBOS:
        raise ValueError(f"--placebos must be between 1 and {MOST_PLACEBOS}: without random removals nobody can say "
                         "what is more than luck")

    def has_source(row):
        if args.by not in row:
            raise ValueError(f"has no field {args.by!r} (--by)")
    sources = by_source(chat.read_lines(args.rows, has_source), args.by)
    if len(sources) < 2:
        raise ValueError(f"the field {args.by!r} has only one value, so there is nothing to compare")
    if args.base:
        read_result(args.base)
    return dict(rows=str(Path(args.rows).expanduser().resolve()), by=args.by, delete=args.delete,
                placebos=args.placebos, base=str(Path(args.base).expanduser().resolve()) if args.base else None)


def by_source(rows, field):
    """{source: [numbers of its rows]}"""
    sources = {}
    for number, row in enumerate(rows):
        sources.setdefault(str(row[field]), []).append(number)
    return sources


def read_result(path):
    """{ability: [True, False, ...]} from a file, or ValueError with what is wrong with it."""
    try:
        found = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise ValueError(f"there is no file {path}") from None
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} is not JSON: {exc}") from None
    if not isinstance(found, dict) or not found:
        raise ValueError(f'{path} must hold {{"ability": [true, false, ...]}}')
    for ability, passed in found.items():
        if not isinstance(passed, list) or len(passed) < 2 or not all(x in (0, 1) for x in passed):
            raise ValueError(f"{path}: {ability!r} must be a list of at least 2 true or false, one per question")
    return {ability: [bool(x) for x in passed] for ability, passed in found.items()}


# ---- judging ----

def chance(before, after):
    """How easily would luck alone change the answers in so lopsided a way? Exact two-sided McNemar test: only
    questions whose answer changed count, and each of them is a fair coin."""
    better = sum(b < a for b, a in zip(before, after))
    worse = sum(b > a for b, a in zip(before, after))
    changed = better + worse
    if not changed:
        return 1.0
    one_side = sum(comb(changed, i) for i in range(min(better, worse) + 1)) / 2 ** changed
    return min(1.0, 2 * one_side)


def choosing(passed):
    half = passed[0::2]
    return sum(half) / len(half)


def reported(passed):
    half = passed[1::2]
    return sum(half) / len(half)


def judge(full, without, placebos):
    """One finding per source and ability. full: the result with all rows; without: {source: result};
    placebos: results without random rows. "change" is what leaving the source out does to the ability."""
    findings = []
    comparisons = len(without) * len(full)
    for source, result in without.items():
        for ability in full:
            start = choosing(full[ability])
            move = choosing(result[ability]) - start
            random_moves = [choosing(placebo[ability]) - start for placebo in placebos]
            if move > 0:
                beyond_random = move > max(random_moves + [0])
            else:
                beyond_random = move < min(random_moves + [0])
            change = reported(result[ability]) - reported(full[ability])
            luck = chance(full[ability][1::2], result[ability][1::2])
            named = beyond_random and move * change > 0 and luck * comparisons < LUCK
            findings.append(dict(source=source, ability=ability, change=change, luck=luck, named=named,
                                 random=max(map(abs, random_moves), default=0.0)))
    return findings


# ---- the study ----

def plan(sources, placebos, seed=SEED):
    """Every training of the study: [(what it is, source or None, the rows to leave out)]."""
    trainings = [("all rows", None, frozenset()), ("all rows again", None, frozenset())]
    for source, numbers in sources.items():
        trainings.append((f"without {source} ({len(numbers)} rows)", source, frozenset(numbers)))
    everything = sorted(number for numbers in sources.values() for number in numbers)
    typical = sorted(len(numbers) for numbers in sources.values())[len(sources) // 2]
    coin = random.Random(seed)
    for i in range(placebos):
        left_out = frozenset(coin.sample(everything, typical))
        trainings.append((f"without {typical} random rows ({i + 1} of {placebos})", None, left_out))
    return trainings


def study(train, sources, base=None, placebos=3, seed=SEED, progress=lambda report: None):
    """train(what, rows to leave out) trains, asks, and returns a result; ValueError means that it could not.
    progress(report) is told after every training."""
    trainings = plan(sources, placebos, seed)
    report = dict(outcome="running", why="", base=base, trainings=len(trainings), results=[], findings=[])
    for what, source, left_out in trainings:
        try:
            result = train(what, left_out)
            fits(result, report["results"][0]["result"] if report["results"] else result, base)
        except ValueError as exc:
            number = len(report["results"]) + 1
            report.update(outcome="failed", why=f'training {number} of {len(trainings)}, "{what}": {exc}')
            return report
        report["results"].append(dict(what=what, source=source, result=result))
        progress(report)
    results = [entry["result"] for entry in report["results"]]
    without = {entry["source"]: entry["result"] for entry in report["results"] if entry["source"] is not None}
    findings = judge(results[0], without, results[2 + len(sources):])
    report.update(findings=findings, repeatable=results[0] == results[1],
                  outcome="named" if any(finding["named"] for finding in findings) else "nobody")
    return report


def fits(result, first, base):
    """Results can only be compared question by question."""
    questions = {ability: len(passed) for ability, passed in result.items()}
    expected = {ability: len(passed) for ability, passed in first.items()}
    if questions != expected:
        raise ValueError(f"it answered other questions than the first training: {questions} instead of {expected}")
    if base is not None and {ability: len(base.get(ability, ())) for ability in result} != questions:
        raise ValueError(f"--base does not hold the same questions: it needs {questions}")


class Trainer:
    """Runs the user's command: each time with a fresh file of rows and a place for the result."""
    def __init__(self, rows, delete, command, count, clock=time.monotonic):
        self.rows, self.delete, self.command, self.count, self.clock = rows, delete, command, count, clock
        self.done, self.began = 0, clock()

    def __call__(self, what, left_out):
        minutes = (self.clock() - self.began) / 60
        rest = f", {minutes:.0f} min so far, about {minutes / self.done * (self.count - self.done):.0f} min to go" \
            if self.done else ""
        print(f"\n[training {self.done + 1} of {self.count}: {what}{rest}]", flush=True)
        with tempfile.TemporaryDirectory(prefix="gpuq-sources-") as folder:
            rows_file, result_file = Path(folder, "rows.jsonl"), Path(folder, "result.json")
            self.write(rows_file, left_out)
            environment = dict(os.environ, GPUQ_ROWS=str(rows_file), GPUQ_OUT=str(result_file))
            try:
                code = subprocess.run(self.command, env=environment, stdin=subprocess.DEVNULL).returncode
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot start {self.command[0]}: {exc}") from None
            if code:
                raise ValueError(f"exit code {code}; what it printed is in the log of this job")
            if not result_file.exists():
                raise ValueError("it wrote no result to the file named in $GPUQ_OUT")
            result = read_result(result_file)
        self.done += 1
        return result

    def write(self, path, left_out):
        with open(path, "w", encoding="utf-8") as file:
            for number, row in enumerate(self.rows):
                if number not in left_out:
                    file.write(json.dumps(row) + "\n")
                elif not self.delete:
                    file.write(json.dumps(dict(row, weight=0)) + "\n")


def run(spec, command, save):
    # `gpuq cancel` and the time limit send SIGTERM: leave through the front door, so that temporary files go too.
    signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))
    rows = chat.read_lines(spec["rows"])
    sources = by_source(rows, spec["by"])
    base = read_result(spec["base"]) if spec["base"] else None
    count = len(plan(sources, spec["placebos"]))
    print(f"{len(rows)} rows from {len(sources)} sources: {count} trainings", flush=True)
    train = Trainer(rows, spec["delete"], command, count)
    report = study(train, sources, base, spec["placebos"], progress=save)
    save(report)
    return exit_code(report)


# ---- the result ----

def exit_code(report):
    return {"named": NAMED, "nobody": NOBODY_NAMED, "running": STILL_RUNNING}.get(report["outcome"], FAILED)


def final(report, job):
    report = chat.ended(report, job)
    report["exit_code"] = exit_code(report)
    return dict(report, text="\n".join(describe(report)))


def describe(report):
    """The outcome in plain words, as lines."""
    done = report["results"]
    if report["outcome"] == "running":
        return [f"STILL RUNNING: {len(done)} of {report['trainings']} trainings done."]
    if report["outcome"] == "failed":
        lines = [f"NO RESULT: {report['why']}",
                 f"{len(done)} of {report['trainings']} trainings were done; nobody is named before all of them are."]
        return lines + [f"  {entry['what']}: {shares(entry['result'])}" for entry in done]
    named = [finding for finding in report["findings"] if finding["named"]]
    full = done[0]["result"]
    if named:
        effects = [f"{f['source']} {'takes' if f['change'] > 0 else 'gives'} {f['ability']}" for f in named]
        lines = [f"FOUND: {'; '.join(effects)}."]
    else:
        lines = ["NOBODY NAMED: no single source moves an ability more than random rows do."]
    for ability in full:
        lines += describe_ability(ability, full, report["base"], [f for f in named if f["ability"] == ability])
    if not report["repeatable"]:
        lines.append("NOTE: the same training twice gave different answers. The runs without random rows show how "
                     "large that noise is.")
    lines.append(f"Half of the questions chose, these numbers come from the other half. {report['trainings']} "
                 "trainings. A source that takes an ability is not faulty data: this is its effect in this mixture.")
    return lines


def describe_ability(ability, full, base, named):
    after = reported(full[ability])
    before = reported(base[ability]) if base else None
    lines = [f"{ability}: " + (f"{before:.0%} before the training, " if base else "") + f"{after:.0%} after it"]
    for finding in sorted(named, key=lambda finding: -finding["change"]):
        verb = "TAKES this ability" if finding["change"] > 0 else "gives this ability"
        lines.append(f"   {finding['source']} {verb}: without it {after + finding['change']:.0%} "
                     f"(random rows move it by at most {finding['random']:.0%})")
    if not named:
        several = "; several together may" if base and before - after > 0.1 else ""
        lines.append(f"   no single source moves it more than random rows do{several}")
    return lines


def shares(result):
    return ", ".join(f"{ability} {reported(passed):.0%}" for ability, passed in result.items())
