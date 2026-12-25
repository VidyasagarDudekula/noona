"""noona duel: is B really faster than A? One exclusive job runs both in random order and stops when that is settled.

Why the verdict can be trusted: a coin decides which of the two goes first in every pair. If A and B are the same
program, who wins a pair is then a fair coin too, however the machine drifts, warms up or slows down. evidence()
bets against that coin. A fair coin lets such a bet ever grow 20-fold in at most 1 of 20 duels (Ville's
inequality), no matter how often one looks. So looking after every pair, and stopping early, is allowed.

evidence(), interval() and judge() are pure. Runner starts the programs, inside the job.
"""
import ctypes
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
import signal
import statistics
import subprocess
import sys
import threading
import time

from ..policy import TERMINAL

ODDS = 20            # evidence needed for a verdict: wrong in at most 1 of 20 duels between equals
TAIL_BYTES = 1 << 20  # of a run's output, the last part that is searched for the number and shown on a failure
LINE_CHARS = 2000    # of an output line, the part a pattern is tried on: some patterns take ages on a huge line
LEFTOVER_SECONDS = 10.0  # how long what a command started may go on after the command itself has ended
SETTLED, NOT_SETTLED, NOT_COMPARABLE, STILL_RUNNING, DISTURBED = 0, 3, 4, 5, 78


def evidence(wins, pairs):
    """How many-fold a bet against "a fair coin decides each pair" has grown (Krichevsky-Trofimov mixture). Exact."""
    losses = pairs - wins
    return Fraction(2 ** pairs * math.comb(2 * wins, wins) * math.comb(2 * losses, losses),
                    4 ** pairs * math.comb(pairs, wins))


def interval(gains, odds=ODDS):
    """The gains the pairs do not rule out: (low, high), or None while nothing is ruled out. Each candidate gain g
    is judged by the same bet, on how many pairs lie above g, so the interval holds at whatever moment one stops.
    A pair equal to g counts for whichever side keeps g in: ties never create evidence."""
    n, ordered = len(gains), sorted(gains)
    cut = 0  # so few pairs on one side of g are too few to believe g
    while cut <= n // 2 and evidence(cut, n) >= odds:
        cut += 1
    return (ordered[cut - 1], ordered[n - cut]) if cut else None


def judge(gains, same_within=0.0, average=None):
    """gains: one log(speed of B / speed of A) per pair. verdict: "A", "B", "same", or None for go on.
    The bet is about the typical pair. A program that is now and then very slow can win that and still lose on the
    whole, so average, the same gain taken from both sides' averages, can veto a verdict (never make one)."""
    limits = interval(gains)
    verdict = veto = None
    if limits:
        low, high = limits
        margin = math.log1p(same_within)
        if same_within and -margin < low and high < margin:
            verdict = "same"
        elif low > 0:
            verdict = "B"
        elif high < 0:
            verdict = "A"
    if verdict and average is not None:
        if (abs(average) >= margin if verdict == "same" else average <= 0 if verdict == "B" else average >= 0):
            verdict, veto = None, verdict
    ahead = sum(g > 0 for g in gains)
    behind = sum(g < 0 for g in gains)
    return dict(verdict=verdict, veto=veto, average=average, pairs=len(gains), b_won=ahead, a_won=behind,
                evidence=float(min(evidence(k, len(gains)) for k in range(ahead, len(gains) - behind + 1))),  # ties help nobody
                gain=statistics.median(gains) if gains else None, interval=limits)


def percent(gain):
    """How much faster: "3.1%", and "8.1 times" where a percentage would be hard to read."""
    factor = math.exp(abs(gain))
    return f"{factor:.1f} times" if factor >= 2 else f"{100 * (factor - 1):.1f}%"


HELP = "is B really faster than A? Runs both in random order until that is settled"
NEEDS = ()
COMMAND = "COMMAND_A -- COMMAND_B"
DEFAULTS = dict(isolation="host", max_min=60)


def arguments(p):
    p.add_argument("--metric", metavar="PATTERN",
                   help="judge a number the programs print, e.g. 'tok/s: ([0-9.]+)', from the last line that fits; "
                        "higher is better unless --lower (default: how long a run takes)")
    p.add_argument("--lower", action="store_true", help="with --metric: a lower number is better")
    p.add_argument("--must-match", metavar="PATTERN",
                   help="no verdict unless every run prints the same text here, e.g. 'loss=(\\S+)'")
    p.add_argument("--same-within", type=float, default=0.0, metavar="PERCENT",
                   help="also stop when any difference is proven smaller than this")
    p.add_argument("--max-pairs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=1, help="pairs run first and not counted (default 1)")
    p.add_argument("--seed", type=int, help="replay the order of an earlier duel")


def prepare(args, find):
    if args.isolation == "shared" and not args.exclusive:
        raise ValueError("a duel measures time, so it needs --isolation host (the default) or gpu")
    split_commands(args.command)
    spec = dict(metric=args.metric, lower=args.lower, must_match=args.must_match, same_within=args.same_within / 100,
                max_pairs=args.max_pairs, warmup=args.warmup, seed=args.seed, max_seconds=args.max_min * 60, cpus=args.cpus)
    check_spec(spec)
    return spec


def split_commands(words):
    """[--] A... -- B...  -> (A, B)"""
    words = words[1:] if words[:1] == ["--"] else words
    if words.count("--") != 1 or words[0] == "--" or words[-1] == "--":
        raise ValueError("a duel needs exactly two commands: noona duel [options] -- COMMAND_A -- COMMAND_B "
                         "(a command that needs a -- of its own goes into a small script)")
    middle = words.index("--")
    return words[:middle], words[middle + 1:]


def check_spec(spec):
    if spec["metric"] is None and spec["lower"]:
        raise ValueError("--lower says which way the printed number counts; it needs --metric")
    for name in ("metric", "must_match"):
        if spec[name] is not None:
            try:
                groups = re.compile(spec[name]).groups
            except re.error as exc:
                raise ValueError(f"--{name.replace('_', '-')} is not a valid pattern: {exc}") from None
            if groups != 1:
                raise ValueError(f"--{name.replace('_', '-')} needs exactly one ( ) group around the part to read")
    if not 1 <= spec["max_pairs"] <= 1000:
        raise ValueError("--max-pairs must be between 1 and 1000")
    if not 0 <= spec["warmup"] <= 20:
        raise ValueError("--warmup must be between 0 and 20")
    if not (math.isfinite(spec["same_within"]) and 0 <= spec["same_within"] <= 1):
        raise ValueError("--same-within is a percentage between 0 and 100")


class NotComparable(Exception):
    """A run failed or did not do the same work: there is nothing to compare."""


def adopt_orphans():
    """What a command leaves behind becomes this process's child, also if it detached itself (PR_SET_CHILD_SUBREAPER)."""
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot follow the programs a command starts")


def kill_children():
    """Only this process's own children, and what they leave behind in turn. They cannot be anybody else's: a
    child's number is not reused before its parent, this process, has collected it."""
    until = time.monotonic() + 5
    while time.monotonic() < until:
        for task in Path("/proc/self/task").iterdir():
            try:
                children = (task / "children").read_text().split()
            except OSError:  # the thread has just ended, or a kernel without this list: the end of the job stops them
                continue
            for pid in children:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.01)


def execute(argv):
    """Runs one command: (seconds, exit code, end of its output). It has ended when everything it started has ended:
    otherwise work moved to the background would look like speed, and would disturb the next run.
    The calling process must have no other children."""
    adopt_orphans()
    tail = bytearray()
    began = time.monotonic()
    try:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except (OSError, ValueError) as exc:
        raise NotComparable(f"cannot start: {exc}") from None

    def drain():
        while chunk := child.stdout.read1(65536):
            tail.extend(chunk)
            del tail[:-TAIL_BYTES]
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    code = os.waitstatus_to_exitcode(os.waitpid(child.pid, 0)[1])
    child.returncode = code
    seconds = time.monotonic() - began
    give_up = began + seconds + LEFTOVER_SECONDS
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            break
        seconds = time.monotonic() - began
        if pid == 0:
            if time.monotonic() > give_up:
                kill_children()
                raise NotComparable(f"left a program running for more than {LEFTOVER_SECONDS:g} s after it ended; "
                                    "its work would not be counted and could disturb the next run")
            time.sleep(0.002)
    reader.join(5)
    child.stdout.close()
    return seconds, code, tail.decode(errors="replace")


def last_match(pattern, output, option):
    """The last line that fits, and in it the last match."""
    for text in reversed(output.splitlines()):
        found = None
        for found in re.finditer(pattern, text[:LINE_CHARS]):
            pass
        if found and found.group(1) is not None:
            return found.group(1)
    raise NotComparable(f"printed no line that fits {option} {pattern!r}")


def number(text):
    """A comma is only taken as a thousands separator: 1,45 may mean 1.45 or be a slip, so it is refused."""
    plain = text.strip()
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d*)?", plain):
        plain = plain.replace(",", "")
    try:
        return float(plain)
    except ValueError:
        raise NotComparable(f"--metric read {text!r}, which is not a number") from None


def fast_cpus(allowed, wanted, system="/sys/devices/system/cpu"):
    """On a machine with fast and slow CPU cores the kernel's choice of core can change a run's time more than A and B
    differ. The fastest kind among the allowed CPUs, or None: all alike, unknown, or fewer than the job asked for."""
    try:
        speed = {cpu: int(Path(system, f"cpu{cpu}", "cpu_capacity").read_text()) for cpu in allowed}
    except (OSError, ValueError):
        return None
    top = max(speed.values(), default=0)
    fast = {cpu for cpu, value in speed.items() if value >= 0.9 * top}  # one kind may differ a little in its top clock
    return fast if len(fast) < len(speed) and len(fast) >= wanted else None


class Runner:
    """disturbed() and confirm() say what spoiled the measurement so far, or None. confirm() may take a few seconds: it
    makes sure that the queue has looked at the machine since the last run, and is asked once, before a verdict."""
    def __init__(self, spec, save, disturbed=lambda: None, confirm=None, execute=execute, clock=time.monotonic, say=print):
        self.spec, self.save, self.disturbed = spec, save, disturbed
        self.confirm = confirm or disturbed
        self.execute, self.clock, self.say = execute, clock, say
        self.seed = secrets.randbits(64) if spec.get("seed") is None else spec["seed"]
        self.pairs, self.gains, self.expected = [], [], None

    def measure(self, side):
        """How good one run of this side was, higher is better: 1/seconds, or the number it printed."""
        spec, output = self.spec, ""
        try:
            seconds, code, output = self.execute(spec[side])
            if code != 0:
                raise NotComparable(f"ended with exit code {code}")
            value = seconds
            if spec["metric"] is not None:
                text = last_match(spec["metric"], output, "--metric")
                value = number(text)
                if not (math.isfinite(value) and value > 0):
                    raise NotComparable(f"--metric read {text!r}; only numbers above zero can be compared")
            if spec["must_match"] is not None:
                text = last_match(spec["must_match"], output, "--must-match")
                if self.expected is None:
                    self.expected = (side, text)
                elif text != self.expected[1]:
                    raise NotComparable(f"printed {text!r} where {self.expected[0]} printed {self.expected[1]!r} "
                                        "(--must-match): they did not do the same work")
        except NotComparable as exc:
            shown = "\n".join(output.splitlines()[-15:])
            raise NotComparable(f"{side} {exc}" + (f"\n--- end of its output ---\n{shown}" if shown else "")) from None
        return value

    def gain(self, a, b):
        lower = self.spec["metric"] is None or self.spec["lower"]
        return math.log(a / b) if lower else math.log(b / a)

    def report(self, outcome, why):
        mean = {side: statistics.fmean(run[side] for run in self.pairs) if self.pairs else None for side in "AB"}
        result = judge(self.gains, self.spec["same_within"], self.gain(mean["A"], mean["B"]) if self.pairs else None)
        if outcome != "running" and outcome != "settled":
            result["verdict"] = None
        result.update(outcome=outcome, why=why, seed=self.seed, spec=self.spec, mean=mean, runs=self.pairs)
        self.save(result)
        return result

    def run(self):
        spec, coin = self.spec, random.Random(self.seed)
        # The job's own limit started a moment earlier and would end the duel without a last word.
        ends = self.clock() + 0.98 * spec["max_seconds"] - 2 if spec["max_seconds"] else math.inf
        slowest = 0.0
        self.say(f"A: {' '.join(spec['A'])}\nB: {' '.join(spec['B'])}\nJudged on {basis(spec)}.\n"
                 f"Evidence grows when one side keeps winning. At {ODDS} it is {ODDS} to 1 against mere luck: settled.",
                 flush=True)
        try:
            for turn in range(-spec["warmup"], spec["max_pairs"]):
                began = self.clock()
                if began + 1.5 * slowest > ends:
                    return self.finish("not settled", "the time limit came first", NOT_SETTLED)
                order = "AB" if coin.getrandbits(1) else "BA"
                got = {side: self.measure(side) for side in order}
                slowest = max(slowest, self.clock() - began)
                problem = self.disturbed()
                if problem:
                    return self.finish("disturbed", problem, DISTURBED)
                if turn < 0:
                    self.say("warm-up pair, not counted", flush=True)
                    continue
                self.gains.append(self.gain(got["A"], got["B"]))
                self.pairs.append(dict(order=order, A=got["A"], B=got["B"]))
                state = self.report("running", "")
                self.say(line(self.gains[-1], state), flush=True)
                if state["verdict"]:
                    problem = self.confirm()
                    if problem:
                        return self.finish("disturbed", problem, DISTURBED)
                    return self.finish("settled", "", SETTLED)
            return self.finish("not settled", f"--max-pairs {spec['max_pairs']} came first", NOT_SETTLED)
        except NotComparable as exc:
            return self.finish("not comparable", str(exc), NOT_COMPARABLE)

    def finish(self, outcome, why, code):
        self.report(outcome, why)
        return code


def line(gain, state):
    winner = "B" if gain > 0 else "A" if gain < 0 else "-"
    # The rope: how far the evidence has pulled towards one side, on a log scale, 10 cells to a verdict.
    pull = max(0, min(10, round(10 * math.log(max(1.0, state["evidence"])) / math.log(ODDS))))
    left = pull if state["a_won"] > state["b_won"] else 0
    right = pull if state["b_won"] > state["a_won"] else 0
    return (f"pair {state['pairs']:3}  {winner} by {percent(gain):>9}   A {'█' * left:·>10}|{'█' * right:·<10} B   "
            f"evidence {state['evidence']:.1f} of {ODDS}")


def basis(spec):
    if spec["metric"] is None:
        return "the time of a whole run, start-up included"
    return f"the number they print ({spec['metric']}); {'lower' if spec['lower'] else 'higher'} counts as better"


def final(report, job):
    """The report with the job's receipt taken into account, which has the last word: a disturbed measurement has no
    verdict, whatever the runner saw."""
    report = dict(report, job=job["id"], measurement_valid=job["measurement_valid"],
                  interference=job.get("interference") or [])
    if not job["measurement_valid"]:
        report.update(outcome="disturbed", why="; ".join(report["interference"]) or report["why"], verdict=None)
    elif report["outcome"] == "running" and job["state"] in TERMINAL:
        report.update(outcome="not settled", why=f"the job ended early: {job['state']}, {job['reason']}", verdict=None)
    report["exit_code"] = {"settled": SETTLED, "not comparable": NOT_COMPARABLE, "disturbed": DISTURBED,
                           "running": STILL_RUNNING}.get(report["outcome"], NOT_SETTLED)
    return dict(report, text=describe(report))


def describe(report):
    """The outcome in plain words."""
    outcome, why, pairs, spec = report["outcome"], report["why"], report["pairs"], report["spec"]
    if outcome == "running":
        return f"STILL RUNNING: {pairs} pairs so far."
    if outcome == "disturbed":
        return f"NO VERDICT: the machine was not undisturbed, or not watched, all the time ({why}). Run the duel again."
    if outcome == "not comparable":
        return f"NO VERDICT: {why}"
    what = "faster" if spec["metric"] is None else "better"
    limits, average, small = report["interval"], report["average"], []
    if pairs:
        unit = " s" if spec["metric"] is None else ""
        small.append(f"Averages: A {report['mean']['A']:.4g}{unit}, B {report['mean']['B']:.4g}{unit}, over {pairs} pairs "
                     f"in random order (seed {report['seed']}).")
    small.append(f"Judged on {basis(spec)}." + ("" if spec["must_match"] else
                 " Not checked: whether both did the same work (--must-match)."))
    if outcome == "settled" and report["verdict"] == "same":
        head = f"SAME: in a typical pair, and on average, any difference is under {100 * spec['same_within']:g}%."
    elif outcome == "settled":
        ends = sorted(abs(x) for x in limits)
        head = (f"{report['verdict']} IS {what.upper()}, by about {percent(report['gain'])} in a typical pair "
                f"(between {percent(ends[0])} and {percent(ends[1])}).")
        small.append("Two equal programs would get a winner in at most 1 of 20 duels.")
    else:
        head = f"NOT SETTLED after {pairs} pairs: {why}. Neither is shown to be {what}; that does not prove them equal."
        if report["veto"]:
            typical = "neither is" if report["veto"] == "same" else f"{report['veto']} is"
            head += (f" In a typical pair {typical} {what}, but on average {'B' if average > 0 else 'A'} is, by "
                     f"{percent(average)}: one of them is now and then much slower or faster than usual.")
        elif limits:
            head += (f" In a typical pair A may be up to {percent(min(0, limits[0]))} {what}, B up to "
                     f"{percent(max(0, limits[1]))}.")
    return "\n".join([head, *small])


CONFIRM_SECONDS = 20.0


def run(spec, command, save):
    """The queue has reserved the machine around this job."""
    from ..cli import rpc
    home, identifier = os.environ["NOONA_HOME"], os.environ["NOONA_JOB_ID"]
    sys.stdout.reconfigure(errors="replace")

    def disturbed():
        try:
            job = rpc(home, dict(op="get", id=identifier))
        except (OSError, ValueError):
            return None  # the daemon is away; confirm() does not let that pass
        return None if job["measurement_valid"] else "; ".join(job["interference"]) or "marked invalid"

    def confirm():
        """The queue looks every few seconds. What came up during the last run is only known once it has taken a new
        reading (seen) and then gone through a whole round of checks with it: a round holds the daemon's lock."""
        ended, seen = time.monotonic(), None
        while time.monotonic() < ended + CONFIRM_SECONDS:
            asked = time.monotonic()
            try:
                status = rpc(home, dict(op="status"))
            except (OSError, ValueError):
                status = {}
            age = (status.get("telemetry_health") or {}).get("age_seconds")
            tick = status.get("last_tick_age_seconds")
            if seen is None and age is not None and age < asked - ended:
                seen = time.monotonic()
            elif seen is not None and tick is not None and tick < asked - seen:
                return disturbed()
            time.sleep(0.2)
        return "the queue took no new reading of the machine after the last run"

    a, b = split_commands(command)
    spec = dict(spec, A=a, B=b)
    fast = fast_cpus(os.sched_getaffinity(0), spec["cpus"] or 4)  # not given: the queue decides, 4 at most
    if fast:
        os.sched_setaffinity(0, fast)  # both commands inherit it
        spec["only_cpus"] = sorted(fast)
        print(f"This machine has fast and slow CPU cores: both commands run on the {len(fast)} fast ones only.", flush=True)
    return Runner(spec, save, disturbed, confirm).run()
