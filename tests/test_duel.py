import contextlib
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from noona import cli, daemon
from noona.features import duel

ROOT = Path(__file__).resolve().parents[1]


def spec(**changes):
    result = dict(A=["a"], B=["b"], metric=None, lower=False, must_match=None, same_within=0.0, max_pairs=40,
                  warmup=1, seed=None, max_seconds=0)
    result.update(changes)
    return result


class EvidenceTests(unittest.TestCase):
    def test_a_fair_coin_gets_a_verdict_in_under_one_of_twenty_duels(self):
        """Exact, not simulated: follows every possible duel between equals, stopping as judge() would."""
        going, named = {0: Fraction(1)}, Fraction(0)
        for n in range(1, 201):
            after = {}
            for wins, chance in going.items():
                for won in (0, 1):
                    after[wins + won] = after.get(wins + won, 0) + chance / 2
            going = {}
            for wins, chance in after.items():
                if duel.judge([1.0] * wins + [-1.0] * (n - wins))["verdict"]:
                    named += chance
                else:
                    going[wins] = chance
        self.assertGreater(named, Fraction(2, 100))  # it does name some: the rule is not simply asleep
        self.assertLess(named, Fraction(1, duel.ODDS))

    def test_the_bet_is_fair(self):
        # Against a fair coin the evidence is worth, on average, exactly what it was before the pair.
        for n in range(30):
            for wins in range(n + 1):
                mean = (duel.evidence(wins, n + 1) + duel.evidence(wins + 1, n + 1)) / 2
                self.assertEqual(mean, duel.evidence(wins, n))

    def test_seven_clean_wins_settle_it_and_six_do_not(self):
        self.assertIsNone(duel.judge([0.1] * 6)["verdict"])
        self.assertEqual(duel.judge([0.1] * 7)["verdict"], "B")
        self.assertEqual(duel.judge([-0.1] * 7)["verdict"], "A")

    def test_large_gains_are_given_as_times(self):
        self.assertEqual([duel.percent(math.log(f)) for f in (1.031, 1 / 1.031, 1.99, 8.11)], ["3.1%", "3.1%", "99.0%", "8.1 times"])

    def test_ties_are_never_evidence_for_a_winner(self):
        self.assertIsNone(duel.judge([0.0] * 200)["verdict"])
        self.assertIsNone(duel.judge([0.0] * 6 + [0.1] * 6)["verdict"])
        self.assertEqual(duel.judge([0.0] * 7, same_within=0.01)["verdict"], "same")

    def test_interval_misses_the_true_gain_in_under_one_of_twenty_duels(self):
        rng, missed = random.Random(5), 0
        for _ in range(400):
            gains, miss = [], False
            for _ in range(40):  # looking after every pair, a miss at any moment counts
                gains.append(0.02 + rng.gauss(0, 0.03))
                limits = duel.interval(gains)
                miss = miss or bool(limits) and not limits[0] <= 0.02 <= limits[1]
            missed += miss
        self.assertLess(missed / 400, 0.05)

    def test_same_needs_the_whole_interval_inside_the_margin(self):
        close = [0.001, -0.001] * 10
        self.assertEqual(duel.judge(close, 0.01)["verdict"], "same")
        self.assertIsNone(duel.judge(close)["verdict"])
        self.assertIsNone(duel.judge([0.001, -0.001] * 3, 0.01)["verdict"])
        self.assertEqual(duel.judge([0.05] * 7, 0.01)["verdict"], "B")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "duel.json"

    def save(self, report):
        if report["outcome"] != "running":  # thousands of made-up pairs: only the last file counts
            self.path.write_text(json.dumps(report))

    def play(self, run, **changes):
        kept = {k: changes.pop(k) for k in ("disturbed", "confirm", "clock") if k in changes}
        code = duel.Runner(spec(**changes), self.save, execute=run, say=lambda *a, **k: None, **kept).run()
        return code, json.loads(self.path.read_text())

    def test_finds_a_planted_speedup_under_drift_and_says_how_much(self):
        rng, state = random.Random(3), dict(runs=0)

        def run(argv):  # the machine slows by 0.5% with every run; B is 5% faster
            state["runs"] += 1
            return (1.05 if argv == ["a"] else 1.0) * 1.005 ** state["runs"] * rng.gauss(1, 0.005), 0, ""
        code, report = self.play(run, seed=1)  # a fixed order: the interval may miss in 1 of 20
        self.assertEqual((code, report["verdict"]), (duel.SETTLED, "B"))
        self.assertTrue(report["interval"][0] <= math.log(1.05) <= report["interval"][1])
        self.assertIn("B IS FASTER", duel.describe(report))

    def test_going_second_is_no_advantage(self):
        """The second run of a pair is always 10% quicker (a warm cache). Equal programs must stay equal."""
        named = 0
        for seed in range(300):
            state = dict(runs=0)

            def run(argv):
                state["runs"] += 1
                return 1.0 if state["runs"] % 2 else 0.9, 0, ""
            named += self.play(run, seed=seed)[1]["verdict"] is not None
        self.assertLess(named / 300, 0.06)  # exact chance: 2.7%

    def test_seed_replays_the_order(self):
        orders = []
        for _ in range(2):
            _, report = self.play(lambda argv: (1.0, 0, ""), seed=11, max_pairs=20)
            orders.append([r["order"] for r in report["runs"]])
        self.assertEqual(orders[0], orders[1])
        self.assertEqual(set(orders[0]), {"AB", "BA"})

    def test_metric_direction(self):
        def run(argv):
            return 1.0, 0, f"step 1: 1\nspeed: {'1,000.5' if argv == ['a'] else '2e3'} tok/s\n"
        self.assertEqual(self.play(run, metric=r"speed: (\S+)")[1]["verdict"], "B")
        self.assertEqual(self.play(run, metric=r"speed: (\S+)", lower=True)[1]["verdict"], "A")

    def test_no_verdict_when_a_run_fails_or_skips_work(self):
        cases = [
            (lambda argv: (1.0, int(argv == ["b"]), "Traceback\nboom"), {}, "B ended with exit code 1"),
            (lambda argv: (1.0, 0, "nothing"), dict(metric="x=(.*)"), "printed no line that fits"),
            (lambda argv: (1.0, 0, "x=nan"), dict(metric="x=(.*)"), "above zero"),
            (lambda argv: (1.0, 0, "x=fast"), dict(metric="x=(.*)"), "not a number"),
            (lambda argv: (1.0 if argv == ["a"] else 0.1, 0, f"loss={argv[0]}"), dict(must_match="loss=(.*)"),
             "did not do the same work"),
        ]
        for run, changes, words in cases:
            with self.subTest(words):
                code, report = self.play(run, **changes)
                self.assertEqual((code, report["verdict"]), (duel.NOT_COMPARABLE, None))
                self.assertIn(words, duel.describe(report))

    def test_a_disturbed_duel_stops_without_a_verdict(self):
        calls = []

        def disturbed():
            calls.append(1)
            return "unmanaged GPU workload appeared" if len(calls) == 8 else None
        code, report = self.play(lambda argv: (1.0 if argv == ["b"] else 2.0, 0, ""), disturbed=disturbed)
        self.assertEqual(code, duel.DISTURBED)
        self.assertEqual(len(calls), 8)  # warm-up and seven pairs: the pair that would have settled it is not used
        self.assertIn("NO VERDICT", duel.describe(report))

    def test_a_verdict_waits_for_the_queues_last_look(self):
        """Something that came up during the very last run: disturbed() has not heard of it yet, confirm() has."""
        run = lambda argv: (1.0 if argv == ["b"] else 2.0, 0, "")
        code, report = self.play(run, confirm=lambda: "unmanaged GPU workload appeared")
        self.assertEqual((code, report["outcome"], report["verdict"]), (duel.DISTURBED, "disturbed", None))

    def test_rare_slow_runs_cannot_hide_behind_the_typical_pair(self):
        for usual, margin in ((1.0, 0.01), (0.95, 0.0)):  # as fast as A, or 5% faster; but every fourth run takes 3x
            count = dict(b=0)

            def run(argv):
                if argv == ["a"]:
                    return 1.0, 0, ""
                count["b"] += 1
                return usual * (3 if count["b"] % 4 == 2 else 1), 0, ""
            code, report = self.play(run, same_within=margin, max_pairs=60)
            self.assertEqual((code, report["verdict"]), (duel.NOT_SETTLED, None))
            self.assertIn("on average A is", duel.describe(report))

    def test_stops_before_the_time_limit_kills_it(self):
        now = [0.0]

        def run(argv):
            now[0] += 10
            return 10.0, 0, ""
        code, report = self.play(run, clock=lambda: now[0], max_seconds=100)
        self.assertEqual(code, duel.NOT_SETTLED)
        self.assertLess(now[0], 100)
        self.assertIn("does not prove them equal", duel.describe(report))

    def test_receipt_overrules_the_runner(self):
        _, report = self.play(lambda argv: (1.0 if argv == ["b"] else 2.0, 0, ""))
        self.assertEqual(report["outcome"], "settled")
        job = dict(id="j", measurement_valid=False, interference=["unmanaged GPU"], state="succeeded", reason="")
        self.assertIsNone(duel.final(report, job)["verdict"])
        self.assertIn("NO VERDICT", duel.final(report, job)["text"])
        self.assertEqual(duel.final(report, job)["exit_code"], 78)


class ExecuteTests(unittest.TestCase):
    def test_background_work_counts_as_the_commands_work(self):
        for start in ("sleep 0.3 &", "setsid sleep 0.3 >/dev/null 2>&1 &"):
            with self.subTest(start):
                seconds, code, _ = duel.execute(["sh", "-c", start])
                self.assertEqual(code, 0)
                self.assertGreater(seconds, 0.29)

    def test_a_program_left_running_is_no_result_and_is_stopped(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(duel, "LEFTOVER_SECONDS", 0.2):
            note = Path(folder) / "pid"
            with self.assertRaisesRegex(duel.NotComparable, "left a program running"):
                duel.execute(["sh", "-c", f"setsid sh -c 'echo $$ > {note}; sleep 30; true' >/dev/null 2>&1 &"])
            with self.assertRaises(ProcessLookupError):
                os.kill(int(note.read_text()), 0)
            with self.assertRaises(ChildProcessError):
                os.waitpid(-1, os.WNOHANG)

    def test_numbers(self):
        for text, value in (("1,234.5", 1234.5), ("1e3", 1000), ("12,345,678", 12345678)):
            self.assertEqual(duel.number(text), value)
        for text in ("1,45", "1,5", "12,34,567", "fast", ""):
            with self.subTest(text), self.assertRaises(duel.NotComparable):
                duel.number(text)

    def test_a_huge_line_does_not_stall_the_search(self):
        began = time.monotonic()
        with self.assertRaises(duel.NotComparable):
            duel.last_match(r"([0-9.]+) tok/s", "." * duel.TAIL_BYTES, "--metric")
        self.assertEqual(duel.last_match(r"(\d+) tok/s", "5 tok/s\r7 tok/s 8 tok/s\ndone", "--metric"), "8")
        self.assertLess(time.monotonic() - began, 5)

    def test_chatty_program_does_not_block_and_keeps_its_last_line(self):
        code = "import sys; sys.stdout.write('x' * 3000000 + '\\nspeed: 7\\n')"
        _, status, output = duel.execute([sys.executable, "-c", code])
        self.assertEqual(status, 0)
        self.assertLessEqual(len(output), duel.TAIL_BYTES)
        self.assertEqual(duel.last_match(r"speed: (\d+)", output, "--metric"), "7")

    def test_missing_program_and_signal(self):
        with self.assertRaises(duel.NotComparable):
            duel.execute(["/nonexistent/program"])
        self.assertEqual(duel.execute(["sh", "-c", "kill -9 $$"])[1], -signal.SIGKILL)


class FastCpuTests(unittest.TestCase):
    def test_only_the_fast_kind_and_only_if_it_is_enough(self):
        with tempfile.TemporaryDirectory() as system:
            for cpu, capacity in enumerate([700, 700, 1000, 1024, 1024]):
                (Path(system) / f"cpu{cpu}").mkdir()
                (Path(system) / f"cpu{cpu}" / "cpu_capacity").write_text(f"{capacity}\n")
            self.assertEqual(duel.fast_cpus({0, 1, 2, 3, 4}, 3, system), {2, 3, 4})
            self.assertEqual(duel.fast_cpus({0, 1, 2, 3}, 2, system), {2, 3})  # a CPU noona keeps jobs off stays unused
            self.assertIsNone(duel.fast_cpus({0, 1, 2, 3, 4}, 4, system))
            self.assertIsNone(duel.fast_cpus({2, 3, 4}, 1, system))
            self.assertIsNone(duel.fast_cpus({0, 9}, 1, system))


class CommandLineTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(duel.split_commands(["--", "a", "1", "--", "b"]), (["a", "1"], ["b"]))
        self.assertEqual(duel.split_commands(["a", "--", "b"]), (["a"], ["b"]))
        for words in ([], ["--"], ["a"], ["--", "a", "--"], ["a", "--", "b", "--", "c"], ["--", "--", "b"]):
            with self.subTest(words), self.assertRaises(ValueError):
                duel.split_commands(words)

    def test_bad_options_are_refused_before_anything_is_queued(self):
        for options in (["--lower"], ["--metric", "("], ["--metric", "x"], ["--max-pairs", "0"], ["--warmup", "-1"],
                        ["--same-within", "nan"], ["--isolation", "shared"]):
            with self.subTest(options), patch.object(cli, "rpc", side_effect=AssertionError("queued")), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertNotEqual(cli.main(["duel", "--cpu-only", *options, "--", "true", "--", "true"]), 0)


class Telemetry:
    external = []

    def host(self):
        return dict(total_gb=120, available_gb=110, cpus=20, cpu_busy_percent=0, time=time.time())

    def sample(self, groups):
        return dict(self.host(), gpu_ok=True, gpu_util=0, external_pids=list(self.external), gpu_uuid="test")


class Backend:
    """Runs the real worker as a plain process instead of a systemd unit."""
    cpu_affinity = None

    def __init__(self, home):
        self.home, self.units = home, {}

    def start(self, job):
        self.units[job["id"]] = subprocess.Popen([sys.executable, str(ROOT / "bin/noona"), "--home", str(self.home),
                                                  "worker", job["id"]])

    def inspect(self, job):
        return dict(LoadState="loaded", ActiveState="active", MemoryCurrent="0", ControlGroup="/test") \
            if job["id"] in self.units else dict(LoadState="not-found", ActiveState="inactive")

    def reclaimable_bytes(self, group):
        return 0

    def stop(self, job):
        unit = self.units.pop(job["id"], None)
        if unit:
            unit.wait(10)


class WholePathTests(unittest.TestCase):
    """The real command line, daemon, socket and worker. Only the GPU readings and systemd are made up."""
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(prefix="noona-duel-")
        cls.addClassCleanup(folder.cleanup)
        cls.home = folder.name
        for name, value in (("daemon.Telemetry", Telemetry), ("daemon.Systemd", Backend),
                            ("limits.SYSTEM_PATH", Path(cls.home) / "policy-of-nobody.json"),
                            ("daemon.PSTORE_DIR", Path(cls.home) / "no-crashes"),
                            ("daemon.journal_boot_ends", dict), ("daemon.Scheduler.legacy_jobs", lambda self: [])):
            replaced = patch("noona." + name, value)
            replaced.start()
            cls.addClassCleanup(replaced.stop)
        cls.scheduler = daemon.Scheduler(cls.home)
        cls.scheduler.config.update(quiet_seconds=0, poll_seconds=0.2)
        server = daemon.Server(str(Path(cls.home) / "queue.sock"), daemon.Handler)
        server.scheduler = cls.scheduler
        for target in (cls.scheduler.loop, server.serve_forever):
            threading.Thread(target=target, daemon=True).start()
        cls.addClassCleanup(cls.scheduler.close)
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)

    def setUp(self):
        Telemetry.external = []

    def duel(self, *words, options=("--json",)):
        done = subprocess.run([sys.executable, str(ROOT / "bin/noona"), "--home", self.home, "duel", "--cpu-only",
                               "--gb", "1", *options, *words], capture_output=True, text=True, timeout=60)
        return done.returncode, json.loads(done.stdout) if "--json" in options and done.stdout else done.stdout + done.stderr

    def report(self, identifier):
        done = subprocess.run([sys.executable, str(ROOT / "bin/noona"), "--home", self.home, "report", identifier],
                              capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def test_planted_speedup(self):
        code, report = self.duel("--", "sleep", "0.12", "--", "sleep", "0.03")
        self.assertEqual((code, report["verdict"], report["pairs"]), (0, "B", 7))
        code, text = self.report(report["job"])
        self.assertEqual(code, 0)
        self.assertIn("B IS FASTER", text)

    def test_work_in_the_background_does_not_win(self):
        code, report = self.duel("--max-pairs", "8", "--", "sh", "-c", "sleep 0.15 &", "--", "sleep", "0.03")
        self.assertEqual((code, report["verdict"]), (0, "B"))

    def test_different_work_and_no_answer(self):
        code, report = self.duel("--must-match", r"loss=(\S+)", "--", "echo", "loss=1", "--", "echo", "loss=2")
        self.assertEqual((code, report["outcome"]), (4, "not comparable"))
        code, text = self.duel("--max-pairs", "3", "--", "true", "--", "true", options=())
        self.assertEqual(code, 3)
        self.assertIn("NOT SETTLED after 3 pairs", text)

    def test_disturbance_during_the_last_run_only(self):
        """Seven quick pairs settle it. The foreign GPU program comes up in the last run, between two looks."""
        with tempfile.TemporaryDirectory() as folder:
            count = Path(folder) / "runs"
            script = f"echo x >> {count}; sleep $1"
            wanted = 2 * 8  # the warm-up pair and seven pairs

            def intrude():
                while not (count.exists() and count.read_text().count("x") >= wanted):
                    time.sleep(0.002)
                Telemetry.external = [4242]
            threading.Thread(target=intrude, daemon=True).start()
            code, report = self.duel("--", "sh", "-c", script, "sh", "0.09", "--", "sh", "-c", script, "sh", "0.02")
        self.assertEqual((code, report["verdict"], report["outcome"]), (78, None, "disturbed"))
        self.assertIn(report["pairs"], (6, 7))  # 6: the queue looked during that very run, and the last pair is not used
        self.assertIn("NO VERDICT", report["text"])

    def test_eyetest_switch_reaches_the_job(self):
        """A made-up torch module: the job must load the eye test at the moment it imports torch, and only with --eyetest."""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "torch.py").write_text("class nn:\n    class Module:\n        def __call__(self): pass\n")
            code = "import torch; print(torch.nn.Module.__call__.__module__)"
            for options, module in ((["--eyetest"], "noona_eyetest"), ([], "torch")):
                done = subprocess.run([sys.executable, str(ROOT / "bin/noona"), "--home", self.home, "run", "--cpu-only", "--gb", "1",
                                       *options, "--", sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                                      env=dict(os.environ, PYTHONPATH=folder))
                self.assertEqual((done.returncode, done.stdout.split()[-1]), (0, module))

    def test_report_of_a_job(self):
        code = ("import json, os; f = os.path.join(os.environ['NOONA_HOME'], 'jobs', os.environ['NOONA_JOB_ID'], 'insights.json'); "
                "json.dump({'decided early': dict(mean=3, layers=4)}, open(f, 'w'))")
        noona = [sys.executable, str(ROOT / "bin/noona"), "--home", self.home]
        done = subprocess.run([*noona, "run", "--cpu-only", "--gb", "1", "--", sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        name = done.stderr.split("id=")[1].split()[0]
        self.assertIn("from layer 3 of 4 on", subprocess.run([*noona, "report", name], capture_output=True, text=True, timeout=30).stdout)
        plain = subprocess.run([*noona, "run", "--cpu-only", "--gb", "1", "--", "true"], capture_output=True, text=True, timeout=60)
        none = subprocess.run([*noona, "report", plain.stderr.split("id=")[1].split()[0]], capture_output=True, text=True, timeout=30)
        self.assertNotEqual(none.returncode, 0)
        self.assertIn("nothing found", none.stderr)

    def test_long_and_odd_arguments(self):
        code, report = self.duel("--max-pairs", "1", "--", "true", "x" * 100000, "--", "true", "y" * 100000, "\udcff")
        self.assertEqual((code, report["outcome"], report["pairs"]), (3, "not settled", 1))


if __name__ == "__main__":
    unittest.main()
