"""noona install into a made-up home. No systemd: what would be asked of it is written down instead."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from noona import cli, install


class InstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home, self.asked, self.ready = Path(folder.name), [], True
        self.manager, self.linger = True, "Linger=yes"
        self.active, self.jobs = set(), []
        for target, name, value in ((install.Path, "home", staticmethod(lambda: self.home)),
                                    (install.subprocess, "run", self.systemd),
                                    (cli, "rpc", self.answer)):
            replaced = patch.object(target, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)

    def systemd(self, argv, **options):
        if argv[0] == "loginctl":
            return subprocess.CompletedProcess(argv, 0, stdout=self.linger)
        word, *units = argv[2:]
        if word == "show-environment":
            return subprocess.CompletedProcess(argv, int(not self.manager), stdout="", stderr="Failed to connect to bus")
        if word == "is-active":
            return subprocess.CompletedProcess(argv, 0 if units[-1] in self.active else 3)
        if word == "list-units":
            tool = units[0].split("-")[0]
            return subprocess.CompletedProcess(argv, 0, stdout="".join(f"{job} loaded active\n" for job in self.jobs
                                                                       if job.startswith(tool)))
        self.asked.append(argv[2:])
        units = {unit for unit in units if unit.endswith(".service")}
        if word in ("start", "restart"):
            self.active |= units
        if word == "stop" or "--now" in argv:
            self.active -= units
        return subprocess.CompletedProcess(argv, 0)

    def answer(self, home, request):
        if not self.ready:
            raise OSError("nobody there")
        return {}

    def install(self, **options):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            install.install(str(self.home / "state"), **options)
        return out.getvalue()

    def unit(self, name):
        return self.home / ".config/systemd/user" / name

    def test_queue_only(self):
        said = self.install()
        launcher = self.home / ".local/bin/noona"
        self.assertTrue((launcher.resolve().parents[1] / "noona/features/inside/sitecustomize.py").exists())
        self.assertIn(f'{launcher.resolve()}" --home', self.unit("noona.service").read_text())
        self.assertFalse(self.unit("noona-blackbox.service").exists())
        self.assertIn("noona install --blackbox", said)
        self.assertEqual(self.asked, [["daemon-reload"], ["enable", "noona.service"], ["restart", "noona.service"]])

    def test_the_black_box_moves_along_with_an_update(self):
        self.install(blackbox=True)
        first = self.unit("noona-blackbox.service").read_text()
        self.assertIn("blackbox --record --mlock", first)
        self.assertNotIn("{", first)
        self.asked.clear()
        self.install()
        self.assertNotEqual(self.unit("noona-blackbox.service").read_text(), first)
        self.assertIn(["restart", "noona-blackbox.service"], self.asked)

    def test_a_queue_that_does_not_come_up_leaves_the_old_command(self):
        self.install()
        old, self.ready = (self.home / ".local/bin/noona").resolve(), False
        with patch.object(time, "sleep", lambda s: None), patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                self.install()
        self.assertEqual((self.home / ".local/bin/noona").resolve(), old)

    def test_an_update_that_does_not_come_up_gives_way_to_the_release_before(self):
        self.install()
        before, self.ready = self.unit("noona.service").read_text(), False
        self.asked.clear()
        with patch.object(time, "sleep", lambda s: None), patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
            with self.assertRaisesRegex(RuntimeError, "did not become ready"), contextlib.redirect_stderr(io.StringIO()) as err:
                self.install()
        self.assertEqual(self.unit("noona.service").read_text(), before)
        self.assertEqual(self.asked[-2:], [["daemon-reload"], ["restart", "noona.service"]])
        self.assertIn("runs again", err.getvalue())

    def test_a_first_installation_that_does_not_come_up_leaves_no_service(self):
        self.ready = False
        with patch.object(time, "sleep", lambda s: None), patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                self.install()
        self.assertFalse(self.unit("noona.service").exists())
        self.assertEqual(self.active, set())
        self.assertEqual(self.asked[-2:], [["disable", "--now", "noona.service"], ["daemon-reload"]])

    def test_nothing_is_written_where_the_queue_cannot_run(self):
        self.manager = False
        with self.assertRaisesRegex(RuntimeError, "Failed to connect to bus.*Nothing was installed"):
            self.install()
        self.manager = True
        with self.assertRaisesRegex(RuntimeError, "too long for a Unix socket"):
            install.install(str(self.home / ("long" * 30)))
        self.assertEqual((list(self.home.iterdir()), self.asked), ([], []))

    def test_it_says_that_a_logout_ends_the_queue(self):
        self.assertNotIn("enable-linger", self.install())
        self.linger = "Linger=no"
        self.assertIn("sudo loginctl enable-linger", self.install())

    def gpuq_is_installed(self, active=("gpuq.service",), blackbox=False):
        old = self.home / ".local/state/gpuq"
        (old / "jobs/abc").mkdir(parents=True)
        for name, text in (("queue.sqlite3", "history"), ("config.json", "{}"), ("jobs/abc/output.log", "said")):
            (old / name).write_text(text)
        self.unit("gpuq-job-.service.d").mkdir(parents=True)
        self.unit("gpuq-job-.service.d/50-cpu.conf").write_text("[Service]\nCPUAffinity=0-18\n")
        for name in ("gpuq.service", "gpuq-blackbox.service")[:1 + blackbox]:
            self.unit(name).write_text(f'ExecStart="python" "x/gpuq.py" --home "{old}" daemon')
        (self.home / ".local/bin").mkdir(parents=True)
        (self.home / ".local/bin/gpuq").symlink_to("/old/gpuq.py")
        self.active = set(active)
        return old

    def files(self):
        """Everything but the release folders of Noona itself."""
        return {str(path.relative_to(self.home)): os.readlink(path) if path.is_symlink() else path.read_text()
                for path in self.home.rglob("*") if (path.is_symlink() or path.is_file()) and "share/noona" not in str(path)}

    def test_it_takes_over_from_gpuq(self):
        old, new = self.gpuq_is_installed(blackbox=True, active=("gpuq.service", "gpuq-blackbox.service")), self.home / "state"
        said = self.install()
        self.assertFalse(old.exists())
        self.assertEqual([(new / name).read_text() for name in ("queue.sqlite3", "jobs/abc/output.log")], ["history", "said"])
        self.assertIn("CPUAffinity=0-18", self.unit("noona-job-.service.d/50-cpu.conf").read_text())
        self.assertEqual(self.active, {"noona.service", "noona-blackbox.service"})
        self.assertFalse(self.unit("gpuq.service").exists() or self.unit("gpuq-blackbox.service").exists())
        self.assertLess(self.asked.index(["stop", "gpuq.service", "gpuq-blackbox.service"]), self.asked.index(["restart", "noona.service"]))
        commands = [(self.home / ".local/bin" / name).resolve() for name in ("gpuq", "noona")]
        self.assertEqual(commands[0], commands[1])
        self.assertIn("Noona has taken over from gpuq", said)
        kept = next((self.home / ".local/share/noona").glob("gpuq-*"))
        self.assertEqual(sorted(p.name for p in kept.iterdir()), ["gpuq", "gpuq-blackbox.service", "gpuq.service"])
        self.asked.clear()
        self.assertNotIn("taken over", self.install())  # the next one is an ordinary update
        self.assertFalse([words for words in self.asked if "gpuq.service" in words])
        self.assertEqual((new / "queue.sqlite3").read_text(), "history")

    def test_not_while_a_gpuq_job_runs(self):
        self.gpuq_is_installed()
        before, self.jobs = self.files(), ["gpuq-job-abc.service"]
        with self.assertRaisesRegex(RuntimeError, "still runs 1 job.*gpuq-job-abc.service"):
            self.install()
        self.assertEqual((self.files(), self.active), (before, {"gpuq.service"}))

    def test_gpuq_comes_back_if_noona_does_not_come_up(self):
        for active in (("gpuq.service",), ()):  # also one that its owner had stopped
            with self.subTest(active=active):
                self.setUp()
                self.gpuq_is_installed(active=active)
                before, self.ready = self.files(), False
                with patch.object(time, "sleep", lambda s: None), \
                        patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
                    with self.assertRaisesRegex(RuntimeError, "did not become ready"), \
                            contextlib.redirect_stderr(io.StringIO()) as err:
                        self.install()
                self.assertEqual("gpuq is back as it was and runs again" in err.getvalue(), bool(active))
                after = self.files()
                after.pop(".config/systemd/user/noona.service")
                self.assertEqual((after, self.active), (before, set(active)))
                self.assertIn(["disable", "--now", "noona.service"], self.asked)

    def test_gpuq_stays_off_if_a_silent_noona_has_started_a_job(self):
        self.gpuq_is_installed()
        self.ready, self.jobs = False, ["noona-job-new.service"]
        with patch.object(time, "sleep", lambda s: None), patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
            with self.assertRaisesRegex(RuntimeError, "noona-job-new.service still runs, so gpuq was not started again"):
                self.install()
        self.assertEqual(self.active, set())

    def test_a_queue_of_its_own_is_never_replaced(self):
        old = self.gpuq_is_installed()
        (self.home / "state").mkdir()
        (self.home / "state/queue.sqlite3").write_text("newer")
        self.install()
        self.assertEqual([(home / "queue.sqlite3").read_text() for home in (old, self.home / "state")], ["history", "newer"])

    def test_limits_of_the_owner_are_not_lost(self):
        self.gpuq_is_installed()
        old_policy = self.home / "policy.json"
        old_policy.write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "Nothing was changed.*sudo cp"):
            install.Switch(self.home / "state", self.home, "now").begin(old_policy, self.home / "missing/policy.json")
        self.assertEqual((self.asked, self.active), ([], {"gpuq.service"}))

    def test_percent_and_spaces_in_a_path(self):
        self.assertEqual(install.quote("/a b/100%"), '"/a b/100%%"')


class CommandLineTests(unittest.TestCase):
    def test_what_stands_behind_two_dashes_is_not_ours(self):
        _, args = cli.parse(["--home", "duel", "duel", "--max-pairs", "3", "--", "a", "--json", "--", "b", "--max-pairs"])
        self.assertEqual((args.home, args.max_pairs, args.json), ("duel", 3, False))
        self.assertEqual(args.command, ["a", "--json", "--", "b", "--max-pairs"])

    def test_run_keeps_the_command_as_it_is(self):
        for words in (["python", "x.py", "--gb", "3"], ["--", "sh", "-c", "a -- b"], ["a", "--", "b"]):
            _, args = cli.parse(["run", "--gb", "2", *words])
            self.assertEqual((args.gb, args.command), (2, words))

    def test_the_old_name_still_works(self):
        for command, note in (("/x/bin/gpuq", True), ("/x/bin/noona", False)):
            with patch.object(cli.sys, "argv", [command, "guide"]), contextlib.redirect_stdout(io.StringIO()) as out, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(), 0)
            self.assertIn("Noona agent contract", out.getvalue())
            self.assertEqual("gpuq is now called noona" in err.getvalue(), note)
        with patch.dict(os.environ, GPUQ_SESSION="old", GPUQ_OWNER="me", NOONA_OWNER="you"), \
                contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop("NOONA_SESSION", None)
            cli.called_by_the_old_name()
            _, args = cli.parse(["run", "--gb", "1", "true"])
            self.assertEqual((args.session, args.owner), ("old", "you"))

    def test_the_black_box_has_its_own_options(self):
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run(["python3", "bin/noona", "--home", home, "blackbox", "--record", "--duration", "1.5"],
                                  cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--home", home, "blackbox", "--tail", "1", "--summary"]), 0)
            self.assertIn("bb1 seq=", out.getvalue())


if __name__ == "__main__":
    unittest.main()
