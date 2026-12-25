"""gpuq install into a made-up home. No systemd: what would be asked of it is written down instead."""
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from gpuqueue import cli, install


class InstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home, self.asked, self.ready = Path(folder.name), [], True
        for target, name, value in ((install.Path, "home", staticmethod(lambda: self.home)),
                                    (install.subprocess, "run", lambda argv, check: self.asked.append(argv[2:])),
                                    (cli, "rpc", self.answer)):
            replaced = patch.object(target, name, value)
            replaced.start()
            self.addCleanup(replaced.stop)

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
        launcher = self.home / ".local/bin/gpuq"
        self.assertTrue((launcher.resolve().parent / "gpuqueue/features/inside/sitecustomize.py").exists())
        self.assertIn(f'{launcher.resolve()}" --home', self.unit("gpuq.service").read_text())
        self.assertFalse(self.unit("gpuq-blackbox.service").exists())
        self.assertIn("gpuq install --blackbox", said)
        self.assertEqual(self.asked, [["daemon-reload"], ["enable", "gpuq.service"], ["restart", "gpuq.service"]])

    def test_the_black_box_moves_along_with_an_update(self):
        self.install(blackbox=True)
        first = self.unit("gpuq-blackbox.service").read_text()
        self.assertIn("blackbox --record --mlock", first)
        self.assertNotIn("{", first)
        self.asked.clear()
        self.install()
        self.assertNotEqual(self.unit("gpuq-blackbox.service").read_text(), first)
        self.assertIn(["restart", "gpuq-blackbox.service"], self.asked)

    def test_a_queue_that_does_not_come_up_leaves_the_old_command(self):
        self.install()
        old, self.ready = (self.home / ".local/bin/gpuq").resolve(), False
        with patch.object(time, "sleep", lambda s: None), patch.object(time, "monotonic", iter(range(0, 1000, 6)).__next__):
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                self.install()
        self.assertEqual((self.home / ".local/bin/gpuq").resolve(), old)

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

    def test_the_black_box_has_its_own_options(self):
        with tempfile.TemporaryDirectory() as home:
            done = subprocess.run(["python3", "gpuq.py", "--home", home, "blackbox", "--record", "--duration", "1.5"],
                                  cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(cli.main(["--home", home, "blackbox", "--tail", "1", "--summary"]), 0)
            self.assertIn("bb1 seq=", out.getvalue())


if __name__ == "__main__":
    unittest.main()
