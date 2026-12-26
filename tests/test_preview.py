"""noona preview: predictions on made-up people whose taste is known, and the whole job with files and with a small server."""
import argparse
import http.server
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import unittest

from noona.features import preview

HAS_NUMPY = all(importlib.util.find_spec(name) for name in preview.NEEDS)
if HAS_NUMPY:
    from noona.features import preview_predict
ROOT = Path(__file__).resolve().parents[1]
JOB = dict(id="abc", state="succeeded", reason="command exited")


def world(count, old, new, seed=0, times=8):
    """Every question has one right answer. The versions give it with these chances, else one of three wrong ones; people
    like a right answer 80% of the time and a wrong one 25%. Returns the logged answers, the reactions, the fresh answers."""
    r = random.Random(seed)
    hard = [r.gauss(0, .15) for _ in range(count)]

    def say(chance, i):
        return "right" if r.random() < min(1, max(0, chance + hard[i])) else f"wrong{r.randrange(3)}"
    logged = [say(old, i) for i in range(count)]
    liked = [r.random() < (.8 if answer == "right" else .25) for answer in logged]
    return logged, liked, [[say(old, i) for _ in range(times)] for i in range(count)], [[say(new, i) for _ in range(times)] for i in range(count)]


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class PredictTests(unittest.TestCase):
    def test_better_and_worse(self):
        for old, new in ((.4, .75), (.75, .4)):
            found, real = preview_predict.predict(*world(1500, old, new)), .55 * (new - old)
            self.assertLess(abs(found["change"] - real), .06)
            self.assertTrue(found["low"] <= real <= found["high"])
            self.assertGreater(found["low"] * found["high"], 0)

    def test_no_change_is_rarely_called_one(self):
        found = [preview_predict.predict(*world(500, .6, .6, seed), redraws=100) for seed in range(30)]
        self.assertLessEqual(sum(row["low"] > 0 or row["high"] < 0 for row in found), 3)


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class JobTests(unittest.TestCase):
    def job(self, log, old, new, same=None):
        with tempfile.TemporaryDirectory() as home:
            def put(name, rows):
                Path(home, name).write_text("".join(json.dumps(row) + "\n" for row in rows))
                return str(Path(home, name))
            put("log", log)
            versions = {which: version if isinstance(version, dict) else dict(file=put(which, [dict(answers=row) for row in version]))
                        for which, version in (("old", old), ("new", new))}
            Path(home, "jobs/abc").mkdir(parents=True)
            spec = dict(log=str(Path(home, "log")), same=same, times=8, temperature=.7, **versions)
            done = subprocess.run([sys.executable, ROOT / "bin/noona", "--home", home, "feature-run", "preview", json.dumps(spec), "--"],
                                  env=dict(os.environ, NOONA_JOB_ID="abc"), capture_output=True, text=True, timeout=120)
            path = Path(home, "jobs/abc/preview.json")
            self.assertTrue(path.exists(), done.stderr)
            return done.returncode, preview.final(json.loads(path.read_text()), JOB)

    def test_files(self):
        for chances, code, word in (((.4, .8), 0, "IS BETTER"), ((.8, .4), 3, "IS WORSE"), ((.6, .6), 3, "TOO CLOSE")):
            logged, liked, old, new = world(600, *chances)
            log = [dict(question=str(i), answer=a, liked=b) for i, (a, b) in enumerate(zip(logged, liked))]
            found, report = self.job(log, old, new)
            self.assertEqual((found, report["exit_code"]), (code, code), report["text"])
            self.assertIn(word, report["text"])
            self.assertIn("no skill on taste", report["text"])

    def test_answers_nobody_has_seen(self):
        logged, liked, old, _ = world(400, .6, .6)
        log = [dict(question=str(i), answer=a, liked=b) for i, (a, b) in enumerate(zip(logged, liked))]
        code, report = self.job(log, old, [[f"new {i}"] * 8 for i in range(400)])
        self.assertEqual((code, report["exit_code"]), (4, 4))
        self.assertIn("CANNOT TELL", report["text"])

    def test_a_server(self):
        logged, liked, old, new = world(400, .4, .85, seed=5)
        said, seen = dict(old=old, new=new), []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((body["model"], body["messages"][0]["role"], self.headers["Authorization"]))
                if self.path != "/v1/chat/completions":
                    return self.send_error(404)
                answers = said[body["model"]][int(body["messages"][-1]["content"])]
                data = json.dumps(dict(choices=[dict(message=dict(content=f"Well. Answer: {a}")) for a in answers[:body["n"]]])).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        log = [dict(question=str(i), answer=f"Answer: {a}", liked=b) for i, (a, b) in enumerate(zip(logged, liked))]
        at = lambda which, url=url, system="": dict(url=url, model=which, system=system)
        code, report = self.job(log, at("old"), at("new", system="Think."), same="Answer: (.*)")
        self.assertEqual(code, 0, report["text"])
        self.assertEqual(len(seen), 800)
        self.assertEqual({role for model, role, _ in seen if model == "new"}, {"system"})
        code, report = self.job(log, at("old"), at("new", url + "/nothing"), same="Answer: (.*)")
        self.assertEqual((code, report["exit_code"]), (4, 4))
        self.assertIn("NO RESULT", report["text"])


class SmallTests(unittest.TestCase):
    def test_groups(self):
        for a, b, same in (("Paris!", "  paris", None), ("I think so. Answer: B.", "Answer: b", "Answer: (.*)"), ("no such part", "", "Answer: (.*)")):
            self.assertEqual(preview.group(a, same), preview.group(b, same))
        self.assertNotEqual(preview.group("12.5"), preview.group("125"))
        self.assertNotEqual(preview.group("-3"), preview.group("3"))

    def test_text(self):
        report = dict(outcome="better", change=.1, low=.05, high=.15, known=.9, reactions=500, liked=.6, longer=2.0, again=.4)
        text = preview.final(report, JOB)["text"]
        self.assertIn("+10.0 points", text)
        self.assertEqual(text.count("CAREFUL"), 2)

    def prepare(self, count, *words):
        with tempfile.TemporaryDirectory() as folder:
            log, answers = Path(folder, "log"), Path(folder, "answers")
            log.write_text((json.dumps(dict(question="q", answer="a", liked=True)) + "\n") * count)
            answers.write_text((json.dumps(dict(answers=["a", "b"])) + "\n") * 300)
            p = argparse.ArgumentParser()
            preview.arguments(p)
            return preview.prepare(p.parse_args([str(log), *(str(answers) if word == "FILE" else word for word in words)]), None)

    def test_prepare(self):
        both = ("--old-answers", "FILE", "--new-answers", "FILE")
        json.dumps(self.prepare(300, *both))
        spec = self.prepare(300, "--old", "http://x/v1", "m", "--new-answers", "FILE")
        self.assertEqual(spec["old"], dict(url="http://x/v1", model="m", system=""))
        for count, words, message in (
                (299, both, "too few"), (301, both, "300 lines for 301"), (300, both[:2], "name the new version"),
                (300, (*both, "--old", "http://x", "m"), "one of the two"), (300, ("--old", "x", "m", *both[2:]), "not an address"),
                (300, (*both, "--same", "("), "--same"), (300, (*both, "--times", "1"), "--times")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.prepare(count, *words)


if __name__ == "__main__":
    unittest.main()
