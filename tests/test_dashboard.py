"""The dashboard with a fake nvidia-smi and temporary homes. No GPU, no driver call, no systemd."""
import http.client
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from noona import dashboard  # noqa: E402
from noona.dashboard import data as data_module, sampler as sampler_module, server, where  # noqa: E402
from noona.store import Store  # noqa: E402

FAKE = r'''#!/usr/bin/env python3
import os, sys, time
from pathlib import Path
folder = Path(__file__).parent
args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
with open(folder / "calls", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
mode = (folder / "mode").read_text() if (folder / "mode").exists() else ""
if "--query-compute-apps" in args:
    print("123, 2048, GPU-a, /usr/bin/python3")
    sys.exit(0)
wanted = args["--query-gpu"].split(",")
for name in ("utilization.encoder", "clocks_event_reasons.active", "power.draw"):
    if name in wanted and name in mode:
        print(f'Field "{name}" is not a valid field to query.')
        sys.exit(2)
row = {"index": "0", "uuid": "GPU-a", "name": "Fake", "driver_version": "1.0", "utilization.gpu": "50", "memory.used": "2048",
       "memory.total": "8192", "temperature.gpu": "60", "temperature.gpu.tlimit": "20", "clocks_throttle_reasons.active": "0x0000000000000004",
       "clocks_event_reasons.active": "0x0000000000000004", "power.draw": "100.5"}
period = int(sys.argv[sys.argv.index("-lms") + 1]) / 1000 if "-lms" in sys.argv else None
while True:
    print("Warning: something of the driver") if "warns" in mode else None
    print(", ".join(row.get(name, "[N/A]") for name in wanted), flush=True)
    if period is None or "dies" in mode:
        break
    time.sleep(100 if "hangs" in mode else 0.05)
'''


def wait_for(what, seconds=10):
    deadline = time.monotonic() + seconds
    while not what():
        if time.monotonic() > deadline:
            raise AssertionError("waited in vain")
        time.sleep(0.02)


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.smi = self.tmp / "nvidia-smi"
        self.smi.write_text(FAKE)
        self.smi.chmod(0o755)
        for name, value in dict(FAST=0.1, SLOW=0.3, STALL_EXTRA=0.7).items():
            patcher = mock.patch.object(sampler_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def mode(self, text):
        (self.tmp / "mode").write_text(text)

    def calls(self):
        path = self.tmp / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def job(self, state="succeeded", **more):
        store = Store(self.home)
        job = store.insert(dict(name="train", owner="me", session="", project="p", cwd="/", argv=["run", "--api-key", "sk-secret", "HF_TOKEN=abc"],
                                gb=1, cpus=1, gpu=50, isolation="shared", max_seconds=60, after=[], gpu_gb=1))
        now = time.time()
        store.update(job, state=state, started=now - 30, ended=None if state == "running" else now - 1, **more)
        store.db.close()
        folder = self.home / "jobs" / job["id"]
        folder.mkdir(parents=True)
        (folder / "output.log").write_text("héllo\nexport MY_PASSWORD=hunter2\n")
        (folder / "manifest.json").write_text('{"env": {"SECRET": "never"}}')
        return job

    def sampler(self, **more):
        sampler = sampler_module.Sampler(self.home, program=str(self.smi), **more)
        self.addCleanup(sampler.stop)
        return sampler


class Served(Case):
    def serve(self, peer=None, public=False):
        sampler = self.sampler()
        app = server.App(data_module.Data(self.home), sampler, "the-key", **({"peer": peer} if peer else {}))
        app.start(public, [0])
        self.addCleanup(app.close)
        return app

    def get(self, app, path, method="GET", host=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", app.port, timeout=10)
        headers = {name.replace("_", "-"): value for name, value in headers.items()}
        if host:
            headers["Host"] = host
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, dict(response.getheaders()), body


class Access(Served):
    def test_own_account_on_localhost_needs_no_key(self):
        app = self.serve()
        for host in (None, "localhost:1234", "[::1]:9"):
            status, headers, _ = self.get(app, "/api/now", host=host)
            self.assertEqual(status, 200, host)
        self.assertIn("default-src 'self'", headers["Content-Security-Policy"])
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_a_public_page_needs_the_key_even_from_this_account(self):
        app = self.serve(public=True)  # a proxy that runs as us and hides itself would look just like this
        for host in (None, "localhost:1234"):
            self.assertEqual(self.get(app, "/api/now", host=host)[0], 403)
        self.assertEqual(self.get(app, "/api/now", Cookie=f"noona_key_{app.port}=the-key")[0], 200)

    def test_a_log_is_masked_wherever_a_piece_of_it_begins(self):
        job, data = self.job(), data_module.Data(self.home)
        whole = "ok\nrun --api-key sk-abcdefgh next\n"
        (self.home / "jobs" / job["id"] / "output.log").write_text(whole)
        for start in range(len(whole) + 1):
            text = data.log(job["id"], start)["text"]
            self.assertFalse(set("abcdfgh") & set(text.replace("--api-key", "").replace("api-key", "").replace("pi-key", "")), (start, text))
        self.assertEqual(data.log(job["id"], 0)["text"], "ok\nrun --api-key *** next\n")

    def test_a_log_is_masked_wherever_a_piece_of_it_ends(self):
        job, data = self.job(), data_module.Data(self.home)
        for quote in ("", "'", '"'):
            whole = f"MY_TOKEN={quote}0123456789{quote} next\n"
            path = self.home / "jobs" / job["id"] / "output.log"
            for end in range(len(whole) + 1):  # the job is still writing this line
                path.write_text(whole[:end])
                first = data.log(job["id"], 0)
                path.write_text(whole)
                text = first["text"] + data.log(job["id"], first["to"])["text"]
                self.assertFalse(set("0123456789") & set(text), (quote, end, text))

    def test_foreign_host_needs_the_key(self):
        app = self.serve()
        self.assertEqual(self.get(app, "/api/now", host="evil.example")[0], 403)
        self.assertEqual(self.get(app, "/api/now?key=wrong", host="evil.example")[0], 403)
        self.assertEqual(self.get(app, "/api/now", host="evil.example", Cookie=f"noona_key_{app.port}=nope")[0], 403)
        status, headers, _ = self.get(app, "/?key=the-key", host="x.proxy.runpod.net")
        self.assertEqual((status, headers["Location"]), (302, "./"))
        self.assertIn("HttpOnly; SameSite=Lax", headers["Set-Cookie"])
        cookie = headers["Set-Cookie"].split(";")[0]
        self.assertEqual(self.get(app, "/api/now", host="x.proxy.runpod.net", Cookie=cookie)[0], 200)

    def test_a_proxy_that_says_localhost_needs_the_key(self):
        app = self.serve()
        for name in server.PROXY_HEADERS:
            headers = {name.replace("-", "_"): "1.2.3.4"}
            self.assertEqual(self.get(app, "/api/now", **headers)[0], 403, name)
            self.assertEqual(self.get(app, "/api/now", Cookie=f"noona_key_{app.port}=the-key", **headers)[0], 200, name)

    def test_another_account_and_unknown_account_are_refused(self):
        for uid in (os.getuid() + 1234, None):
            app = self.serve(peer=lambda *_: uid)
            self.assertEqual(self.get(app, "/api/now")[0], 403)
            self.assertEqual(self.get(app, "/api/now", Cookie=f"noona_key_{app.port}=the-key")[0], 200)

    def test_the_kernel_table_names_our_account(self):
        app = self.serve()
        client = socket.create_connection(("127.0.0.1", app.port))
        self.addCleanup(client.close)
        self.assertEqual(server.peer_uid(client.getsockname(), client.getpeername()), os.getuid())

    def test_only_reading(self):
        app = self.serve()
        for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
            self.assertEqual(self.get(app, "/api/now", method=method)[0], 405, method)
        self.assertEqual(self.get(app, "/api/now", method="HEAD")[2], b"")
        self.assertEqual(self.get(app, "/api/now", Sec_Fetch_Site="cross-site")[0], 403)

    def test_paths_lead_nowhere(self):
        app = self.serve()
        for path in ("/../cli.py", "/%2e%2e/cli.py", "/.hidden", "//etc/passwd", "/api/log/..%2f..%2fdashboard.json",
                     "/api/log/../../x", "/api/job/zz", "/api/log/" + "0" * 32):
            self.assertEqual(self.get(app, path)[0], 404, path)
        job = self.job()
        log = self.home / "jobs" / job["id"] / "output.log"
        log.unlink()
        log.symlink_to("/etc/hostname")
        self.assertEqual(json.loads(self.get(app, f"/api/log/{job['id']}")[2])["text"], "")

    def test_secrets_are_masked_and_the_environment_is_never_served(self):
        app, job = self.serve(), self.job()
        answers = [self.get(app, path)[2].decode() for path in ("/api/jobs", f"/api/job/{job['id']}", f"/api/log/{job['id']}")]
        for answer in answers:
            for secret in ("sk-secret", "abc\"", "hunter2", "never"):
                self.assertNotIn(secret, answer)
        self.assertIn("--api-key ***", answers[0])
        piece = json.loads(self.get(app, f"/api/log/{job['id']}?from=2")[2])  # byte 2 is inside the é
        self.assertTrue(piece["text"].startswith("llo"))
        self.assertEqual(piece["from"], 3)

    def test_a_broken_report_does_not_break_the_job(self):
        app, job = self.serve(), self.job()
        folder = self.home / "jobs" / job["id"]
        (folder / "duel.json").write_text("{half")
        (folder / "insights.json").write_text('{"speed limit": {"error": "no"}}')
        answer = json.loads(self.get(app, f"/api/job/{job['id']}")[2])
        texts = {finding["feature"]: finding["text"] for finding in answer["findings"]}
        self.assertIn("cannot be read", texts["duel"])
        self.assertIn("insights", texts)
        status, headers, body = self.get(app, "/api/findings")
        self.assertEqual(len(json.loads(body)["findings"]), 2)
        self.assertEqual(self.get(app, "/api/findings", If_None_Match=headers["ETag"])[0], 304)

    def test_secrets_inside_reports_are_masked_and_long_lists_left_out(self):
        app, job = self.serve(), self.job()
        folder = self.home / "jobs" / job["id"]
        (folder / "eyetest.jsonl").write_text(json.dumps(dict(
            model="M", kind="text", input=[1], training=False, runs=1, rows=1, weak=0, unsure=0, repeatable=True, noise=0,
            findings=[dict(level="problem", text="seen HF_TOKEN=hf_abc", map=["x"])],
            spec=dict(A=["vllm", "--api-key", "sk-xyz", "MY_SECRET=s3"]), many=list(range(5000)))) + "\n")
        for path in (f"/api/job/{job['id']}", "/api/findings"):
            answer = self.get(app, path)[2].decode()
            for secret in ("hf_abc", "sk-xyz", "s3\""):
                self.assertNotIn(secret, answer)
        self.assertIn("***", answer)
        tidy = data_module.tidy(dict(answers=[1] * 5000, few=[1]))
        self.assertEqual(tidy, dict(answers_total=5000, few=[1]))

    def test_a_closed_database_is_read_also_where_we_may_not_write(self):
        job = self.job()  # its Store is closed again: no -wal and no -shm are left
        self.assertEqual(sorted(p.name for p in self.home.glob("queue.sqlite3*")), ["queue.sqlite3"])
        self.addCleanup(os.chmod, self.home, 0o700)
        os.chmod(self.home, 0o500)
        self.assertEqual(data_module.Data(self.home).job(job["id"])["name"], "train")

    def test_without_a_queue(self):
        app = self.serve()
        answer = json.loads(self.get(app, "/api/now")[2])
        self.assertEqual((answer["queue"]["running"], answer["jobs"]), (False, []))
        self.assertFalse((self.home / "queue.sqlite3").exists(), "reading must not create a database")
        self.job(state="running")
        wait_for(lambda: json.loads(self.get(app, "/api/now")[2])["gpus"])
        wait_for(lambda: json.loads(self.get(app, "/api/now")[2])["gpus"][0]["processes"])
        answer = json.loads(self.get(app, "/api/now")[2])
        self.assertTrue(answer["jobs"][0]["stale"])
        gpu = answer["gpus"][0]
        self.assertEqual((gpu["temp_limit"], gpu["held_back"][0]["code"], gpu["unlisted_gb"]), (80, "power", 0.0))

    def test_a_busy_queue_is_not_a_queue_that_is_gone(self):
        data = data_module.Data(self.home)
        with mock.patch.object(data_module, "queue_rpc", side_effect=[dict(jobs=[]), TimeoutError("timed out"), TimeoutError("timed out"),
                                                                      ConnectionRefusedError()]):
            self.assertEqual(data.status(), dict(jobs=[]))
            data.status_at = -10
            self.assertEqual(data.status(), dict(jobs=[]))  # busy for a moment
            data.status_at, data.status_good = -10, time.monotonic() - 60
            self.assertIsNone(data.status())
            self.assertIn("does not answer", data.status_error)
            data.status_at, data.status_good = -10, time.monotonic()
            self.assertIsNone(data.status())  # its socket is closed: gone at once
            self.assertIn("not running", data.status_error)

    def test_projects_and_jobs_of_the_history(self):
        app, job = self.serve(), self.job(exit_code=3)
        (self.home / "jobs" / job["id"] / "duel.json").write_text("{}")
        self.assertEqual(json.loads(self.get(app, "/api/now")[2])["projects"], ["p"])
        shown = json.loads(self.get(app, "/api/history?seconds=600")[2])["jobs"][0]
        self.assertEqual((shown["exit_code"], shown["found"]), (3, ["duel"]))
        store = Store(self.home)
        store.insert(dict(name="x", owner="me", session="", project="a-later-one", isolation="shared"))
        store.db.close()
        self.assertEqual(json.loads(self.get(app, "/api/now")[2])["projects"], ["p", "a-later-one"])

    def test_card_of_a_job(self):
        app, job = self.serve(), self.job()
        app.sampler.stop()  # the history below is all there is
        app.sampler.history = sampler_module.History()
        now = time.time()
        for i in range(30):
            app.sampler.history.add([now - 30 + i, 10, 1, [[80, 80, 1, 200, 70 + i % 3, 1500, 9000, 2 if i < 12 else 0]]])
        card = json.loads(self.get(app, f"/api/job/{job['id']}")[2])["card"]
        self.assertAlmostEqual(card["held"]["power"], 0.4, delta=0.1)
        self.assertGreater(card["covered"], 0.8)
        self.assertEqual((card["power_w"], card["temp_max"], card["others"]), (200, 72, 0))


class Sampling(Case):
    def start(self):
        sampler = self.sampler()
        sampler.start()
        return sampler

    def test_one_child_however_many_look(self):
        sampler = self.sampler()
        app = server.App(data_module.Data(self.home), sampler, "k")
        app.start(False, [0])
        self.addCleanup(app.close)
        threads = [threading.Thread(target=lambda: [sampler.touch() or app.now() for _ in range(20)]) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wait_for(lambda: sampler.gpus)
        time.sleep(0.5)
        loops = [call for call in self.calls() if "-lms" in call]
        self.assertEqual(len(loops), 1, loops)
        self.assertEqual(sampler.spawned, 2)  # the first question, then the loop
        for call in self.calls():
            self.assertTrue(call.startswith(("--query-gpu=", "--query-compute-apps=")), call)

    def test_unknown_fields_are_replaced_or_dropped(self):
        self.mode("utilization.encoder clocks_event_reasons.active")
        sampler = self.start()
        wait_for(lambda: sampler.gpus)
        gpu = sampler.gpus[0]
        self.assertIsNone(gpu["enc_util"])
        self.assertEqual(gpu["held_back"][0]["code"], "power")  # through the older name

    def test_a_warning_is_not_a_failure(self):
        self.mode("warns")
        sampler = self.start()
        wait_for(lambda: sampler.gpus)
        time.sleep(0.4)
        self.assertIsNone(sampler.error)

    def test_dying_and_hanging(self):
        for mode in ("dies", "hangs"):
            self.mode("")
            sampler = self.start()
            wait_for(lambda: sampler.gpus)
            self.mode(mode)
            sampler.touch()  # a new pace, so a new child, which now misbehaves
            wait_for(lambda: sampler.error)
            self.mode("")
            wait_for(lambda: sampler.error is None and sampler.gpus, 20)
            sampler.stop()

    def test_no_nvidia_smi(self):
        sampler = sampler_module.Sampler(self.home, program=str(self.tmp / "absent"))
        self.addCleanup(sampler.stop)
        sampler.start()
        wait_for(lambda: sampler.error and sampler.history.fine)
        self.assertIn("not found", sampler.error)

    def test_history_is_saved_and_loaded(self):
        sampler = self.start()
        wait_for(lambda: sampler.gpus)
        sampler.stop()
        again = sampler_module.History()
        again.load(self.home / "dashboard-history")
        self.assertTrue(again.fine and again.coarse)
        self.assertEqual(again.start, sampler.history.start)
        self.assertIsNotNone(again.start)
        (self.home / "dashboard-history").write_text("{torn")
        sampler_module.History().load(self.home / "dashboard-history")


class Downsampling(unittest.TestCase):
    def test_a_sample_stands_until_the_next_one(self):
        history, now = sampler_module.History(), 1_000_000.0
        row = lambda t, util, held: [t, 1.0, 2.0, [[util, util, 1, 100, 50, 1000, 9000, held]]]
        for i in range(40):  # ten minutes at 15 s, then five at 2 s
            history.add(row(now - 900 + 15 * i, 10, 2))
        for i in range(150):
            history.add(row(now - 300 + 2 * i, 100 if i == 5 else 20, 4))
        answer = history.answer(900, 900, now=now)
        self.assertEqual(answer["step"], 2)  # fine where it was sampled finely, and no holes where it was not
        self.assertNotIn(None, answer["gpus"][0]["util"][1:])
        self.assertEqual(max(x for x in answer["gpus"][0]["util_max"] if x is not None), 100)
        later = history.answer(900, 900, since=answer["t"][-3], now=now)
        self.assertEqual(later["t"], answer["t"][-3:])
        self.assertLess(history.answer(200, 100, now=now)["step"], 5)

    def test_what_was_not_recorded_is_null(self):
        history, now = sampler_module.History(), 1_000_000.0
        for t in [now - 600, now - 585, now - 30, now - 15]:
            history.add([t, 1.0, 2.0, []])
        answer = history.answer(600, 300, now=now)
        # the sample of 585 s ago stands for a while, the gap is a gap, and 30 s ago it goes on
        self.assertEqual([t - now for t, x in zip(answer["t"], answer["cpu"]) if x is None], list(range(-562, -30, 2)))


    def test_a_reading_left_out_once_stands_too(self):
        history, now = sampler_module.History(), 1_000_000.0
        for t, gpus in ((-20, [[50, 50, 1, 100, 50, 1000, 9000, 0]]), (-16, [[60, 60, 1, None, 50, 1000, 9000, 0]]), (-12, []),
                        (-8, [[70, 70, 1, 120, 50, 1000, 9000, 0]])):
            history.add([now + t, 1.0, 2.0, gpus])
        card = history.answer(60, 30, now=now)["gpus"][0]
        self.assertEqual([x for x in card["power_w"] if x], [100] * 6 + [120] * 5)
        self.assertEqual([x for x in card["util"] if x], [50, 50, 60, 60, 60, 60, 70, 70, 70, 70, 70])

    def test_the_headline_names_the_fault(self):
        text = "FOUND in train.py: 2 things the job description does not ask for.\n  - labels shifted: the word\n  - end token missing: 16 of 16\nEither"
        self.assertEqual(data_module.headline(text), "FOUND in train.py: labels shifted, end token missing")
        self.assertEqual(data_module.headline("some text\nB IS BETTER, by 2 times\n- a: b"), "B IS BETTER, by 2 times")
        for text, wanted in (("AT 10% STRENGTH: old 100%\nNO REPAIR: no strength keeps both.", "NO REPAIR: no strength keeps both."),
                             ("What Net sees (image)\n $ 81% of the pixels you load do not reach the answer\nok Fine", "$ 81% of the pixels you load do not reach the answer"),
                             ("The served answer: '67' (wrong)\nTHE CAUSE: 5: Stock. There\n   the sentence: It costs 67.", "THE CAUSE: “It costs 67.”"),
                             ("EXACT PROBABILITIES for 8 of 8 answers, in /a/b.jsonl", "EXACT PROBABILITIES for 8 of 8 answers"),
                             ("tenant   slow start (p95)   mean answer\nchat   244.23 -> 56.49 s   171.64 -> 65.73 s\ntools  245.78 -> 55.98 s  134.37 -> 34.61 s",
                              "With this limit a mean answer takes chat 172 -> 66 s, tools 134 -> 35 s"), ("", "")):
            self.assertEqual(data_module.headline(text), wanted)

    def test_a_job_without_a_name_is_called_after_its_program(self):
        name = lambda *argv, name="job": data_module.shown_name(dict(name=name, argv=list(argv)))
        self.assertEqual(name("/v/bin/python", "/x/train.py", "--lr", "1"), "train.py")
        self.assertEqual(name("python", "-m", "vllm.entrypoints.cli.main", "serve"), "vllm.entrypoints.cli.main")
        self.assertEqual((name("/usr/bin/blender"), name("a", name="mine"), name()), ("blender", "mine", "job"))


class Printed(unittest.TestCase):
    def say(self, env, public=False, container=False, port=7667):
        with mock.patch.object(where, "in_container", lambda env: container):
            return where.message(port, "KEY", public, False, env)

    def test_desktop(self):
        text = self.say(dict(DISPLAY=":0"))
        self.assertIn("http://localhost:7667", text)
        self.assertIn("Does not return after a reboot", text)
        self.assertNotIn("ssh", text)
        self.assertNotIn("KEY", text)

    def test_ssh_server(self):
        self.assertIn("-L 7667:localhost:7667", self.say(dict(SSH_CONNECTION="x")))

    def test_vast(self):
        env = dict(VAST_TCP_PORT_22="41022", PUBLIC_IPADDR="1.2.3.4", VAST_TCP_PORT_8080="1", VAST_TCP_PORT_6006="41006")
        self.assertIn("ssh -p 41022 root@1.2.3.4 -L 7667:localhost:7667", self.say(env, container=True))
        self.assertEqual(where.candidates(env, True, None)[0], 6006)
        self.assertEqual(where.candidates(env, False, None)[0], 7667)
        self.assertIn("http://1.2.3.4:41006/?key=KEY", self.say(env, public=True, container=True, port=6006))
        text = self.say(env, public=True, container=True)
        self.assertIn("no free open port", text)
        self.assertIn("Anyone with this link can look, commands and logs too", text)

    def test_vast_identity_ports(self):
        env = dict(VAST_TCP_PORT_22="41022", VAST_TCP_PORT_70000="41234", PUBLIC_IPADDR="1.2.3.4")
        self.assertEqual(where.mapped_ports(env), {41234: 41234})
        self.assertEqual(where.candidates(env, True, None)[0], 41234)
        self.assertIn("http://1.2.3.4:41234/?key=KEY", self.say(env, public=True, container=True, port=41234))

    def test_the_start_environment_of_a_container(self):
        with tempfile.TemporaryDirectory() as folder:
            init, file = Path(folder) / "environ", Path(folder) / "environment"
            init.write_bytes(b"PUBLIC_IPADDR=9.9.9.9\0VAST_TCP_PORT_22=1\0")
            file.write_text('export A="b"\nPUBLIC_IPADDR=0.0.0.0\n')
            env = where.environment({}, init, file)
        self.assertEqual((env["A"], env["PUBLIC_IPADDR"]), ("b", "9.9.9.9"))


class Command(Case):
    """The command itself, with a real background process. A temporary home never gets a service."""
    def setUp(self):
        super().setUp()
        warnings.filterwarnings("ignore", "subprocess .* is still running", ResourceWarning)  # it is meant to
        patcher = mock.patch.dict(os.environ, PATH=f"{self.tmp}:{os.environ['PATH']}", DISPLAY=":0")
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("NOONA_JOB_ID", None)
        self.addCleanup(dashboard.stop, self.home)

    def test_up_again_and_off(self):
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        dashboard.write_state(self.home, dict(port=port))  # the address of last time
        first = dashboard.up(self.home)
        state = dashboard.read_state(self.home)
        self.assertEqual(state["port"], port)
        self.assertEqual(os.stat(self.home / "dashboard.json").st_mode & 0o777, 0o600)
        self.assertEqual(dashboard.up(self.home), first)
        self.assertEqual(dashboard.read_state(self.home)["pid"], state["pid"])
        connection = http.client.HTTPConnection("localhost", state["port"], timeout=10)
        connection.request("GET", "/api/now")
        self.assertEqual(connection.getresponse().status, 200)
        connection.close()
        dashboard.move(self.home, dashboard.own_entry())  # as `noona install` does
        moved = dashboard.read_state(self.home)
        self.assertNotEqual(moved["pid"], state["pid"])
        self.assertEqual((moved["port"], moved["key"]), (state["port"], state["key"]))
        self.assertEqual(dashboard.down(self.home), "Noona dashboard is off.")
        self.assertFalse(dashboard.running(self.home))
        self.assertNotIn("key", dashboard.read_state(self.home))
        self.assertEqual(dashboard.down(self.home), "Noona dashboard was not up.")
        dashboard.move(self.home, dashboard.own_entry())
        self.assertFalse(dashboard.running(self.home))

    def test_port_taken(self):
        with socket.create_server(("127.0.0.1", 0)) as taken:
            busy = taken.getsockname()[1]
            servers, port = server.listen(mock.Mock(), False, [busy, 0])
            for one in servers:
                one.server_close()
            self.assertNotEqual(port, busy)
            with self.assertRaisesRegex(RuntimeError, "no free port"):
                dashboard.up(self.home, port=busy)
        self.assertFalse(dashboard.running(self.home))
        self.assertEqual(dashboard.read_state(self.home), dict(on=False, port=busy))

    def test_a_service_that_cannot_start_is_taken_down_again(self):
        units, said = self.tmp / "unit", []

        def systemctl(*words):
            said.append(words[0])

        def run(argv, **more):
            said.extend(argv[2:3])
        with mock.patch.object(dashboard, "has_service", return_value=True), \
                mock.patch.object(dashboard, "DEFAULT_HOME", self.home), \
                mock.patch.object(dashboard, "unit_file", return_value=units), \
                mock.patch.object(dashboard.install, "write_unit", lambda *a, **k: units.write_text("unit")), \
                mock.patch.object(dashboard.install, "systemctl", systemctl), \
                mock.patch.object(dashboard.subprocess, "run", run), \
                mock.patch.object(dashboard.time, "monotonic", side_effect=range(0, 10000, 20)):
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                dashboard.up(self.home)
        self.assertFalse(units.exists())
        self.assertIn("disable", said)
        self.assertFalse(dashboard.read_state(self.home)["on"])

    def test_not_inside_a_job(self):
        with mock.patch.dict(os.environ, NOONA_JOB_ID="x"), self.assertRaisesRegex(ValueError, "job of the queue"):
            dashboard.up(self.home)

    def test_a_service_only_for_the_usual_home(self):
        with mock.patch.object(dashboard.subprocess, "run", side_effect=AssertionError("systemctl must not be asked")):
            self.assertFalse(dashboard.has_service(self.home))


if __name__ == "__main__":
    unittest.main()
