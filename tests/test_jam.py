"""noona jam: the replay of vLLM's scheduler and cache on cases small enough to check by hand, and the whole job."""
import argparse
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from noona.features import jam

HAS_NUMPY = all(importlib.util.find_spec(name) for name in jam.NEEDS)
if HAS_NUMPY:
    import numpy as np
    from noona.features import jam_replay as replay
ROOT = Path(__file__).resolve().parents[1]
JOB = dict(id="abc", state="succeeded", reason="command exited")
ROW = dict(tenant="a", arrival=0, prompt=100, output=5, ttft=0.1, e2e=0.5)
SPEED = [0.016, 4e-4, 1.9e-4, 1e-4, 9e-3]  # close to an RTX 3090 with a 7B model


def traffic(seed=0, ids=False):
    """A minute of two busy tenants and one that sends few but very long prompts."""
    r, rows = random.Random(seed), []
    for tenant, every, prompt, output in (("chat", 0.6, 900, 150), ("tools", 1.0, 2500, 20), ("documents", 6, 11000, 100)):
        for number in range(int(60 / every)):
            row = dict(tenant=tenant, arrival=number * every + r.random() * every, prompt=int(prompt * r.uniform(.6, 1.3)),
                       output=int(output * r.uniform(.6, 1.3)), ttft=0, e2e=0)
            if ids and tenant == "tools":  # everybody's tool calls begin with the same 1536 tokens
                row["hash_ids"] = ["t0", "t1", "t2"] + [f"{number}-{k}" for k in range(3, -(-row["prompt"] // 512))]
            rows.append(row)
    return rows


def served(rows, server, noise=0.05, seed=1, limits=None):
    """The log a server with SPEED would have written, with a little noise."""
    r, log = random.Random(seed), replay.Log(rows)
    ttft, e2e, state = log.run(server, np.array(SPEED), noise=lambda did: r.gauss(1, noise), limits=limits)
    rows = sorted(rows, key=lambda row: row["arrival"])
    return [dict(row, ttft=float(a) + .02, e2e=float(b) + .02, cached=int(hit))
            for row, a, b, hit in zip(rows, ttft, e2e, state[5])]


class PlainCache:
    """The same rules as replay.Cache, written the slow and obvious way: one list of free blocks, one list of copies."""
    def __init__(self, blocks):
        self.free, self.content, self.stored = list(range(blocks)), {}, []  # stored: (key, block), the oldest first

    def find(self, keys, most):
        found = []
        for key in keys[:most]:
            copies = [block for known, block in self.stored if known == key]
            if not copies:
                break
            found.append(copies[0])
        return found


@unittest.skipUnless(HAS_NUMPY, "needs numpy and scipy")
class SchedulerTests(unittest.TestCase):
    def play(self, requests, server=None, **options):
        """requests: (arrival, prompt, output). Every step takes one second."""
        arrival, prompt, output = zip(*requests)
        first, last, *_, work, hits = replay.simulate(list(arrival), list(prompt), list(output), [0] * len(prompt),
                                                      server or replay.Server(100000, max_batched=100), [1, 0, 0, 0, 0], **options)
        return first.tolist(), last.tolist(), work, hits.tolist()

    def test_one_request(self):
        first, last, work, _ = self.play([(5, 250, 3)])
        self.assertEqual((first, last), ([8], [10]))  # 100 + 100 + 50 tokens read, then two more words
        self.assertEqual([row[2] for row in work], [100, 100, 50, 0, 0])
        self.assertEqual([row[1] for row in work], [0, 0, 0, 1, 1])
        self.assertAlmostEqual(work[2][4], 50 * 225 / 1e6)

    def test_first_come_first_served(self):
        first, last, *_ = self.play([(0, 100, 2), (0.5, 100, 1), (0.6, 50, 1)])
        self.assertEqual(first, [1, 3, 3])  # step 2 writes one word and reads 99 tokens of the second request
        self.assertEqual(last, [2, 3, 3])

    def test_long_prompts_in_pieces(self):
        first, *_ = self.play([(0, 90, 1)], replay.Server(1000, max_batched=100, threshold=40))
        self.assertEqual(first, [3])

    def test_a_limit_keeps_the_rest_at_the_door(self):
        requests = [(0, 10, 3), (0, 10, 3), (0, 10, 3)]
        self.assertEqual(self.play(requests)[1], [3, 3, 3])
        self.assertEqual(self.play(requests, tenant=["a", "a", "b"], limits={"a": 1})[1], [3, 6, 3])

    def test_most_requests_at_once(self):
        self.assertEqual(self.play([(0, 10, 2), (0, 10, 2)], replay.Server(1000, max_seqs=1))[1], [2, 4])

    def test_a_full_cache_puts_the_last_one_back(self):
        # 4 blocks of 16. Both start; when the first needs a third block, the second loses its two and reads them again.
        first, last, work, _ = self.play([(0, 32, 4), (0, 31, 4)], replay.Server(64, max_batched=100))
        self.assertEqual((first, last[0]), ([1, 1], 4))
        self.assertGreater(last[1], 5)
        self.assertEqual(sum(row[2] for row in work), 32 + 31 + 32)  # the prompt and the word it had written, once more

    def test_what_does_not_fit_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "kv-tokens"):
            self.play([(0, 100, 1)], replay.Server(64))

    def test_hits_of_the_log_are_kept_without_ids(self):
        first = replay.simulate([0], [250], [1], [200], replay.Server(1000, max_batched=100), [1, 0, 0, 0, 0])[0]
        self.assertEqual(first.tolist(), [1])  # 192 of the 200 are whole blocks, so 58 are left to read


@unittest.skipUnless(HAS_NUMPY, "needs numpy and scipy")
class CacheTests(unittest.TestCase):
    def test_the_same_as_the_plain_way(self):
        r, found_any = random.Random(3), 0
        for _ in range(60):
            blocks = r.randint(8, 40)
            cache, plain, users, held = replay.Cache(blocks), PlainCache(blocks), [0] * blocks, []
            for _ in range(120):
                if held and r.random() < .45:
                    mine = held.pop(r.randrange(len(held)))
                    cache.release(mine)
                    for block in reversed(mine):
                        users[block] -= 1
                        if not users[block]:
                            plain.free.append(block)
                    continue
                family = r.randrange(4)
                keys = [(family, place) if place < 5 else (r.random(), place) for place in range(r.randint(1, 8))]
                found = cache.find(keys, len(keys) - 1)
                self.assertEqual(found, plain.find(keys, len(keys) - 1))
                found_any += len(found)
                new = len(keys) - len(found)
                self.assertEqual(cache.unused(found), sum(not users[block] for block in found))
                if new + cache.unused(found) > len(cache.free):
                    continue
                cache.touch(found)
                for block in found:
                    if not users[block]:
                        plain.free.remove(block)
                    users[block] += 1
                taken, wanted = cache.take(new), [plain.free.pop(0) for _ in range(new)]
                self.assertEqual(taken, wanted)
                plain.stored = [(key, block) for key, block in plain.stored if block not in taken]
                for block in taken:
                    users[block] = 1
                cache.store(found + taken, keys, len(found), len(keys))
                plain.stored += list(zip(keys[len(found):], taken))
                held.append(found + taken)
                self.assertEqual(list(cache.free), plain.free)
        self.assertGreater(found_any, 1000)

    def test_a_shared_beginning_is_read_once(self):
        rows = [dict(ROW, tenant=name, arrival=when, prompt=1100, hash_ids=["x", "y", name])
                for name, when in (("a", 0), ("b", 50), ("c", 100))]
        hits = replay.Log(rows).run(replay.Server(20000), SPEED)[2][5]
        self.assertEqual(hits.tolist(), [0, 1024, 1024])
        long_break = [dict(ROW, tenant="z", arrival=70 + i, prompt=9000) for i in range(3)]  # pushes x and y out
        hits = replay.Log(rows + long_break).run(replay.Server(20000), SPEED)[2][5]
        self.assertEqual(hits.tolist(), [0, 1024, 0, 0, 0, 0])

    def test_the_last_token_is_always_read(self):
        rows = [dict(ROW, arrival=when, prompt=512, output=1, hash_ids=["x"]) for when in (0, 50)]
        self.assertEqual(replay.Log(rows).run(replay.Server(20000), SPEED)[2][5].tolist(), [0, 496])

    def test_keys(self):
        keys = replay.block_keys(7, ["x", "y"], 40, 30, 32)  # two ids for 40 tokens: the answer has none
        self.assertEqual(keys, [("x", 0), ("x", 1), (~7, 2), (~7, 3)])
        keys = replay.block_keys(7, ["x", "y", "z"], 40, 30, 32)  # ids for the answer too
        self.assertEqual(keys, [("x", 0), ("x", 1), ("y", 0), ("y", 1)])

    def test_nothing_shared_is_the_same_as_no_cache(self):
        rows = traffic()
        plain = replay.Log(rows).run(replay.Server(10**6), SPEED)
        with_cache = replay.Log([dict(row, hash_ids=[str(i)]) for i, row in enumerate(rows)]).run(replay.Server(10**6), SPEED)
        np.testing.assert_array_equal(plain[1], with_cache[1])


@unittest.skipUnless(HAS_NUMPY, "needs numpy and scipy")
class AnswerTests(unittest.TestCase):
    """A pretended server with known step times writes the log; what is asked can then really be tried on it."""
    @classmethod
    def setUpClass(cls):
        cls.server = replay.Server(60000)
        cls.rows = served(traffic(ids=True), cls.server)
        cls.log = replay.Log([{k: v for k, v in row.items() if k != "cached"} for row in cls.rows])
        cls.error, cls.theta, cls.delay = replay.fit(cls.log, cls.server)

    def test_blame(self):
        self.assertLess(self.error, 0.1)
        found = {row["tenant"]: row for row in replay.blame(self.log, self.server, self.theta)}
        truth = {}
        for tenant in found:
            left = served([row for row in self.rows if row["tenant"] != tenant], self.server, seed=2)
            truth[tenant] = sum(row["e2e"] for row in self.rows if row["tenant"] != tenant) - sum(row["e2e"] for row in left)
        self.assertEqual(max(found, key=lambda name: found[name]["wait"]), max(truth, key=truth.get))
        for tenant, row in found.items():
            self.assertLess(abs(row["wait"] - truth[tenant]), 0.15 * max(truth.values()), tenant)

    def test_no_limit_is_named_if_none_is_enough(self):
        """Even one long document at a time makes the others wait longer than the target."""
        others = self.log.tenant != "documents"
        alone = self.log.run(self.server, self.theta, limits={"documents": 1})[0]
        target = float(np.percentile(alone[others], 95)) - .2
        self.assertEqual(replay.limit(self.log, self.server, self.theta, self.delay, target, only="documents"), [])

    def test_a_limit_keeps_its_promise(self):
        r = random.Random(9)
        rows = [row for row in traffic(ids=True) if row["tenant"] != "documents"]
        rows += [dict(tenant="nightly", arrival=15 + r.random(), prompt=r.randint(1000, 3000), output=r.randint(100, 200), ttft=0, e2e=0)
                 for _ in range(60)]
        rows = served(rows, self.server)
        log = replay.Log([{k: v for k, v in row.items() if k != "cached"} for row in rows])
        _, theta, delay = replay.fit(log, self.server)
        now = np.percentile(log.ttft[log.tenant != "nightly"], 95)
        target = now / 2
        found = replay.limit(log, self.server, theta, delay, target, replay.alternatives(log, self.server, theta), only="nightly")
        self.assertEqual([row["tenant"] for row in found], ["nightly"])
        self.assertLessEqual(found[0]["high"], target)
        tried = served(rows, self.server, seed=4, limits={"nightly": found[0]["limit"]})
        self.assertLessEqual(np.percentile([row["ttft"] for row in tried if row["tenant"] != "nightly"], 95), target)
        self.assertIsNone(replay.limit(log, self.server, theta, delay, 10 * now, only="nightly"))

    def job(self, rows, **changes):
        """The whole job as the queue starts it. Returns (exit status, report)."""
        with tempfile.TemporaryDirectory() as home:
            file = Path(home, "log.jsonl")
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            spec = dict(dict(log=str(file), kv_tokens=60000, target=None, limits={}, new_max_batched=None, max_batched=2048,
                             max_seqs=256, long_prefill=0, hash_block=512), **changes)
            Path(home, "jobs/abc").mkdir(parents=True)
            done = subprocess.run([sys.executable, ROOT / "bin/noona", "--home", home, "feature-run", "jam", json.dumps(spec), "--"],
                                  env=dict(os.environ, NOONA_JOB_ID="abc"), capture_output=True, text=True, timeout=120)
            path = Path(home, "jobs/abc/jam.json")
            self.assertTrue(path.exists(), done.stderr)
            return done.returncode, jam.final(json.loads(path.read_text()), JOB)

    def test_the_job(self):
        code, report = self.job(self.rows)
        self.assertEqual((code, report["exit_code"]), (0, 0))
        self.assertIn("MOST WAITING IS CAUSED BY", report["text"])
        self.assertIn("from the cache", report["text"])
        self.assertAlmostEqual(report["cache"]["real"], report["cache"]["replay"], delta=0.03)

    def test_what_if_in_the_job(self):
        code, report = self.job(self.rows, limits={"documents": 1})
        self.assertEqual(code, 0)
        self.assertEqual([row["tenant"] for row in report["rows"]], ["chat", "documents", "tools"])

    def test_a_log_that_is_not_from_this_server(self):
        r = random.Random(0)
        code, report = self.job([dict(row, ttft=r.uniform(.1, 90), e2e=r.uniform(91, 200)) for row in self.rows])
        self.assertEqual((code, report["exit_code"]), (4, 4))
        self.assertIn("NO ANSWER", report["text"])

    def test_hits_without_ids_are_a_warning(self):
        report = self.job([{k: v for k, v in row.items() if k != "hash_ids"} for row in self.rows])[1]
        self.assertIn("CAREFUL", report["text"])


class TextTests(unittest.TestCase):
    def report(self, **changes):
        return dict(dict(outcome="answered", question="target", target=2.0, limits=[], requests=10, miss=.02, cache=None), **changes)

    def test_limits(self):
        none = jam.final(self.report(), JOB)
        self.assertEqual(none["exit_code"], 3)
        self.assertIn("NO SAFE LIMIT", none["text"])
        self.assertEqual(jam.final(self.report(limits=None), JOB)["exit_code"], 0)
        row = dict(tenant="docs", limit=3, others_now=9, others_p95=1.5, low=1.2, high=1.9, own_now=4, own=6)
        found = jam.final(self.report(limits=[row]), JOB)
        self.assertEqual(found["exit_code"], 0)
        self.assertIn("docs: at most 3 requests", found["text"])
        self.assertIn("(1.20 to 1.90)", found["text"])

    def test_what_cannot_be_believed(self):
        self.assertEqual(jam.final(self.report(limits=None, miss=.3), JOB)["exit_code"], 4)
        far = jam.final(self.report(limits=None, cache=dict(real=.5, replay=.3)), JOB)
        self.assertEqual(far["exit_code"], 4)
        self.assertIn("hash_ids", far["text"])


class PrepareTests(unittest.TestCase):
    def prepare(self, rows, *words):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "log.jsonl")
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            p = argparse.ArgumentParser()
            jam.arguments(p)
            return jam.prepare(p.parse_args([str(file), *(words or ("--kv-tokens", "9000"))]), None)

    def test_good(self):
        spec = self.prepare([ROW, dict(ROW, tenant="b=c")], "--kv-tokens", "9000", "--limit", "b=c=3")
        self.assertEqual((spec["limits"], spec["kv_tokens"], spec["max_batched"]), ({"b=c": 3}, 9000, 2048))
        json.dumps(spec)

    def test_wrong(self):
        two = [ROW, dict(ROW, tenant="b")]
        for rows, words, message in (
                ([ROW], (), "only one tenant"), ([dict(ROW, ttft=2)], (), "line 1.*ttft"), ([dict(ROW, prompt="x")], (), "prompt"),
                ([dict(ROW, tenant="")], (), "tenant"), ([dict(ROW, output=True)], (), "output"), ([dict(ROW, e2e=float("nan"))], (), "e2e"),
                ([dict(ROW, hash_ids="x")], (), "list"), (two, ("--kv-tokens", "100"), "does not fit"), (two, ("--kv-tokens", "0"), "at least 1"),
                (two, ("--kv-tokens", "9000", "--limit", "c=1"), "no tenant 'c'"), (two, ("--kv-tokens", "9000", "--limit", "b=0"), "TENANT=N"),
                (two, ("--kv-tokens", "9000", "--limit", "b=1", "--target", "1"), "choose one"), (two, ("--kv-tokens", "9000", "--target", "0"), "more than 0"),
                (two, ("--kv-tokens", "9000", "--hash-block", "100"), "multiple of 16")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.prepare(rows, *words)

    def test_ids(self):
        a, b = list(range(1200)), list(range(1100)) + [5] * 300
        self.assertEqual([x == y for x, y in zip(jam.hash_ids(a), jam.hash_ids(b))], [True, True, False])
        self.assertNotEqual(jam.hash_ids(a)[0], jam.hash_ids(a, salt=b"s")[0])
        self.assertNotEqual(jam.hash_ids([1] * 512 + a)[1], jam.hash_ids(a)[0])  # an id covers everything before it


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
