"""Every feature once, on a real card, through the installed `noona` command. For a machine that has nothing else to do.

  everything.py --out DIR --torch PYTHON --vllm PYTHON [--model NAME] [STEP ...]

Each step plants something whose right answer is known and says PASS or FAIL. PYTHON is the interpreter of an environment
with PyTorch and transformers, or with vLLM 0.9.2. A failed step never stops the others. DIR keeps every output."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

PROGRAMS = Path(__file__).resolve().parent / "programs"
PORT = 8123
STEPS = {}


def step(function):
    STEPS[function.__name__] = function
    return function


class Bench:
    def __init__(self, options):
        self.out, self.torch, self.vllm = Path(options.out).resolve(), options.torch, options.vllm
        self.model, self.room, self.gb = options.model, options.gpu_gb, options.gb
        self.lines = []

    def noona(self, *words, log=None, timeout=3300):
        """Runs noona like a person would. Returns (exit status, output, messages)."""
        done = subprocess.run(["noona", *map(str, words)], capture_output=True, text=True, timeout=timeout,
                              env=dict(os.environ, NOONA_SESSION="everything"))
        if log:
            (self.out / log).write_text(f"$ noona {' '.join(map(str, words))}\n{done.stdout}\n--- stderr\n{done.stderr}\n--- exit {done.returncode}\n")
        return done.returncode, done.stdout, done.stderr

    def gpu(self, gb=None):
        return ["--gpu-share", "100", "--gpu-gb", gb or self.room, "--gb", self.gb]

    def say(self, good, name, what):
        line = f"{'PASS' if good else 'FAIL'} {name}: {what}"
        self.lines.append(line)
        print(line, flush=True)


def job_id(messages):
    return re.search(r"submitted (\w+)", messages).group(1)


@step
def duel(b):
    """The slow and the quick way through the same attention: the quick one has to win."""
    way = lambda name: [b.torch, PROGRAMS / "attention.py", name]
    code, out, _ = b.noona("duel", *b.gpu(3), "--isolation", "gpu", "--metric", r" ms=(\S+)", "--lower", "--must-match", r"sum=(\S+)",
                          "--", *way("plain"), "--", *way("flash"), log="duel.txt")
    b.say(code == 0 and "B IS BETTER" in out, "duel", next((x for x in out.splitlines() if "BETTER" in x or "NO " in x), f"exit {code}"))


@step
def eyetest(b):
    for kind in ("clean", "leaky"):
        code, _, messages = b.noona("run", *b.gpu(3), "--eyetest", "--", b.torch, PROGRAMS / "look.py", kind, log=f"eyetest-{kind}.txt")
        report = b.noona("report", job_id(messages), log=f"eyetest-{kind}-report.txt")[1]
        b.say(code == 0 and ("sees the future" in report) == (kind == "leaky") and "What " in report, f"eyetest, {kind} model",
              next((x for x in report.splitlines() if "future" in x), "nothing about later words")[:150])


@step
def insights(b):
    code, _, messages = b.noona("run", *b.gpu(), "--insights", "--", b.torch, PROGRAMS / "notes.py", b.model, log="insights.txt")
    found = b.noona("report", job_id(messages), "--json", log="insights-report.json")[1]
    kinds = sorted(json.loads(found)["insights"]) if found.startswith("{") else []
    b.say(code == 0 and len(kinds) >= 4, "insights", f"{len(kinds)} findings: {', '.join(kinds)}")


@step
def receipts(b):
    """A web server under load; one customer is told a wrong price. Later: every answer again, and who is to blame."""
    submitted = b.noona("submit", *b.gpu(), "--max-min", "30", "--receipts", "--name", "shop-server", "--", b.vllm, "-m",
                       "vllm.entrypoints.cli.main", "serve", b.model, "--port", PORT, "--max-model-len", "4096",
                       "--max-num-seqs", "64", "--gpu-memory-utilization", b.share)[1].strip()
    try:
        wait_for_server(b, submitted)
        said = subprocess.run([b.vllm, PROGRAMS / "shop.py", f"http://localhost:{PORT}", b.model, b.out / "shop.json"],
                              capture_output=True, text=True, timeout=400)
        (b.out / "shop.txt").write_text(said.stdout + said.stderr)
    finally:
        time.sleep(1)
        b.noona("cancel", submitted)
        b.noona("wait", submitted)
        b.noona("logs", submitted, log="server.txt")
    answers = json.loads((b.out / "shop.json").read_text())
    told = answers[17]
    b.say("67" in told["text"], "the trap", f"person 17 was told: {told['text']!r}")
    report = b.noona("report", submitted, log="receipts-report.txt")[1]
    kept = b.noona("report", submitted, "--json")[1]
    (b.out / "receipts-report.json").write_text(kept)
    b.say(bool(report), "receipts", " | ".join(report.splitlines()[:2])[:200])
    code, out, _ = b.noona("replay", submitted, "--odds", b.out / "odds.jsonl", log="replay.txt")
    exact, asked = map(int, re.search(r"EXACT PROBABILITIES for (\d+) of (\d+)", out).groups())
    silent = out.count("it ended before the first word")  # nothing was said, so there is nothing to compute: exit status 3
    b.say(exact + silent == asked and code == (3 if silent else 0), "replay, all answers", " ".join(out.split()[-40:])[-300:])
    served, computed = compare_odds(answers, b.out / "odds.jsonl")
    b.say(served > 1000 and computed == served, "odds", f"{computed} of {served} word probabilities equal what the server told")
    code, out, _ = b.noona("why", submitted, told["id"], "--good", r"\b48\b", log="why.txt")
    b.say(code == 0 and "Correction: the kettle costs 67" in out, "why", " ".join(out.split()[-45:])[-300:])
    (b.out / "server-job").write_text(submitted)


def compare_odds(answers, path):
    """(probabilities the server told its customers, how many of them came out the same in every digit)"""
    again = {row["name"]: row["logprobs"] for row in map(json.loads, path.read_text().splitlines())}
    served = same = 0
    for answer in answers:
        if answer["odds"] and answer["id"] in again:
            served += len(answer["odds"])
            same += sum(a == b for a, b in zip(answer["odds"], again[answer["id"]]))
    return served, same


def wait_for_server(b, job, port=PORT):
    """Up to 5 minutes from its start; the time it waits for its turn in the queue does not count."""
    began = None
    while began is None or time.time() - began < 300:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            return
        except OSError:
            state = json.loads(b.noona("explain", job)[1])["state"]
        if state in ("failed", "lost", "cancelled", "skipped"):
            raise RuntimeError(f"the server did not start ({state}); see server.txt")
        if state == "running" and began is None:
            began = time.time()
        time.sleep(1)
    raise RuntimeError("the server did not answer in 5 minutes")


@step
def customers(b):
    """One server, three customers, one of them planted to be in the way. What jam says from the log is then really tried."""
    submitted = b.noona("submit", *b.gpu(), "--max-min", "30", "--name", "crowd-server", "--", b.vllm, "-m", "vllm.entrypoints.cli.main",
                       "serve", b.model, "--port", PORT + 1, "--max-model-len", "16384", "--gpu-memory-utilization", b.share)[1].strip()
    crowd = lambda name, *words: subprocess.run([b.vllm, PROGRAMS / "crowd.py", f"http://localhost:{PORT + 1}", b.model, b.out / name, *words],
                                                capture_output=True, text=True, timeout=900, check=True)
    try:
        wait_for_server(b, submitted, PORT + 1)
        crowd("crowd-all.jsonl")
        crowd("crowd-without.jsonl", "--without", "documents")
        crowd("crowd-limit.jsonl", "--limit", "documents=1")
        prompts = {name: b.out / f"{name}-system.txt" for name in ("quick", "careful")}
        prompts["quick"].write_text("Do not explain or calculate step by step. Reply only with the word Answer, a colon and the number, like this: Answer: 17")
        prompts["careful"].write_text("Work it out step by step, briefly. The last line is the word Answer, a colon and the number, like this: Answer: 17")
        subprocess.run([b.vllm, PROGRAMS / "sums.py", f"http://localhost:{PORT + 1}/v1", b.model, prompts["quick"], b.out / "sums.jsonl"],
                       capture_output=True, text=True, timeout=900, check=True)
        server = [f"http://localhost:{PORT + 1}/v1", b.model]
        for old, new, wanted in (("quick", "careful", "IS BETTER"), ("quick", "quick", "TOO CLOSE")):
            code, out, _ = b.noona("preview", b.out / "sums.jsonl", "--same", "Answer: *([0-9,]+)", "--python", b.vllm, "--old", *server, "--new", *server,
                                  "--old-system", prompts[old], "--new-system", prompts[new], log=f"preview-{new}.txt")
            b.say(wanted in out and code == (0 if wanted == "IS BETTER" else 3), f"preview, {old} against {new}",
                  next((x for x in out.splitlines() if "predicted" in x), f"exit {code}"))
    finally:
        b.noona("cancel", submitted)
        b.noona("wait", submitted)
        b.noona("logs", submitted, log="crowd-server.txt")
    size = re.search(r"GPU KV cache size: ([\d,]+) tokens", (b.out / "crowd-server.txt").read_text())[1].replace(",", "")
    rows = lambda name: [json.loads(line) for line in (b.out / name).read_text().splitlines()]
    others = lambda name: [row for row in rows(name) if row["tenant"] != "documents"]
    waited = sum(row["e2e"] for row in others("crowd-all.jsonl")) - sum(row["e2e"] for row in others("crowd-without.jsonl"))
    ask = lambda log, *words: json.loads(b.noona("jam", b.out / "crowd-all.jsonl", "--kv-tokens", size, "--python", b.vllm, "--json", *words, log=log)[1])
    found = ask("jam.json")
    said = next(row for row in found["rows"] if row["tenant"] == "documents")
    b.say(found["exit_code"] == 0 and found["rows"][0]["tenant"] == "documents" and abs(said["wait"] - waited) < .3 * waited,
          "jam, who is in the way", f"documents, {said['wait']:.0f} s; really {waited:.0f} s; replay {found['miss']:.1%} off")
    slow = lambda rows: sorted(row["ttft"] for row in rows)[int(.95 * len(rows))]
    limited = ask("jam-limit.json", "--limit", "documents=1")
    for tenant in ("chat", "tools"):
        mine = [row for row in rows("crowd-limit.jsonl") if row["tenant"] == tenant]
        told = next(row for row in limited["rows"] if row["tenant"] == tenant)
        real = sum(row["e2e"] for row in mine) / len(mine)
        b.say(abs(told["e2e_new"] - real) < max(.5, .25 * real), f"jam, a limit tried on {tenant}",
              f"mean answer {told['e2e']:.1f} s, promised {told['e2e_new']:.1f}, really {real:.1f} s (slow start {slow(mine):.1f} s)")


@step
def try_model(b):
    code, out, _ = b.noona("replay", *b.gpu(), "--python", b.vllm, "--try", b.model, "--engine", '{"max_model_len": 4096}', log="try.txt")
    b.say(code == 0, "replay --try", " ".join(out.split()[-25:]))


@step
def check(b):
    """The same training five times: right, and with four planted faults."""
    rows = b.out / "rows.jsonl"
    rows.write_text("".join(json.dumps(dict(messages=[
        dict(role="user", content=f"What is {i} plus {i * 3 % 17}?"),
        dict(role="assistant", content=f"The sum of {i} and {i * 3 % 17} is {i + i * 3 % 17}.")])) + "\n" for i in range(40)))
    job = b.out / "job.json"
    job.write_text(json.dumps(dict(model=b.small, rows=str(rows), train_on="answers", max_length=256, trainable="all", lr=1e-5,
                                   schedule="linear", warmup=1, steps=4, accumulate=1, weight_decay=0.01)))
    wanted = dict(none="", shifted="shifted", prompt="prompt", frozen="never move", wrong="wrong words")
    for fault, word in wanted.items():
        code, out, _ = b.noona("check", *b.gpu(min(12, b.room)), job, "--python", b.torch, "--", PROGRAMS / "train.py", job, fault, log=f"check-{fault}.txt")
        good = (code == 0) if fault == "none" else (code == 3 and word in out)
        b.say(good, f"check, fault: {fault}", next((x.strip() for x in out.splitlines() if word and word in x), f"exit {code}")[:200])


@step
def sources(b):
    rows = b.out / "sources.jsonl"
    rows.write_text("".join(json.dumps(dict(source=name, text=f"{name} {i}")) + "\n" for name in ("sums", "poems", "chat") for i in range(60)))
    code, out, _ = b.noona("sources", "--cpu-only", "--gb", 2, rows, "--by", "source", "--", b.torch, PROGRAMS / "sources.py", log="sources.txt")
    b.say(code == 0 and "sums" in out, "sources", " ".join(out.split())[-250:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--torch", required=True)
    p.add_argument("--vllm", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--small", default="Qwen/Qwen2.5-0.5B-Instruct", help="the model of the training check")
    p.add_argument("--gpu-gb", type=float, default=10)
    p.add_argument("--gb", type=float, default=10, help="CPU memory of each job; loading a model may take as much as its files")
    p.add_argument("--share", type=float, default=0.6, help="vLLM's --gpu-memory-utilization, to go with --gpu-gb")
    p.add_argument("steps", nargs="*", metavar="STEP", help=", ".join(STEPS))
    options = p.parse_args()
    if set(options.steps) - set(STEPS):
        p.error(f"steps are {', '.join(STEPS)}")
    b = Bench(options)
    b.small, b.share = options.small, options.share
    b.out.mkdir(parents=True, exist_ok=True)
    began = time.time()

    def run(name):
        start = time.time()
        try:
            STEPS[name](b)
        except Exception as exc:
            b.say(False, name, f"{type(exc).__name__}: {exc}")
        print(f"     {name}: {time.time() - start:.0f} s", flush=True)

    # All at once: they wait for each other in the queue, which is what it is for. Only the duel wants to be alone.
    steps = options.steps or list(STEPS)
    with concurrent.futures.ThreadPoolExecutor(8) as people:
        list(people.map(run, [name for name in steps if name != "duel"]))
    if "duel" in steps:
        run("duel")
    failed = sum(line.startswith("FAIL") for line in b.lines)
    (b.out / "summary.txt").write_text("\n".join(b.lines) + "\n")
    print(f"{len(b.lines) - failed} of {len(b.lines)} passed in {time.time() - began:.0f} s")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
