"""The log of a program that multiplies and is used by made-up people: 80% like a right answer, 25% a wrong one.
sums.py URL MODEL SYSTEM.txt LOG.jsonl"""
import concurrent.futures
import json
from pathlib import Path
import random
import re
import sys
import urllib.request

url, model, system, log = sys.argv[1:]
r, system = random.Random(1), Path(system).read_text()
pairs = [(r.randint(12, 99), r.randint(12, 99)) for _ in range(500)]


def ask(pair):
    body = dict(model=model, temperature=.7, messages=[dict(role="system", content=system), dict(role="user", content="What is %d x %d?" % pair)])
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=300))["choices"][0]["message"]["content"]


with concurrent.futures.ThreadPoolExecutor(32) as pool:
    answers = list(pool.map(ask, pairs))
with open(log, "w") as file:
    for (a, b), answer in zip(pairs, answers):
        numbers = re.findall(r"[\d,]+", answer)
        right = bool(numbers) and numbers[-1].replace(",", "") == str(a * b)
        file.write(json.dumps(dict(question=f"What is {a} x {b}?", answer=answer, liked=r.random() < (.8 if right else .25))) + "\n")
