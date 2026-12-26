"""Three customers of one vLLM server for 40 seconds: chat, tools with a shared beginning, and a few very long documents.
crowd.py URL MODEL LOG.jsonl [--without TENANT] [--limit TENANT=N]     writes the log that `noona jam` reads"""
import argparse
import asyncio
import json
import random
import time
import uuid

import aiohttp

SECONDS = 40


def requests():
    r, rows = random.Random(4), []
    for tenant, every, prompt, output in (("chat", .25, 700, 160), ("tools", .3, 3000, 20), ("documents", .9, 13000, 60)):
        for i in range(int(SECONDS / every)):
            rows.append((i * every + r.random() * every, tenant, int(prompt * r.uniform(.8, 1.15)), int(output * r.uniform(.6, 1.3))))
    return sorted(rows)


async def main(a):
    fresh = uuid.uuid4().hex  # nothing of an earlier run is found in the cache
    rows = [(number, *row) for number, row in enumerate(requests()) if row[1] != a.without]
    tenant, _, most = (a.limit or "=1").partition("=")
    door, begin = asyncio.Semaphore(int(most)), time.perf_counter() + 1

    async def one(session, number, at, who, prompt, output):
        ids = ["tools-1", "tools-2", "tools-3", "tools-4"] if who == "tools" else []
        ids += [f"{number}-{k}" for k in range(len(ids), -(-prompt // 512))]
        text = [t for i in ids for t in random.Random(fresh + i).choices(range(1000, 90000), k=512)][:prompt]
        await asyncio.sleep(max(0, begin + at - time.perf_counter()))
        start, first = time.perf_counter(), None
        async with door if who == tenant else asyncio.Semaphore(1):
            body = dict(model=a.model, prompt=text, max_tokens=output, ignore_eos=True, temperature=0, stream=True)
            async with session.post(a.url + "/v1/completions", json=body) as reply:
                reply.raise_for_status()
                async for line in reply.content:
                    if line.startswith(b"data: {") and first is None:
                        first = time.perf_counter()
        return dict(tenant=who, arrival=start - begin, prompt=prompt, output=output, ttft=first - start, e2e=time.perf_counter() - start, hash_ids=ids)

    connections = aiohttp.TCPConnector(limit=0, force_close=True)
    async with aiohttp.ClientSession(connector=connections, timeout=aiohttp.ClientTimeout(total=600)) as session:
        done = await asyncio.gather(*[one(session, *row) for row in rows])
    with open(a.log, "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in done)


p = argparse.ArgumentParser()
for name in ("url", "model", "log"):
    p.add_argument(name)
p.add_argument("--without")
p.add_argument("--limit")
asyncio.run(main(p.parse_args()))
