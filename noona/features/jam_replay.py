"""The replay behind `noona jam`: vLLM's scheduler and its prefix cache, step by step, without a GPU.

What the server did is computed from the log alone: which requests came when, how long they are, and the server's
settings. How long one step takes on this card is learned from the log too (fit). Then the same traffic can be played
again without one tenant, or with a limit on it.

It follows vLLM's default: first come, first served, long prompts in pieces, the last one in is the first one out when
the cache is full. Needs numpy and scipy, so it is only imported inside the job.
"""
from collections import OrderedDict, deque

import numpy as np
from scipy.optimize import nnls

BLOCK = 16  # tokens in one block of vLLM's cache

# A first guess at the time of one step, in seconds: for the step itself, for each answer being written, for each prompt
# token read, for each 1000 tokens of context of the answers, and for each million of prompt tokens x their context.
START = np.array([4e-3, 5e-5, 1e-4, 1e-5, 1e-6])
GUESSES = (1, 4, 0.3)  # the learning starts from each of these times START: under overload one start can get stuck
MARGIN = 0.10          # a limit must also hold on a server this much slower or faster than the learned one


class Server:
    def __init__(self, kv_tokens, max_batched=2048, max_seqs=256, threshold=0):
        self.kv, self.max_batched, self.max_seqs, self.threshold = kv_tokens // BLOCK, max_batched, max_seqs, threshold


class Cache:
    """vLLM's prefix cache. Blocks nobody uses wait in a queue, the longest unused is overwritten first, and until then
    what is in them can be found again."""
    def __init__(self, blocks):
        self.free = OrderedDict.fromkeys(range(blocks))
        self.users = [0] * blocks
        self.key = [None] * blocks
        self.where = {}  # {key: {block: None}}, the oldest copy first

    def find(self, keys, most):
        found = []
        for key in keys[:most]:
            copies = self.where.get(key)
            if not copies:
                break
            found.append(next(iter(copies)))
        return found

    def unused(self, blocks):
        return sum(self.users[block] == 0 for block in blocks)

    def touch(self, blocks):
        for block in blocks:
            if self.users[block] == 0:
                del self.free[block]
            self.users[block] += 1

    def take(self, count):
        taken = []
        for _ in range(count):
            block = self.free.popitem(last=False)[0]
            key = self.key[block]
            if key is not None:
                copies = self.where[key]
                del copies[block]
                self.key[block] = None
                if not copies:
                    del self.where[key]
            self.users[block] = 1
            taken.append(block)
        return taken

    def store(self, blocks, keys, first, end):
        for place in range(first, end):
            self.key[blocks[place]] = keys[place]
            self.where.setdefault(keys[place], {})[blocks[place]] = None

    def release(self, blocks):
        for block in reversed(blocks):
            self.users[block] -= 1
            if self.users[block] == 0:
                self.free[block] = None


def block_keys(number, ids, prompt, output, unit):
    """One key for each full block of a request's prompt and answer. Blocks without a known id are its own."""
    if len(ids) > -(-prompt // unit):
        known = prompt + output
    else:
        known = min(prompt, len(ids) * unit)
    blocks_per_id = unit // BLOCK
    return [(ids[place // blocks_per_id], place % blocks_per_id)
            if (place + 1) * BLOCK <= known and place // blocks_per_id < len(ids) else (~number, place)
            for place in range((prompt + output) // BLOCK)]


def simulate(arrival, prompt, output, cached, server, theta, limits=None, tenant=None, noise=None, keys=None):
    """Plays the requests, which must be in order of arrival. Returns for each request the time of its first and of its
    last token, then for each step its begin, its end and what it did, then for each request the prompt tokens it found
    in the cache.

    limits: {tenant: most of its requests inside the server at once}; the others wait at the door.
    keys: block_keys of every request; then the prefix cache is played too. Without them the hits in `cached` are kept."""
    count = len(arrival)
    first, last = np.full(count, np.nan), np.full(count, np.nan)
    done, made, blocks = [0] * count, [0] * count, [0] * count  # tokens in the cache, tokens written, blocks held
    free, hits, cache = server.kv, list(cached), None
    if keys:
        cache = Cache(server.kv - 1)  # vLLM keeps one block for itself
        free, hits = server.kv - 1, [-1] * count
        own, stored = [[] for _ in range(count)], [0] * count
    waiting, running, door, inside = deque(), [], {}, {}
    now, coming, ended = 0.0, 0, 0
    begins, ends, work = [], [], []

    def admit(i):
        if limits and tenant[i] in limits:
            if inside.get(tenant[i], 0) >= limits[tenant[i]]:
                door.setdefault(tenant[i], deque()).append(i)
                return
            inside[tenant[i]] = inside.get(tenant[i], 0) + 1
        waiting.append(i)

    def piece(wanted, budget):
        if 0 < server.threshold < wanted:
            wanted = server.threshold
        return min(wanted, budget)

    while ended < count:
        while coming < count and arrival[coming] <= now:
            admit(coming)
            coming += 1
        if not running and not waiting:
            now = arrival[coming]
            continue

        # Those already running come first. Without room the last one in is put back into the queue.
        budget, plan, put_back, place = server.max_batched, [], False, 0
        while place < len(running) and budget > 0:
            i = running[place]
            tokens = piece(prompt[i] + made[i] - done[i], budget)
            need = -(-(done[i] + tokens) // BLOCK) - blocks[i]
            fits = True
            while need > free:
                victim = running.pop()
                done[victim] = 0
                waiting.appendleft(victim)
                put_back = True
                if cache:
                    cache.release(own[victim])
                    own[victim] = []
                    free = len(cache.free)
                else:
                    free += blocks[victim]
                blocks[victim] = 0
                if victim == i:
                    fits = False
                    break
            if not fits:
                break
            free -= need
            blocks[i] += need
            plan.append((i, tokens))
            budget -= tokens
            place += 1
            if cache:
                if need:
                    own[i] += cache.take(need)
                full = (done[i] + tokens) // BLOCK
                if full > stored[i]:
                    cache.store(own[i], keys[i], stored[i], full)
                    stored[i] = full

        # Then the queue, as far as there is room.
        while not put_back and waiting and budget > 0 and len(running) < server.max_seqs:
            i = waiting[0]
            if cache:
                found = cache.find(keys[i], (prompt[i] + made[i] - 1) // BLOCK)
                have = len(found) * BLOCK
            else:
                have = min(cached[i], prompt[i] - 1) // BLOCK * BLOCK
            tokens = piece(prompt[i] + made[i] - have, budget)
            need = -(-(have + tokens) // BLOCK)
            if (need - len(found) + cache.unused(found) if cache else need) > free:
                break
            if cache:
                cache.touch(found)
                own[i] = found + cache.take(need - len(found))
                free = len(cache.free)
                full = (have + tokens) // BLOCK
                cache.store(own[i], keys[i], len(found), full)
                stored[i] = full
                if hits[i] < 0:
                    hits[i] = have
            else:
                free -= need
            waiting.popleft()
            done[i], blocks[i] = have, need
            running.append(i)
            plan.append((i, tokens))
            budget -= tokens
        if not plan:
            raise ValueError("a request of this log does not fit into the cache; is --kv-tokens right?")

        writing = reading = context = 0
        reading_context = 0.0
        for i, tokens in plan:
            if tokens == 1 and made[i]:
                writing += 1
                context += done[i]
            else:
                reading += tokens
                reading_context += tokens * (done[i] + tokens / 2)
        did = (1.0, writing, reading, context / 1e3, reading_context / 1e6)
        seconds = sum(a * b for a, b in zip(did, theta))
        if noise is not None:
            seconds *= noise(did)
        begins.append(now)
        now += seconds
        ends.append(now)
        work.append(did)

        somebody_left = False
        for i, tokens in plan:
            done[i] += tokens
            if done[i] < prompt[i] + made[i]:
                continue
            made[i] += 1
            if made[i] == 1:
                first[i] = now
            if made[i] < output[i]:
                continue
            last[i] = now
            ended += 1
            somebody_left = True
            if cache:
                cache.release(own[i])
                own[i] = []
                free = len(cache.free)
            else:
                free += blocks[i]
            blocks[i] = 0
            if limits and tenant[i] in limits:
                inside[tenant[i]] -= 1
                if door.get(tenant[i]):
                    inside[tenant[i]] += 1
                    waiting.append(door[tenant[i]].popleft())
        if somebody_left:
            running = [i for i in running if made[i] < output[i]]
    return first, last, np.array(begins), np.array(ends), np.array(work), np.array(hits)


class Log:
    """The requests of a log, and playing them again."""
    def __init__(self, rows, unit=512):
        rows = sorted(rows, key=lambda row: row["arrival"])
        begin = rows[0]["arrival"]
        self.tenant = np.array([str(row["tenant"]) for row in rows])
        self.arrival = np.array([row["arrival"] - begin for row in rows], float)
        self.prompt = [int(row["prompt"]) for row in rows]
        self.output = [max(1, int(row["output"])) for row in rows]
        self.cached = [int(row.get("cached") or 0) for row in rows]
        self.seen = np.array([-1 if row.get("cached") is None else row["cached"] for row in rows])  # -1: not in the log
        self.ttft = np.array([row["ttft"] for row in rows], float)
        self.e2e = np.array([row["e2e"] for row in rows], float)
        self.keys = None
        if any(row.get("hash_ids") for row in rows):
            self.keys = [block_keys(number, row.get("hash_ids") or [], prompt, output, unit)
                         for number, (row, prompt, output) in enumerate(zip(rows, self.prompt, self.output))]

    def tenants(self):
        return sorted(set(self.tenant.tolist()))

    def run(self, server, theta, keep=None, **options):
        """Plays the log, or the part of it that `keep` marks. Returns time to first token and to the end of each request
        that was played, and what simulate() returns about the steps, the times and the cache."""
        chosen = np.arange(len(self.arrival)) if keep is None else np.flatnonzero(keep)
        def part(values):
            return [values[i] for i in chosen]
        first, last, begins, ends, work, hits = simulate(
            list(self.arrival[chosen]), part(self.prompt), part(self.output), part(self.cached), server, theta,
            tenant=part(self.tenant), keys=self.keys and part(self.keys), **options)
        arrival = self.arrival[chosen]
        return first - arrival, last - arrival, (begins, ends, work, first, last, hits)


# ---- learning the time of a step ----

def work_until(begins, ends, work):
    """A function: the work done up to any moments, one column for each kind of work, in straight lines inside a step."""
    grid = np.empty(2 * len(begins))
    grid[::2], grid[1::2] = begins, ends
    total = np.cumsum(work, 0)
    height = np.zeros((2 * len(begins), 5))
    height[1::2] = total
    height[2::2] = total[:-1]
    return lambda times: np.stack([np.interp(times, grid, height[:, kind]) for kind in range(5)], 1)


def equations(log, state):
    """The time to the first token and the time from there to the end, of every request, as sums of work x time.
    The last column is one fixed delay outside the server's steps. Short waits weigh as much as long ones."""
    begins, ends, work, first, last, _ = state
    until = work_until(begins, ends, work)
    weight_first, weight_rest = 1 / (log.ttft + .1), 1 / (log.e2e - log.ttft + .1)
    count = len(first)
    before = np.hstack([until(first) - until(log.arrival), np.ones((count, 1))])
    after = np.hstack([until(last) - until(first), np.zeros((count, 1))])
    left = np.vstack([before * weight_first[:, None], after * weight_rest[:, None]])
    right = np.concatenate([log.ttft * weight_first, (log.e2e - log.ttft) * weight_rest])
    return left, right, np.abs(left).max(0) + 1e-12


def fit(log, server, rounds=25):
    """Learns the five numbers of a step, and the fixed delay. Returns (error, theta, delay)."""
    return min((fit_from(log, server, START * factor, rounds) for factor in GUESSES), key=lambda best: best[0])


def fit_from(log, server, start, rounds):
    """What each step did depends on how long the steps took, so: play, solve for the times, play again."""
    theta, best = start.copy(), (np.inf, start, 0.0)
    most = float(log.ttft.min())  # no fixed delay can be longer than the fastest first token
    for turn in range(rounds):
        ttft, e2e, state = log.run(server, theta)
        delay = min(most, max(0.0, float(np.median(log.ttft - ttft)))) if turn else 0.0
        error = float(np.mean(np.abs(ttft + delay - log.ttft)) / np.mean(log.ttft)
                      + np.mean(np.abs(e2e + delay - log.e2e)) / np.mean(log.e2e))
        if error < best[0]:
            best = (error, theta.copy(), delay)
        left, right, scale = equations(log, state)
        new = nnls(left / scale, right)[0] / scale
        if new[5] > most:
            new = nnls(left[:, :5] / scale[:5], right - most * left[:, 5])[0] / scale[:5]
        new = new[:5]
        if not new.any():
            break
        part = .7 if turn < 8 else .35
        following = theta * (1 - part) + new * part
        if np.allclose(following, theta, rtol=2e-3):
            break
        theta = following
    return best


def alternatives(log, server, theta, count=6, seed=0):
    """Other step times that explain the log nearly as well: learned again from random redraws of the requests."""
    rng, found = np.random.default_rng(seed), []
    left, right, scale = equations(log, log.run(server, theta)[2])
    requests = len(log.arrival)
    for _ in range(count):
        drawn = rng.integers(0, requests, requests)
        drawn = np.concatenate([drawn, drawn + requests])
        other = (nnls(left[drawn] / scale, right[drawn])[0] / scale)[:5]
        if other.any():
            found.append(other)
    return found


# ---- the three questions ----

def blame(log, server, theta):
    """For every tenant: how much sooner the others would have been done without it. The worst first."""
    ttft, e2e, state = log.run(server, theta)
    rows, prompt = [], np.array(log.prompt)
    tokens = prompt + np.array(log.output)
    for tenant in log.tenants():
        others = log.tenant != tenant
        if not others.any():
            continue
        ttft_without, e2e_without, state_without = log.run(server, theta, keep=others)
        rows.append(dict(
            tenant=tenant, requests=float((~others).mean()), tokens=float(tokens[~others].sum() / tokens.sum()),
            wait=float((e2e[others] - e2e_without).sum()), others=int(others.sum()),
            p95=float(np.percentile(ttft[others], 95)), p95_without=float(np.percentile(ttft_without, 95)),
            cache=float(state[5][others].sum() / prompt[others].sum()),
            cache_without=float(state_without[5].sum() / prompt[others].sum())))
    total = sum(max(0, row["wait"]) for row in rows) or 1
    for row in rows:
        row["share"] = max(0, row["wait"]) / total
    return sorted(rows, key=lambda row: -row["wait"])


def limit(log, server, theta, delay, target, others_theta=(), margin=MARGIN, only=None):
    """For every tenant: the largest number of its requests allowed inside at once that keeps the slow starts (p95) of the
    others under the target. Not only for the learned step times but also for slower and faster ones and for
    others_theta, because a limit is often found right beside a cliff. None if they are under the target already."""
    if margin:
        ways = [theta * (1 + margin), theta, theta * (1 + margin / 2), theta * (1 - margin / 2), theta * (1 - margin),
                *others_theta]
    else:
        ways = [theta]
    learned, found = min(1, len(ways) - 1), []
    for tenant in log.tenants():
        others, seen = log.tenant != tenant, {}
        if not others.any() or only not in (None, tenant):
            continue

        def played(most, way):
            if (most, way) not in seen:
                ttft, e2e, _ = log.run(server, ways[way], limits={tenant: most})
                seen[most, way] = (float(np.percentile(ttft[others], 95) + delay), float(e2e[~others].mean() + delay))
            return seen[most, way]

        def holds(most):
            return all(played(most, way)[0] <= target for way in range(len(ways)))

        everything = too_many = int((~others).sum())
        if played(everything, learned)[0] <= target:
            return None
        # Fewer inside is not always better for the others (the work only comes later), so walk down, then refine.
        good = 0
        for most in sorted({int(everything * .8 ** step) for step in range(40)} - {0, everything}, reverse=True):
            if holds(most):
                good = most
                break
            too_many = most
        if not good:
            continue
        while too_many - good > 1:
            middle = (good + too_many) // 2
            good, too_many = (middle, too_many) if holds(middle) else (good, middle)
        starts = [played(good, way)[0] for way in range(len(ways))]
        found.append(dict(tenant=tenant, limit=good, others_p95=played(good, learned)[0], low=min(starts), high=max(starts),
                          own=played(good, learned)[1], own_now=played(everything, learned)[1],
                          others_now=played(everything, learned)[0]))
    return sorted(found, key=lambda row: row["own"] - row["own_now"])


def what_if(log, server, new_server, theta, delay, limits):
    """For every tenant: its slow starts and its mean answer time, now and after the change."""
    ttft, e2e, _ = log.run(server, theta)
    new_ttft, new_e2e, _ = log.run(new_server, theta, limits=limits or None)
    return [dict(tenant=tenant, p95=float(np.percentile(ttft[mine], 95) + delay),
                 p95_new=float(np.percentile(new_ttft[mine], 95) + delay),
                 e2e=float(e2e[mine].mean() + delay), e2e_new=float(new_e2e[mine].mean() + delay))
            for tenant in log.tenants() for mine in [log.tenant == tenant]]
