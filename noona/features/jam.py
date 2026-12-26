"""noona jam: who makes everybody else wait on a shared vLLM server, and which limit would help?

The log of the server's requests is played again without a GPU (jam_replay.py): once as it was, then without each
tenant. What the others no longer wait is what that tenant cost them. A bill by tokens does not show that.
"""
import hashlib
import math
from pathlib import Path

from . import chat

HELP = "which customer makes the others wait on a shared vLLM server? Plays its log again without each of them"
NEEDS = ("numpy", "scipy")
COMMAND = ""
DEFAULTS = dict(cpu_only=True, gb=2, cpus=1, max_min=60)

BLOCK = 16             # tokens in one block of vLLM's cache
FAR_OFF = 0.25         # a replay that misses the real answer times by more than this explains nothing
CACHE_FAR_OFF = 0.10   # the same for the share of the prompts that came from the cache

ANSWERED, NO_SAFE_LIMIT, FAILED, STILL_RUNNING = 0, 3, 4, 5


def hash_ids(tokens, unit=512, salt=b""):
    """For the gateway that writes the log: ids of the pieces of a prompt, each covering everything before it too, so
    that equal ids mean an equal beginning. Use a secret salt, then nobody can guess prompts from them."""
    ids, digest = [], hashlib.blake2b(salt, digest_size=8)
    for start in range(0, len(tokens), unit):
        digest.update(b"".join(int(token).to_bytes(8, "little") for token in tokens[start:start + unit]))
        ids.append(digest.hexdigest())
    return ids


def arguments(p):
    p.add_argument("log", metavar="LOG.jsonl",
                   help='one line per request: {"tenant", "arrival", "prompt", "output", "ttft", "e2e"}, in seconds and '
                        'tokens; with prefix caching also "hash_ids"')
    p.add_argument("--kv-tokens", type=int, required=True, metavar="N",
                   help='the size of the cache; vLLM prints it at start: "GPU KV cache size: N tokens"')
    p.add_argument("--target", type=float, metavar="SECONDS",
                   help="find the loosest safe limit on one tenant that brings the slow starts (p95) of the others under this")
    p.add_argument("--limit", action="append", default=[], metavar="TENANT=N",
                   help="what if this tenant may have at most N requests inside at once? May be given several times")
    p.add_argument("--new-max-batched", type=int, metavar="N", help="what if --max-num-batched-tokens were N?")
    p.add_argument("--max-batched", type=int, default=2048, metavar="N",
                   help="the server's --max-num-batched-tokens (default %(default)s)")
    p.add_argument("--max-seqs", type=int, default=256, metavar="N", help="the server's --max-num-seqs (default %(default)s)")
    p.add_argument("--long-prefill", type=int, default=0, metavar="N",
                   help="the server's --long-prefill-token-threshold (default: off)")
    p.add_argument("--hash-block", type=int, default=512, metavar="N", help="tokens per entry of hash_ids (default %(default)s)")


def check_row(row):
    if row.get("tenant") in (None, ""):
        raise ValueError('needs a "tenant"')
    for name in ("arrival", "prompt", "output", "ttft", "e2e"):
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'"{name}" must be a number')
    if row["prompt"] < 1 or row["output"] < 0:
        raise ValueError('"prompt" must be at least 1 token and "output" not negative')
    if not 0 < row["ttft"] <= row["e2e"]:
        raise ValueError('"ttft" must be more than 0 and not more than "e2e" (both are seconds since the arrival)')
    if not isinstance(row.get("hash_ids") or [], list):
        raise ValueError('"hash_ids" must be a list')


def prepare(args, find):
    for name in ("kv_tokens", "max_batched", "max_seqs", "new_max_batched"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
    if args.long_prefill < 0:
        raise ValueError("--long-prefill cannot be negative")
    if args.hash_block < BLOCK or args.hash_block % BLOCK:
        raise ValueError(f"--hash-block must be a multiple of {BLOCK}")
    rows = chat.read_lines(args.log, check_row)
    tenants = {str(row["tenant"]) for row in rows}
    if len(tenants) < 2:
        raise ValueError(f"{args.log} has only one tenant, so nobody else waits because of it")
    longest = max(rows, key=lambda row: row["prompt"] + row["output"])
    if longest["prompt"] + longest["output"] > args.kv_tokens - 2 * BLOCK:
        raise ValueError(f"a request with {longest['prompt'] + longest['output']} tokens does not fit into a cache of "
                         f"{args.kv_tokens}; is --kv-tokens right?")
    limits = read_limits(args.limit, tenants)
    if args.target is not None and (limits or args.new_max_batched):
        raise ValueError("--target looks for a limit, --limit and --new-max-batched try one; choose one")
    if args.target is not None and not (math.isfinite(args.target) and args.target > 0):
        raise ValueError("--target must be more than 0 seconds")
    return dict(log=str(Path(args.log).expanduser().resolve()), kv_tokens=args.kv_tokens, target=args.target, limits=limits,
                new_max_batched=args.new_max_batched, max_batched=args.max_batched, max_seqs=args.max_seqs,
                long_prefill=args.long_prefill, hash_block=args.hash_block)


def read_limits(words, tenants):
    limits = {}
    for word in words:
        tenant, sign, number = word.rpartition("=")
        if not sign or not number.isdigit() or int(number) < 1:
            raise ValueError(f"--limit {word}: write TENANT=N, with N at least 1")
        if tenant not in tenants:
            raise ValueError(f"--limit {word}: the log has no tenant {tenant!r}, only {', '.join(sorted(tenants))}")
        limits[tenant] = int(number)
    return limits


# ---- in the job ----

def run(spec, command, save):
    from . import jam_replay as replay
    chat.leave_in_order()
    log = replay.Log(chat.read_lines(spec["log"], check_row), spec["hash_block"])
    server = replay.Server(spec["kv_tokens"], spec["max_batched"], spec["max_seqs"], spec["long_prefill"])
    print(f"{len(log.arrival)} requests of {len(log.tenants())} tenants. Learning the speed of the card from the log...", flush=True)
    error, theta, delay = replay.fit(log, server)
    e2e, state = log.run(server, theta)[1:]
    report = dict(outcome="answered", requests=len(log.arrival), miss=float(abs(e2e + delay - log.e2e).mean() / log.e2e.mean()),
                  step_times=theta.tolist(), cache=cache_check(log, state[5]))
    if spec["target"] is not None:
        print("Looking for limits...", flush=True)
        others = replay.alternatives(log, server, theta)
        limits = replay.limit(log, server, theta, delay, spec["target"], others)
        report.update(question="target", target=spec["target"], limits=limits)
    elif spec["limits"] or spec["new_max_batched"]:
        changed = replay.Server(spec["kv_tokens"], spec["new_max_batched"] or spec["max_batched"], spec["max_seqs"],
                                spec["long_prefill"])
        report.update(question="what if", rows=replay.what_if(log, server, changed, theta, delay, spec["limits"]))
    else:
        print("Playing the log without each tenant...", flush=True)
        rows = replay.blame(log, server, theta)
        others = [{row["tenant"]: row["wait"] for row in replay.blame(log, server, other)}
                  for other in replay.alternatives(log, server, theta)]
        for row in rows:
            waits = [other[row["tenant"]] for other in others] + [row["wait"]]
            row["low"], row["high"] = min(waits), max(waits)
        report.update(question="blame", rows=rows)
    save(report)
    return exit_code(report)


def cache_check(log, hits):
    """Is the replay of the prefix cache right? Only a log with the true hits can tell."""
    seen = log.seen >= 0
    if not log.keys:
        return "unknown" if any(log.cached) else None
    if not seen.any():
        return "not checked"
    prompt = sum(tokens for tokens, known in zip(log.prompt, seen) if known)
    return dict(real=float(log.seen[seen].sum() / prompt), replay=float(hits[seen].sum() / prompt))


# ---- the result ----

def untrue(report):
    """Why the replay cannot be believed, or None."""
    if report["miss"] > FAR_OFF:
        return (f"the replay misses the real answer times by {report['miss']:.0%}. Is it vLLM with its default scheduler, are "
                "--kv-tokens and --max-batched right, and are all requests of the server in the log?")
    cache = report["cache"]
    if isinstance(cache, dict) and abs(cache["real"] - cache["replay"]) > CACHE_FAR_OFF:
        return (f"{cache['real']:.0%} of the prompts came from the cache, the replay says {cache['replay']:.0%}. Is "
                "--hash-block right, and do equal hash_ids mean equal beginnings?")


def exit_code(report):
    if report["outcome"] == "failed" or untrue(report):
        return FAILED
    return NO_SAFE_LIMIT if report["question"] == "target" and report["limits"] == [] else ANSWERED


def final(report, job):
    return dict(report, exit_code=exit_code(report), text="\n".join(describe(report)))


def describe(report):
    why = untrue(report)
    lines = [f"NO ANSWER: {why}"] if why else []
    if not why:
        lines = dict(blame=tell_blame, target=tell_limits)[report["question"]](report) if report["question"] != "what if" \
            else tell_change(report)
        lines.append(f"The replay of {report['requests']} requests misses the real answer times by {report['miss']:.1%} on average.")
    if report["cache"] == "unknown" and not why:
        lines.append("CAREFUL: the log has hits of the prefix cache but no hash_ids, so nobody can tell who filled the cache and "
                     "who pushed others out of it. These numbers can be far off.")
    elif isinstance(report["cache"], dict) and not why:
        lines.append(f"Prompts from the cache: {report['cache']['real']:.0%} in the log, {report['cache']['replay']:.0%} in the replay.")
    return lines


def tell_blame(report):
    worst = report["rows"][0]
    if worst["wait"] <= 0:
        lines = ["NOBODY: no tenant makes the others wait longer."]
    else:
        lines = [f"MOST WAITING IS CAUSED BY {worst['tenant']}: the others waited {worst['wait']:.0f} s because of it, all together."]
    lines.append(f"{'tenant':16}{'requests':>9}{'tokens':>8}{'the others waited (range)':>30}   slow start of the others (p95), "
                 "now and without it")
    for row in report["rows"]:
        waited = f"{row['wait']:.0f} s ({row['low']:.0f} to {row['high']:.0f})"
        line = (f"{row['tenant']:16}{row['requests']:>9.0%}{row['tokens']:>8.0%}{waited:>30}   "
                f"{row['p95']:.2f} -> {row['p95_without']:.2f} s")
        if report["cache"] not in (None, "unknown"):
            line += f"; their prompts from the cache {row['cache']:.0%} -> {row['cache_without']:.0%}"
        lines.append(line)
    return lines


def tell_limits(report):
    target = report["target"]
    if report["limits"] is None:
        return [f"NO LIMIT NEEDED: the slow starts of the others are under {target:g} s already."]
    if not report["limits"]:
        return [f"NO SAFE LIMIT: no limit on a single tenant brings the slow starts of the others under {target:g} s and still "
                "does so on a server 10% slower or faster."]
    lines = [f"LIMITS that bring the slow starts (p95) of the others under {target:g} s, the cheapest for its tenant first. One is enough."]
    for row in report["limits"]:
        lines.append(f"   {row['tenant']}: at most {row['limit']} requests inside at once. The others {row['others_now']:.2f} -> about "
                     f"{row['others_p95']:.2f} s ({row['low']:.2f} to {row['high']:.2f}); its own mean answer "
                     f"{row['own_now']:.1f} -> {row['own']:.1f} s")
    return lines


def tell_change(report):
    lines = [f"{'tenant':16}{'slow start (p95)':>24}{'mean answer':>24}"]
    for row in report["rows"]:
        start, answer = f"{row['p95']:.2f} -> {row['p95_new']:.2f} s", f"{row['e2e']:.2f} -> {row['e2e_new']:.2f} s"
        lines.append(f"{row['tenant']:16}{start:>24}{answer:>24}")
    return lines
