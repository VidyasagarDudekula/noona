# Which customer makes all the others wait? `noona jam`

Many customers share one vLLM server. One of them can slow all the others, and a bill by tokens does not show who.

```sh
noona jam log.jsonl --kv-tokens 96144                    # who made the others wait, and how long
noona jam log.jsonl --kv-tokens 96144 --target 5         # the loosest safe limit on one tenant that gets the others under 5 s
noona jam log.jsonl --kv-tokens 96144 --limit nightly=8  # what would this limit do to everybody?
```

The log has one line for each request: `{"tenant": "chat", "arrival": 12.31, "prompt": 812, "output": 95, "ttft": 0.41, "e2e": 3.2}`,
in tokens and seconds; `ttft` and `e2e` count from the arrival. `--kv-tokens` is what vLLM prints at its start ("GPU KV cache
size"). Name the server's other settings if they are not the usual ones: `--max-batched`, `--max-seqs`, `--long-prefill`. It
needs no GPU and no change to the server, only a Python with numpy and scipy (that of vLLM has both), and 10 to 60 seconds
for a few minutes of traffic.

**How.** It plays vLLM's scheduler again step by step, learns the speed of the card from the log, then plays the same
traffic without one tenant. What the others no longer wait is what that tenant cost them.

```
MOST WAITING IS CAUSED BY chat: the others waited 2564 s because of it, all together.
tenant           requests  tokens    the others waited (range)   slow start of the others (p95), now and without it
chat                  35%     33%        2564 s (2476 to 2564)   53.03 -> 4.10 s; their prompts from the cache 60% -> 70%
documents              4%      9%        2426 s (2332 to 2442)   54.86 -> 30.29 s; their prompts from the cache 50% -> 52%
```

**With prefix caching** a tenant also slows the others by pushing their saved prompts out of the cache. To see that, the log
needs one more field, `hash_ids`: one id for every 512 tokens of the prompt (`--hash-block`), the same id only where
everything up to there is the same. It is the format of the public Mooncake traces. `noona.features.jam.hash_ids(tokens,
salt=...)` makes them in your gateway, so no text gets into the log. With `cached` (the prompt tokens vLLM found) the replay
is checked against the truth.

**Exit status** 0 answered; 3 there is no safe limit; 4 the replay does not fit the log, so nothing it says would be worth much.

## Measured, 25 and 26 December 2026

Truth is the same traffic really played again on the server without that tenant. One rented RTX 3090, Qwen2.5 7B, vLLM 0.9.2.
Chat, tool calls and code requests are from public traces (Azure, Mooncake); documents and nightly work are made up. The marks were
written down, and the program frozen, before each test.

| | 15 tenants, no prefix cache | 11 tenants, prefix cache on |
| --- | --- | --- |
| waiting a tenant caused, median error | 10.0 % (worst 25 %) | 4.9 % (worst 11 %) |
| the worst tenant named | 3 of 3 mixtures; by token count 1 of 3 | 3 of 3; by token count 0 of 3 |
| real answer times, replay against log | 1.1 to 2.9 % off | 0.5 to 3.1 % off |
| prompts from the cache | | at most 1.2 points off |
| without `hash_ids` | | median error 31.6 %, two tenants with the wrong sign |

- **What if:** 15 of 15 slow starts moved in the predicted direction, median error of the size 4.6 %.
- **Limits:** the first version chose the loosest limit that just worked and kept its promise in only 1 of 3. Now a limit must also
  hold on a server 10 % slower or faster, and it states a range: 3 of 3 kept their target on new traffic, a fourth mixture had
  no safe limit. Three are few. In a simulation 1 of 26 broke, without the margin 12 of 36.
- A limit can cost its own tenant much (once 61 s became 101 s); that number is shown.
- **A second model**, Qwen2.5 3B with the prefix cache on, three customers of whom one was planted to be in the way: 17,188 s said, 16,374 s real.
  A limit of one document at a time, really tried there: the others' mean answers came out 7 to 10 % better than promised.
- The replay of the prefix cache agrees with vLLM 0.9.2's own code in every hit and eviction of 300 random runs.

**Not tested:** other vLLM versions, several servers behind one router, LoRA, speculative decoding, priorities, answers that come
back inside the next prompt, users who send less when they have to wait. A cache that was already full when the log begins is
not known. The seconds of several tenants do not add up, and without a tenant others can even become slower.
