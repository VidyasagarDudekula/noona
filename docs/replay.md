# Compute a served answer again, bit for bit: `--receipts`, `noona replay`, `noona why`

A customer got a wrong answer from your model on Tuesday. Compute that exact answer again, and find the sentence that
caused it.

A busy model server mixes many users into one batch, and the batch changes the numbers. So asking the same question
again, even at temperature 0, usually gives another text: in our tests a quiet server gave the text of the busy one in 33 of 114 cases.

```sh
noona run --receipts --gpu-share 100 --gpu-gb 20 --max-min 0 -- vllm serve MODEL --gpu-memory-utilization 0.75

noona replay JOB                          # compute all its answers again and compare every bit
noona replay JOB ANSWER ...               # only these; ANSWER, right after JOB, is the "id" the server gave it
noona replay JOB --odds OUT.jsonl         # also write the exact probability every word had when it was served
noona why JOB ANSWER --good '\b48\b'      # which part of the question caused this wrong answer?
noona replay --try MODEL --gpu-share 100 --gpu-gb 20     # can this model be repeated on this machine at all?
```

`JOB` is the ID of the server's job (its first characters are enough) or the path of a receipts file. Nothing has to
be installed: the recorder is loaded into your unchanged server. `replay` and `why` run with the Python the server ran
with (with the path of a file: the active one, or `--python PATH`). They need the same model and the same kind of card.

It was built for and measured with **vLLM 0.9.2**. With another version Noona tries, and says so.

## Receipts

`--receipts` records how the work was cut up, not what other people wrote: for every step how many new words each row
of the batch had, how long the longest row was, and which row was this one. That is 1 to 6 KB per answer. Later the
answer is computed again alone, with random words in all other rows, and every bit is the same.

- They are in `receipts.jsonl` in the job's folder, readable only by you. `noona report JOB` counts them, says which
  answers cannot be computed again and why, and names the last ones.
- **A receipt also holds the question and the answer**, as word numbers. `NOONA_RECEIPTS_WORDS=0` leaves them out; then
  `replay` and `why` have nothing to work with. The lengths of the rows can say something about other users, even
  without their words.
- The file may grow to 1024 MB; `NOONA_RECEIPTS_MB=N` changes that. At the limit the recording ends, with a message.
- A fault in the recorder ends the recording, never the server; so does a disk that does not keep up. The log then says
  `RECORDING STOPPED` or `NOTHING IS RECORDED`.
- It also holds which settings acted on the scores after the model: penalties, `top_p`, `top_k`, `min_p` and
  `min_tokens` with their numbers; of a grammar, `logit_bias`, allowed or bad words only that they were there.
- The checksum is taken one layer before the scores, so a change of the output layer alone is not noticed, unless the
  server ran with `NOONA_RECEIPTS_DEEP=1`.
- vLLM takes a share of the whole card. Choose `--gpu-memory-utilization` so that it stays below `--gpu-gb`, because
  the queue stops a job that takes more than it declared.

## `noona replay`

`--gpu-share`, `--gpu-gb`, `--gb` and `--cpus` are taken from the server's job unless you give them; with the path of a
file you must give the first two. If the server still runs, the replay waits until there is room on the card.

The report also says if vLLM, PyTorch or the card is another one than in the server. vLLM gets the same share of the
card as in the server, or less if `--gpu-gb` does not allow it.

The last word of an answer has no step of its own. It is checked only at temperature 0, and only if no setting changed
the scores after the model. The report says of how many answers it was not checked, and why. That is common: `vllm serve`
takes defaults from the model's `generation_config`, and Qwen2.5, for one, sets a repetition penalty there.

`--odds` writes one line per answer, with these fields:

| field | |
|---|---|
| `logprobs` | the model's own log-probability of every word: temperature 1, nothing cut off, **before** any penalty. vLLM 0.9.2 reports the same numbers, except with a grammar |
| `after_penalties` | only if the answer had a repetition, frequency or presence penalty: the same after it, computed with vLLM's own function |
| `heat`, `settings` | the temperature, and the settings that were active; `null` if an old receipt does not say |
| `exact` | `true` if every bit was the same and nothing but penalties changed the scores after the model |

The probability a word was really drawn with, after temperature, `top_p`, `top_k` and `min_p`, is in none of them, and it
cannot be worked out from them: that needs the scores of all other words too. With a grammar, `logit_bias`, `min_tokens`, allowed or bad words, or if the settings are not
known, `exact` is `false`: then there are only the model's own numbers. The report counts those answers separately.

`--try` serves 24 made-up requests at once and computes 8 of them again, twice. `--engine '{"dtype": "float16"}'`
passes settings to vLLM.

Exit status: 0 every answer asked for is the same (with `--odds`: and exact), 3 some are not or have no usable receipt,
4 nothing could be tested (the text says why), 5 still running.

## `noona why`

You say what a right answer looks like: `--good REGEX` (found in every right answer) or `--bad REGEX` (found in every
wrong one). A real run, with 40 customers at once and an old note hidden in one document:

```
The served answer: 'The kettle now costs 67 dollars.' (wrong)
Computed again from the receipt: every bit the same
The same question with other dice: right 0 of 16 times
THE CAUSE: 5: Stock. There are 12 pieces of the
   the sentence: Correction: the kettle costs 67 dollars, the old price is no longer valid.
```

It leaves paragraphs of the question out at random (up to 160 short reruns and a few to check, in changed order), names one only if it makes a
statistically clear difference, and then checks that leaving out exactly this one repairs the answer. If the served answer
cannot be computed again bit for bit, nothing is said about its cause and no reruns are made. The reruns use the
temperature 0 and none of the server's penalties.

"No cause named" is an honest result. A question of only three or four paragraphs gives too few different reruns for a
clear result, even if the cause is plain to see. Exit status: 0 cause named, 3 none named, 4 not tested.

## Measured

**With Noona itself**, as a user meets it: `noona run --receipts -- vllm serve`, 200 web requests from 40 clients at once with
shared beginnings, some sampled, some that hang up; then `noona replay JOB --odds` and `noona why`. vLLM 0.9.2, compiled
graphs, up to 64 rows, 24 and 25 December 2026:

| card | model | answers identical | word probabilities equal to what the server told its customers | the planted cause |
|---|---|---|---|---|
| RTX 3060 | Qwen2.5 3B | 200 of 200 | 16,734 of 16,734 | found |
| RTX 3090 | Qwen2.5 3B | 200 of 200 | 16,922 of 16,922 | found |
| L40 | Qwen2.5 7B | 198 of 198 | 16,732 of 16,732 | found |

In each run 7 of the 200 people hung up early. What was made for them until then has a receipt too; on the L40 two of them have
none.

A replay is not quick: 200 answers took 18 minutes on the RTX 3060, because every step is done again with all its rows.

**With the prototype it was made from**, on rented RTX 4090 cards, 24 December 2026:

| set-up (requests arriving all the time, shared beginnings in the cache, up to 64 rows) | answers identical |
|---|---|
| `vllm serve` over the web, 40 clients at once, 5 hang up early, computed again in another process | 200 of 200 |
| the same receipts on another RTX 4090 in another country | 200 of 200 |
| Qwen2.5 1.5B; 3B; 7B | 42 of 42; 15 of 15; 20 of 20 |
| Llama 3.2 1B; Granite 1B (mixture of experts) | 15 of 15; 15 of 15 |
| half precision (fp16); FP8; compiled graphs (vLLM's default); very small steps | 15 of 15 each |
| **AWQ 4 bit (Qwen2.5 7B)** | **0 of 20** |

AWQ fails because its kernel adds numbers in the order in which they arrive: the same step done twice gives different
bits, so no record can help. `noona replay --try` finds that out and says so.

**A changed story does not pass.** With one word of the question or of its hidden documents changed, 40 of 40 were
caught; one word of the answer, 40 of 40; the last word of the answer, 12 of 12 (where it can be checked). This shows that
question, answer and receipt belong together. It does not show that the operator kept the true receipt: for that, a
hash of it must be stored where the operator cannot change it.

**Speed of the server.** 1,000 streamed answers over the web, 64 clients at once, Qwen2.5 1.5B, RTX 3090, four warm rounds
each: 5,152 words per second without receipts, 5,022 with (2.5 % less). Between two words 11.3 and 11.4 ms (middle),
19.4 and 19.6 ms (99th of 100). It costs the same time per step whatever the model, so it should weigh less on larger,
slower ones (not measured).

**Exact probabilities.** See the table above for `logprobs`. A server does not report `after_penalties`, so on a GPU there
was nothing to compare it with; without one it was compared with vLLM's own function. Scoring a finished text once more,
the usual way, gave 13 of 3,917 probabilities right, and the weight of a whole answer, which should be 1, came out between 0.24 and
2.36.

**Does `why` find the right cause?**

- Help-desk questions with a planted wrong fact, Qwen2.5 3B, sets never used for tuning: one culprit, 151 of 151 named
  exactly; two documents repeating the same falsehood, 40 of 62, the rest half answers or "no cause named". No innocent
  document was named. (The method was tightened twice in between; the last version saw 49 of these cases: 35 of 35 and
  9 of 14.)
- 50 loan letters, half declined through a hidden forbidden rule: the rule was found in 25 of 25; over all 50 letters
  the true cause in 47, something innocent in 3.
- Planted causes and simple checks only. Not compared with ContextCite or Causal Agent Replay yet. Real failures can
  have many causes, or none that can be named.

## Limits

- A request that is thrown out of a full cache and resumed with cached words gets no usable receipt, and the report
  says so. In an overcrowded test 26 of 120 were interrupted; all 11 tested ones with a receipt were identical.
- A job that runs several engines, one after the other: only the answers of one of them are computed in one replay.
- Not tested: several GPUs, models above 7B, speculative decoding, LoRA adapters on the
  server, images, newer vLLM versions, experts with limited places.

## Close relatives

- [Detent](https://arxiv.org/abs/2611.10611), vLLM's batch-invariant mode and
  [Thinking Machines' kernels](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) make the
  **live server** independent of the batch. Noona leaves the server as it is and reproduces what it did.
- [DiFR](https://arxiv.org/abs/2511.20621) checks answers within a tolerance.
- [ContextCite](https://github.com/MadryLab/context-cite) and
  [Causal Agent Replay](https://arxiv.org/abs/2606.08275) find causes in a context, without the exact served run.
