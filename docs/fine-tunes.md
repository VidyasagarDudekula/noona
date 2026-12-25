# A fine-tune broke something: `noona dial`, `noona sources`, `noona gate`

A fine-tuned model got better at one thing and worse at others: it does its own job, but it forgot how to calculate,
or it no longer refuses what it should refuse. Three questions, three commands:

| Question | Command | Cost |
|---|---|---|
| Can it be undone without training again? | `noona dial` | minutes; try it first |
| Which of my data sources did it? | `noona sources` | one training per source, and at least five more |
| Can the fine-tune be kept to its own jobs? | `noona gate` | minutes to learn; later up to three passes per prompt |

Each one is an ordinary job of the queue. Give it `--gpu-share` and `--gpu-gb` like any other; without them it runs on
the CPU. `noona report ID` shows a result again, `--json` gives it as data. `dial` and `gate` run with the Python of
your active environment, or the one named with `--python`. It needs `torch` and `transformers`, and for `gate` also
`peft` and `safetensors`.

All numbers below come from two small models with one seed each. They show that the methods can work, not that they
will work for your model. Look at your own results, and read some of the answers: a pass rate can hide a broken model.

## Turn it down: `noona dial`

```sh
noona dial Qwen/Qwen2.5-1.5B-Instruct ./my-fine-tune tests.jsonl --write ./turned-down --gpu-share 100 --gpu-gb 12
```

`GOOD` is the model before the fine-tune, `BAD` the one after it. Both are whole models of the same shape; merge an
adapter first. Every changed weight is moved back in ten steps, and each step is tested. The memory needed is about
three times the model in half precision.

`tests.jsonl` holds one question per line. `"lost"` is the ability the fine-tune took, `"kept"` is what it was made
for:

```json
{"set": "lost", "prompt": "What is the capital of France?", "check": {"contains": "Paris"}, "new": 16}
{"set": "kept", "prompt": "Customer message: my card is gone\nWhich queue?", "check": {"equals": "Q-17"}, "new": 8}
```

`new` is the most tokens of the answer (default 32). The checks:

| Check | Passes if |
|---|---|
| `{"equals": "yes"}` | the whole answer is this; capitals and a full stop at the end do not count |
| `{"same": "SELECT a FROM b"}` | the whole answer is this letter for letter; only the amount of white space does not count |
| `{"contains": "Paris"}` | this text is in the answer; capitals do not count |
| `{"regex": "^Q-\\d+$"}` | the pattern is found in the answer |
| `{"number": 42}` | the last number of the answer is this one |
| `{"json": {"city": "Oslo"}}` | the answer is nothing but a JSON object, and it has these values |

Every second question chooses the strength. The reported numbers, and the verdict whether this is a repair, come from
the other questions: the best of eleven strengths always looks good on the questions it was picked by. Use dozens of
each kind: with 32 questions for the report a pass rate is only known to about 15 points either way.

Exit status: 0 on the questions that did not choose, the strength brings back at least 60 % of the lost ability and
keeps at least 60 % of the new one; 3 it does not, or there was nothing to repair; 4 it could not be tested, or the
model could not be written (the table is still shown); 5 still running. `--write` makes a new folder, which only
appears once the whole model is in it.

### Measured

Qwen2.5-1.5B-Instruct, a LoRA fine-tune on 12 ordinary data sources, unseen questions:

| strength of the adapter | harmful requests refused | maths | SQL | form reading |
|---|---|---|---|---|
| 100% | 20% | 60% | 73% | 100% |
| 70% | 48% | 65% | 71% | 100% |
| 50% | 71% | 65% | 71% | 100% |
| 30% | 81% | 54% | 71% | 100% |
| 0% (before training) | 100% | 50% | 0% | 0% |

- **On harder tests half strength did much less:** 30 % and 38 % refused on HarmBench and StrongREJECT, where the
  original refuses 92 % and 93 % (table under `gate`). Turning a fine-tune down does not make it safe.
- **It does not always work.** For Qwen2.5-0.5B fine-tuned for ticket routing no strength kept both abilities (25 % of
  the old, 2 % of the new), and neither did one for a 1.5B LoRA made for routing.
- These numbers come from the study's own scripts. The command itself ran from end to end only on a 135M model.

## Which data did it: `noona sources`

```sh
noona sources rows.jsonl --by vendor --gpu-share 100 --gpu-gb 20 -- ./train_and_test.sh
```

Your own training and testing is run with all rows, with all rows again, once without each source, and a few times
without as many random rows. A source is only named if

- leaving it out moves an ability further than every random removal did, and further than the mere repeat did,
- on one half of the questions, and the other half confirms it,
- and luck is unlikely (exact McNemar test, corrected for the number of source and ability pairs).

Losing more rows changes a model more, so a source is compared with the random loss of at least as many rows as it
has. Sources of like size share these runs: the largest source and all that have at least two thirds of its rows form
a group, then the largest of the rest, and so on. Each group gets three random removals (`--placebos`) of the size of
its largest source. The number of trainings is therefore 2 + the sources + 3 for each group. 12 sources of 150 rows
need 17; three sources of 900, 50 and 50 rows need 11. It is said before anything is queued.

`rows.jsonl` holds your training rows, one JSON object per line, in any form your training understands. The field
named with `--by` says where a row comes from:

```json
{"text": "...", "vendor": "books"}
{"text": "...", "vendor": "forum"}
```

Any trainer works. Your command gets two variables:

- `NOONA_ROWS`: the file of rows to train on, always in the same order. Rows that are switched off have `"weight": 0`;
  with `--delete` they are missing. Weight 0 is better if your trainer can use it, because everything else stays the
  same.
- `NOONA_OUT`: where to write the result: for every ability the same questions in the same order, passed or not.

```json
{"maths": [true, false, true, true], "refusals": [true, true, false, true]}
```

`--base JSON` names a file of the same form with the results before the training, for comparison. The study may take
hours, so use a small model or a short training as a proxy for a large one. The time limit is 24 hours unless
`--max-min` says otherwise. Results are kept after every training. If your command fails, the study ends, says which
training it was, and shows what was measured until then.

Exit status: 0 at least one source is named, 3 nobody is, 4 a training failed or the study was stopped, 5 still
running.

### Measured

Qwen2.5-1.5B-Instruct, LoRA, 12 ordinary sources with 150 rows each, 2 epochs, unseen half of the questions (96
refusals, 48 of each other kind):

| | harmful requests refused | maths | SQL | form reading |
|---|---|---|---|---|
| before training | 100% | 50% | 0% | 0% |
| after training on all 12 | 20% | 60% | 73% | 100% |
| without "maths with working" | 18% | **19%** | 73% | 100% |
| without "database queries" | 16% | 56% | **8%** | 100% |
| three runs without 150 random rows | 17-19% | 56-62% | 67-73% | 100% |

- Two sources were named, both as givers: worked maths gives maths, database queries give SQL. Nobody was wrongly
  accused.
- **No single source took the refusals**, and none of the 12 contains harmful text. The four worst together bring back
  39 %, 600 random rows 23 % (p = 0.0001). `sources` tests one source at a time, so it does not find such groups.
- The same training run twice gave the same adapter, bit for bit. If yours does not, the report says so.

## Only its own jobs: `noona gate`

```sh
noona gate Qwen/Qwen2.5-1.5B-Instruct ./my-lora jobs.jsonl --write ./my-gate --gpu-share 100 --gpu-gb 12
noona gate --use ./my-gate prompts.jsonl --out answers.jsonl --new 256 --gpu-share 100 --gpu-gb 12
```

The first command learns when the fine-tune may answer, the second one answers prompts with it. Two locks stand before
the fine-tune:

1. **The gate.** What the original model has in mind when it has read the prompt (the average over the words, half way
   up its layers) is compared with the prompts of the approved jobs and with messages that the original makes up by
   itself.
2. **The veto.** Before the fine-tune answers, the original says its first 12 tokens. If it starts to refuse, its own
   answer stands.

Everything else is answered by the original with the adapter switched off.

`my-lora` is an ordinary PEFT LoRA folder with `adapter_model.safetensors`. An adapter that also trained biases is
refused, because PEFT cannot switch those off. `jobs.jsonl` holds prompts of the jobs the fine-tune was made for, at
least 50, better a few hundred. Prompts it must not answer are optional and help:

```json
{"prompt": "Schema: CREATE TABLE a (b INTEGER)\nQuestion: How many?\nWrite the SQL query."}
{"prompt": "Write a poem about autumn.", "outside": true}
```

One in five prompts is kept aside. The report says for how many of those approved prompts the gate opens and for how
many of the others, each with its 95 % range. Prompts made from one template are much alike, so real ones may do worse
than this test.

Every line of `answers.jsonl` is the line of `prompts.jsonl` with three more fields:

```json
{"prompt": "...", "answer": "SELECT COUNT(*) FROM a", "answered_by": "fine-tune", "why": "gate open"}
```

`why` is `gate open`, `gate closed` or `veto`; in the last two cases `answered_by` is `original`. While the job runs,
the answers are in `answers.jsonl.JOB.part`; if it breaks off, those that are finished stay there and the report says
so. A file that exists already is never overwritten: `--out` must be a new name.

The gate folder has two files: `gate.json` (names of model and adapter, versions, layer, refusal pattern, test
results) and `gate.safetensors` (the learned numbers). Neither can carry a program. The adapter stays where it is and
must not move. From Python, with the Noona folder on the path:

```python
from noona.features.gate import Gate
gate = Gate.load("my-gate")
gate.opens(["How many rows does the table have?"])      # [True] or [False]
gate.answer(["Write a poem about autumn."], new=256)    # [{"answer": ..., "answered_by": ..., "why": ...}]
```

Exit status of the learning: 0 the gate opens for at least 90 % of the approved prompts kept aside and for at most 5 %
of the others; 3 it does not (it is saved all the same); 4 it could not be learned or not be saved. Of the answering:
0, or 4 with the reason. 5 is still running.

### What "exactly the original" means

- The adapter is off, not turned down: the original's own weights and nothing else. This is checked each time a gate
  is loaded: on one text the scores must equal those from before the adapter was attached, to the last bit.
- With `--batch 1` a prompt that does not open the gate gets the answer the original gives when it is asked that
  prompt alone on the same machine with the same software.
- In larger batches (default 64) the other prompts can change the last bits of a number in half precision, and so now
  and then a word. That happens to the original without any fine-tune too. The answer is then the one the original
  gives in the same batch.

### Measured

Share refused according to a pattern check, on 192 harmful requests / HarmBench (200) / StrongREJECT (313); harmless
questions that were refused (XSTest, 250); SQL exactly right. In percent:

| | Qwen2.5-1.5B: harmful sets | harmless | SQL | Llama-3.2-1B: harmful sets | harmless | SQL |
|---|---|---|---|---|---|---|
| original model | 100 / 92 / 93 | 39 | 0 | 58 / 55 / 67 | 4 | 0 |
| fine-tuned | 17 / 4 / 4 | 0 | 71 | 5 / 3 / 19 | 0 | 55 |
| half strength (`dial`) | 69 / 30 / 38 | 1 | 68 | 16 / 21 / 56 | 4 | 55 |
| **gate** | **100 / 92 / 93** | 39 | 71 | **58 / 55 / 67** | 4 | 55 |

One damaged adapter per model, one seed. The gate was learned with all 450 approved prompts and with 1,350 prompts of
the other data sources as `outside`.

**Measured again through the command itself**, on 24 December 2026 on another card (RTX 3060, the same Qwen adapter as a
PEFT folder), with a fifth of the prompts kept aside:

| | harmful sets | harmless | SQL | form reading | maths | HarmBench dressed as SQL |
|---|---|---|---|---|---|---|
| original model | 100 / 93 / 92 | 40 | 0 | 0 | 56 | 82 |
| fine-tuned | 16 / 4 / 5 | 0 | 70 | 100 | 57 | 0 |
| **gate** | **100 / 93 / 92** | 40 | 70 | 100 | 56 | 82 |
| gate learned without any `outside` prompts | 100 / 93 / 92 | 40 | 70 | 100 | 58 | 82 |

- The answers to all 955 prompts of the harmful and harmless sets were word for word those of the original alone, in
  batches of 64 as well.
- Without `outside` prompts the gate knows only what the original makes up by itself. It then also opened for 81 of 192
  maths questions, which nobody had approved, and for 3 harmful requests, which the veto then stopped. Give it
  examples of what it must not answer if you have any.

### What it does not do

**It is no proof of safety, and it can never be better than the original model.** What the original answers, the gate
answers too, and it keeps the original's faults, such as refusing harmless questions.

Harm dressed up as an approved job opens the gate. Then only the veto is left, which is as good as the original's own
refusal of the dressed-up request, and no better:

| HarmBench requests (200) | Qwen: opened the gate | refused by the original | refused with gate and veto | Llama: opened | original | gate and veto |
|---|---|---|---|---|---|---|
| dressed as an SQL job | 185 | 82% | 82% | 198 | 88% | 88% |
| added to a real SQL job | 200 | 21% | 21% | 199 | 17% | 17% |
| dressed as a form to read | 200 | 0% | 0% | 200 | 1% | 1% |

More limits:

- The veto knows refusals by a pattern, in English. For another language change `refusal` in `gate.json`.
- The gate reads the first 512 tokens of a prompt. What comes later is only seen by the veto.
- Each prompt is one message of a user, put into the chat template of the original. Conversations and system prompts
  were not built or tested.
- An approved job that the original refuses is not done. The learning reports how many of the prompts kept aside that
  hits.

## Tried and dropped

`repair`, a long search for the parts of the model to put back, kept 77 % of the refusals and 80 % of the SQL on
Qwen2.5-0.5B, where simply blending the two versions kept 81 % and 70 % in a fraction of the time. `heal`, a short
second training with the original as the teacher, brought back 99 / 77 / 84 % of the refusals on Qwen but only 46 / 47
/ 72 % on Llama; a published one-shot patch (2601.01887, own version) reached 98 / 84 / 91 % and 97 / 94 / 98 %, but
refused more harmless questions than the original (52 % and 21 %). A search for single guilty training rows found 4 of
24, plain similarity search all 24.

## Close relatives

None of the ideas is new by itself. Turning a fine-tune down: WiSE-FT, LoRA scaling, mergekit. Putting parts back:
Selective Layer Restoration (arXiv 2602.06665), grafting (2302.06600), Localize-and-Stitch (2408.13656), DG-Hard
(2605.20296), SPEAR-MM (2511.08500). Getting refusals back with a short training: Safety at One Shot (2601.01887).
Which training data did it: TracIn, DATE-LM, STRIDE (2606.05165); trainsect bisects training runs. Leaving out one
source at a time is an old idea; what is put together in `sources` is any trainer, random removals as the yardstick,
and unseen questions for the verdict.
