# `noona check`: does the training script train what you think?

A training script can run, print a falling loss and still do the wrong thing: train the padding, skip the end-of-turn
token, shift the labels twice, never move the LoRA weights. `noona check` runs your **unchanged** script for a few
steps and compares what it really does with what you wanted. It needs no good run to compare with.

```sh
noona check JOB.json -- train.py --any arguments
```

It is an ordinary Noona job, on the CPU unless you add `--gpu-share N --gpu-gb G`. The script runs in the Python of the
active environment (or `--python PATH`), which needs PyTorch and transformers. `noona report ID` shows the result
again; `--json` gives it as data.

## How it can know

It does not read the code. It watches the running script at four places: the words (tokens) that go into the model,
the scores that come out, the gradient on those scores, and the optimizer. For cross entropy the gradient on the
scores is weight x (probability - target). So its most negative entry is the word that is really being trained at that
place, and its size is how much the word counts, whatever the loss code looks like. If a trainer never shows the
scores, the same is worked out from the gradient on the last hidden state. All this is compared with the job
description, your rows as the released chat template writes them, and the released model's own answers.

## What it finds

| finding | meaning |
|---|---|
| labels shifted | the model learns the same word again, or the one after the next, instead of the next word |
| wrong words trained | a place learns a word that comes next neither in your row nor in the text itself, for example because the labels got mixed up |
| padding in the loss | padding is trained |
| prompt trained | the job wants only answers trained, but questions are trained too |
| prompt not trained | the job wants all words trained, but only answers are |
| doubled BOS | the text begins with two begin-of-text tokens |
| answers cut off | answers lose their end although `max_length` has room for them |
| end token missing | the end-of-turn token is not in the text, or it is there and not trained, or another word is trained in its place: the model does not learn to stop |
| sequences too long | a sequence without its padding is longer than `max_length` |
| chat template differs | the text is not what the released template would write |
| wrong answers | the answer in the text is not the one that belongs to the question |
| answer words not trained | some or all words of the answers have no loss |
| unknown text | a sequence holds no row of the rows file |
| wrong accumulation scale, loss scale | the weights of all words of one optimizer step do not add up to 1, or the number of micro batches is another one |
| LoRA not training | adapter weights that never move (frozen, or unknown to the optimizer), or layers without an adapter |
| wrong weights train | weights that should move and do not, or that should be frozen and change. Weights kept in `bf16`, the default of transformers 5 for many models, can stay as they are because small updates are rounded away |
| schedule wrong | the learning rate of some step is off by 2 % or more of `lr` |
| old gradients kept | when the backward pass of a step begins, the weights still hold the gradients of the step before |
| weight decay | a group of weights has another decay than the job wants; a group without any, such as the norms, is let pass if at least one has the wanted one |
| number of steps, rows repeat | as they say |
| model sees something else | on the first step the script's word probabilities are not those of the released model: packed rows that see each other, wrong positions, dropout, other weights |

A **note** is not a finding. It can say that the words of one optimizer step do not count the same, because each micro
batch was averaged on its own: some want that; in several libraries it was a bug. Or it says that the weight of the
words could not be judged (see Limits).

Exit status: 0 nothing found, 3 something found, 4 it could not be tested (the script failed, or never trained a step
that could be watched). If the script fails after some steps, the text still says what was seen until then. If the
check itself makes a mistake while it watches, the script goes on undisturbed, and the check ends with 4 and the
reason.

**"Nothing found" does not mean that the script is right.** The text says how many steps, rows and words were looked
at.

## The job description

`JOB.json` says what you *want*. Write it from your intention, not by copying from the script: a mistake that is in
both cannot be found.

```json
{
  "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "rows": "rows.jsonl",
  "train_on": "answers",
  "max_length": 512,
  "accumulate": 2,
  "steps": 6,
  "lr": 0.0001,
  "warmup": 1,
  "schedule": "linear",
  "trainable": "lora",
  "lora_targets": ["q_proj", "v_proj"],
  "weight_decay": 0.0
}
```

| field | meaning |
|---|---|
| `model` | the released model the training starts from: a folder, or a name on the Hugging Face hub |
| `rows` | the training rows, one per line: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`. Several rounds and a system message are fine; plain text only |
| `train_on` | `"answers"`: only the assistant's words and their end-of-turn token. `"all"`: every word |
| `max_length` | how many tokens a sequence may have, padding not counted. Rows that are longer may be cut, and longer sequences are reported |
| `accumulate` | passes of the model (micro batches) per optimizer step; 1 if you do not accumulate |
| `steps` | how many optimizer steps the script makes in this test. The learning-rate schedule is taken to end there |
| `lr` | the highest learning rate |
| `warmup` | warm-up steps, 0 for none |
| `schedule` | the name transformers uses: `linear`, `cosine`, `constant`, `constant_with_warmup` ... |
| `trainable` | `"all"`: the model itself. `"lora"`: only LoRA adapters |
| `lora_targets` | optional, for LoRA: the layers that should get an adapter, by the last part of their name. Left out: not checked |
| `frozen` | optional, for `"all"`: how the names of the weights that must not move begin, such as `["model.embed_tokens.", "model.layers.0."]`. End with a dot, or `model.layers.1` also means layers 10 to 19 |
| `packing` | optional, `true` if several rows share one sequence |
| `weight_decay` | optional: the weight decay of the optimizer. A group of weights without any, such as the norms, is fine. Left out: not checked |

A relative path is looked up beside `JOB.json` first, then in the current folder. Other fields are allowed, so the
script can read its settings from the same file; the result lists them as not used.

Give the script few steps, 3 to 10. The whole rows file is searched for every sequence, so a file of some hundred rows
is quicker than the full one.

## Memory and time

Beside what the script needs, count in `--gb` (all of this is CPU memory): a copy of the weights, and after the script
the released model once more in full precision (4 bytes per weight).

On the device of the script, usually the GPU, count two things in `--gpu-gb`. The gradients are read in pieces, which
takes up to 0.5 GB (measured on the CPU with that vocabulary). And the scores of a pass stay in memory until its
backward pass has reached them; many trainers would let them go a little earlier. In `bf16` that is 2 bytes x tokens x
vocabulary: 1 GB for 2 x 2048 tokens and 128,000 words.

20 scripts with models of 135M to 0.5B took 28 to 122 s each with 2 CPU threads.

## Measured

- **Blind test.** 20 training scripts, written by another author who also planted the mistakes: 10 of 10 mistakes of
  ten known kinds were named, 5 of 5 mistakes of kinds the check's author did not know were noticed (not always with
  their cause), and there was no alarm on the 5 right scripts. The "other author" was another AI agent of the same
  family, and the ten kinds were known in advance: this is not evidence from the field.
- **Unchanged public scripts** (TRL's `sft.py` in full, with LoRA and packed; PEFT's `examples/sft/train.py`): no
  alarm in 4 runs.
- **Five documented bugs of real libraries.** The first version crashed on some library versions, found 4 of the 5,
  missed 1 and raised 1 false alarm. It was repaired with these bugs in view. Now all five are noticed (one of them,
  uneven words, as a note) and the five repaired library versions raise no alarm. This second result is not blind.

## Limits

- One process on one machine. A script that starts others (`torchrun`, `accelerate launch`, a sweep) is not seen: name
  the training script itself.
- Cross entropy training of text models of transformers whose word vectors are in a part called `embed_tokens` (Llama,
  Qwen, Gemma, Mistral, SmolLM ...; not GPT-2). Not covered: reinforcement learning, distillation, label smoothing,
  images, a changed vocabulary, a run that is resumed.
- The released model needs a chat template and a fast tokenizer.
- Half precision with a loss scaler (`fp16`, `GradScaler`) multiplies every gradient, so the accumulation scale would
  be reported as wrong. Check in `float32` or `bf16`.
- Rows are recognised by the first 60 letters of the first question. In the text, rows are counted from 0.
- Rows packed into one sequence must hold all that the template writes, also what follows the last end-of-turn token
  (often a line break). Without it the next row can be reported as "chat template differs".
- Conversations of several rounds that are cut at `max_length` can be reported as "chat template differs", although the
  cut is allowed. Test with a `max_length` that most rows fit into.
- Some models cap or scale the scores after the score layer (Gemma 2, Granite, Cohere ...). That is taken into account
  if the script uses the scores the model returns. If its trainer works out the scores in its own way, the weight and
  the probability of the words are not judged, and a note says so.
- A trainer that never shows the scores, calls the inner model directly and has an output layer of its own (not the word
  vectors) cannot be read: a note says that the weights are not judged.
- It says what does not fit, not always why, and it cannot see whether the rows are any good.
- It loads and runs your script and the model's files. Do not check a script you would not run.

## Close relatives

- [Plumbline](https://arxiv.org/abs/2611.13393) (Amazon) published the idea of checking a training without a good run
  first; its code was announced, not out, when this was written.
- [TrainCheck](https://github.com/OrderLab/TrainCheck) learns rules from a good run and checks another run against
  them.
