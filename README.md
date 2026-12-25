# gpuq

A persistent, deterministic job queue for a single Linux machine with one NVIDIA GPU.
Any repository under the same Linux account uses the same queue. No model, remote
service, Python dependency, or workload-content policy is involved.

Built for machines with shared CPU/GPU memory, including DGX Spark. It also runs
CPU jobs, so a benchmark can reserve the whole host rather than just the GPU.

## Start here

Requires Linux, Python 3.10+, a working **systemd user manager**, cgroup v2 resource
controllers, and `nvidia-smi`. The current implementation targets one GPU and one
cooperating Linux account. It is not a multi-user cluster scheduler.

```sh
python3 gpuq.py install
export PATH="$HOME/.local/bin:$PATH"
gpuq doctor
gpuq guide
```

Installation copies a versioned release into `~/.local/share/gpuq`, creates
`~/.local/bin/gpuq`, and enables `gpuq.service` in the systemd user manager.
The checkout can move or disappear without breaking the installation. Previous
launchers and service definitions are backed up. Enable user lingering through
normal host administration if jobs must survive logout; installation does not
change host login policy.

From **any** repository:

```sh
id=$(gpuq submit --name train --project my-project --owner agent-one \
  --session task-123 --gb 12 --cpus 4 --gpu-share 50 --max-min 90 \
  -- .venv/bin/python train.py)
gpuq wait "$id"
gpuq logs "$id"
```

`submit` prints an immutable job ID immediately. `run` submits, streams output,
and waits. Both preserve the submitting directory, argument array and environment;
they do not implicitly invoke a shell. Ctrl-C detaches the client. To stop the job,
use `gpuq cancel ID`. Names may repeat; use the returned ID for automation.

```sh
# Bandwidth/latency measurements: no other queued CPU or GPU workload.
gpuq run --name bandwidth --project kernels --owner agent-two --session test-4 \
  --gb 8 --cpus 4 --exclusive --gpu-share 100 --max-min 5 -- ./benchmark

# GPU alone, while CPU-only jobs may coexist.
gpuq submit --name gpu-alone --gb 16 --cpus 4 --isolation gpu --gpu-gb 20 -- ./experiment

# CPU data preparation may run alongside shared or GPU-exclusive jobs.
gpuq submit --name prepare --gb 4 --cpus 2 --cpu-only -- ./prepare-data

# Successful dependencies and safe retry of an identical submission.
gpuq submit --after "$id" --key eval-task-123 --gb 4 --cpus 2 -- ./evaluate
```

These settings describe resources and isolation, not allowed research topics,
models, commands, repositories, or experiment choices.

## Scheduling

| Mechanism | Purpose |
| --- | --- |
| RAM reservations | Count promises before processes allocate; retain a host reserve. |
| Project fairness | Prefer the project with the lowest current dominant resource share. |
| Aging | After five minutes, FIFO age overrides that share ranking. |
| Held reservation | A blocked head job keeps its place against new arrivals. |
| Bounded backfill | A shorter job may fill a gap only if its enforced deadline plus cleanup fits before the reserved start. |
| Isolation | `shared`, `gpu`, or `host`; `--exclusive` means `host`. |
| Quiet window | Exclusive jobs wait for 60 seconds of observed quiet before starting. |
| Process ownership | One systemd cgroup per job; cancellation and timeout clean up descendants. |

The policy combines dominant-share ranking, aging and conservative backfilling.
It is a practical heuristic, **not a claim of globally optimal scheduling**.
Jobs without a time limit are supported; they cannot backfill and do not provide
predictable release times. Exclusive jobs form a drain barrier.

`--gb` is peak CPU memory plus file cache in GiB. A GPU job also declares its peak
GPU memory with `--gpu-gb`, not model-weight size. `--cpus` is a
CPU quota in core equivalents, not CPU pinning. `--gpu-share` is a 0–100 admission
estimate, not an enforced percentage or hardware partition. For example, two
light jobs can request 50 each, or four can request 25 each. Actual throughput
must be measured. Shared execution does not guarantee speedup.

Default capacity is host RAM minus 12 GiB (with a card that has its own memory:
minus a tenth of the RAM, 2 to 12 GiB, and the card's memory minus 0.5 GiB), online CPUs minus 2, four simultaneous
jobs, and 100 GPU share units. Job defaults are 12 GiB, four CPUs and no GPU.
All defaults can be inspected with `doctor`. Edit the numeric settings in
`~/.local/state/gpuq/config.json` and restart `gpuq.service` to tune host policy;
safety settings there may only be tightened (see the design notes).
See [configuration and algorithm details](docs/design.md).

## Is it really faster? `gpuq duel`

```sh
gpuq duel --gpu-share 100 --gpu-gb 8 --must-match 'loss=(\S+)' --metric 'tok/s: ([0-9.]+)' \
  -- python train.py -- python train.py --compile
```

Two timings do not show that B beats A: machines drift, warm up and get disturbed. A duel reserves the host, runs
both commands in pairs whose order a coin decides, and stops by itself once the answer is settled. The result is
`A` or `B` is faster (by how much, and within what limits), `SAME` (with `--same-within PERCENT`), or not settled.

It judges the time of a whole run, start-up included, unless `--metric` names a number the commands print. There is
no verdict if a run fails, if the queue saw anything else use the GPU or too much CPU, if `--must-match` shows that both did
not do the same work, or if one side wins the typical pair but loses on average. Work a command leaves in the
background counts as its time; a program it leaves running for more than 10 s ends the duel. `--json` gives
every pair and the seed of the order; `gpuq duel --result ID` shows a result again. Exit status: 0 verdict, 3 not
settled, 4 a run failed or did different work, 5 still running, 78 disturbed.

**What it promises:** two programs that are the same get a winner in at most 1 of 20 duels, however often it looks
and however the machine drifts. Worked out exactly for up to 100 pairs, the default: 3.1 %.

**What it does not promise:**

- That the result holds on other machines or inputs, or that the faster program is correct.
- An answer: it needs at least 7 pairs, and more when timings are noisy. Give long trainings a short version.
- That one command has no effect on the next. If a run leaves a filled disk cache or a hot GPU behind, the order
  coin reduces the advantage but cannot remove it.
- That a rare stall is noticed. A program that hangs once in 20 runs can win 7 pairs first: the verdict is about a typical pair.
- That a disturbance shorter than the 2 s between two looks is seen. It hits either side with equal chance.

On a machine with fast and slow CPU cores both commands get only the fast ones, if there are enough of them for
`--cpus`: otherwise the kernel's choice of core can hide the difference. A duel starts and ends the programs many times.
On a DGX Spark do not duel programs that pin tens of GiB of host memory: the driver's cleanup at each exit can
stall the machine.

## What can the model actually see? `gpuq run --eyetest`

```sh
gpuq run --gpu-share 50 --gpu-gb 8 --eyetest -- python train.py
```

No change to the program. Once, on a few rows of a real batch, gpuq changes part of the input, runs the model again and
looks which answers move. The result is in the job's log:

```
[eyetest] What GPT sees (text, input 4 x 64, training mode, 12 extra runs of 4 rows)
[eyetest] !! The model sees the future: changing only the tokens from place 32 on changed the answer at place 31. [...]
[eyetest] ok The last answer sees all the way back to the first token (63 back).
[eyetest] ok Rows of a batch do not affect each other.
```

(Example output.) **Text models:** answers that depend on later tokens, on padding, on other rows of the batch or on another
packed document; how many tokens back the last answer really looks; the share of padding. **Image models:** the pixels
and channels that can never change the answer, drawn as a map (a resize without antialiasing skips most of a large
image), and rows that affect each other.

An answer that moves proves influence. Changes as small as rounding are checked again on a copy in double precision,
where rounding vanishes and a leak stays. "Never" means: not one bit moved when all of that part was replaced, in the
batch that was tried. It says what reaches the answer, not whether that is wrong: BERT is meant to look both ways.

It works for PyTorch models whose first input is a batch of token numbers (rows x places) or images (rows x channels x
height x width). Training is examined at the 10th call, other use at the first. Random state, buffers and gradients are
left as they were; Python counters and caches inside a model are not. The key-value cache is switched off while it looks. A leak that needs a longer input than the batch has is not found.

## What does my language model job waste? `gpuq run --insights`

```sh
gpuq run --gpu-share 100 --gpu-gb 20 --insights -- python answer_questions.py
```

No change to the program. gpuq records its own `generate()` calls, then puts questions to the same model with the same
prompts, runs every promising answer for real, and writes the findings to the job's log. `gpuq report ID` shows them
again, with `--json` as numbers. It takes a few minutes of GPU time.

| Finding | How it is shown |
| --- | --- |
| Free seats | Your prompts one by one, then in one batch: tokens per second of both |
| Prompt diet | Lines are taken out of a prompt until the generated answer would change |
| Where it reads | The layers and lines of a document that one answer needs. The rest of the document's attention cache is really deleted, then the answer is generated again |
| Copy meter | Prompt lookup decoding with settings searched on your answers. Only answers that stay identical count |
| Speed room | Time of a step against the time to read all weights once |
| Repeated | Prompt tokens that repeat the start of an earlier prompt, and reading them with the cache kept |
| Decided early | The layer from which the final choice is already the first choice |

Works with Hugging Face models built like Llama (Qwen, Mistral, SmolLM and others) and plain greedy generation; with sampling
or beam search it says so and does nothing. A finding holds for the prompts it was measured on: which layers and lines
are needed changes with the question. In half precision a batch can change an answer by rounding; the report counts how many.

## Completion and agent integration

```sh
gpuq events --project my-project --owner agent-one --session task-123 \
  --after 0 --follow
```

Events are JSON lines with a durable increasing `seq`, immutable `id`, project,
owner, session, state, `terminal`, raw `exit_code` and `measurement_valid` (null for a shared job: never measured alone).
Persist the cursor **after** handling the event. Delivery is replayable; deduplicate
by `seq`. Filters combine with AND. An empty session is an ordinary exact value,
not a wildcard. Omitted filters match all values. `--once-terminal` returns after
the first matching terminal event. `--job-id` accepts an exact immutable ID.

A background `gpuq wait ID` can notify its invoking tool when it exits. Whether
that wakes an agent depends on the agent host; gpuq cannot resume a rate-limited
chat, launch a model, or identify a chat from a process ID. It executes no callback
shell commands. Owner/session labels route events; they are not authentication.

`wait` and `run` return the command status (signals map to 128+signal), 124 for a
systemd runtime timeout, 125 for infrastructure/dependency failure, or 130 for
cancellation. A successful but tainted exclusive measurement returns **78** while
preserving the command's raw `exit_code=0` in its receipt. Check `measurement_valid`
and `interference` before using timings. [Integration contract](docs/integration.md).

## Inspect and operate

```sh
gpuq status                 # unfinished jobs and blockers
gpuq explain ID             # complete job record
gpuq history 20             # terminal records; `log` is an alias
gpuq logs ID --follow
gpuq pause                  # pause admissions; running jobs continue
gpuq resume
gpuq cancel ID              # only the selected job's cgroup
systemctl --user status gpuq.service
journalctl --user -u gpuq.service
```

State lives under `~/.local/state/gpuq` (`GPUQ_HOME` overrides it for testing).
SQLite stores job states and events together. Logs are capped at 32 MiB per job;
extra bytes are drained and discarded so output cannot block a process. Receipts
report truncation. History/events are retained; there is no automatic retention
policy yet. Monitor state disk usage on long-running installations.

Submissions capture the environment in a mode-0600 manifest under a mode-0700
state directory. The manifest is removed when the job becomes terminal. The DB
contains commands and metadata, so do not put secrets in command-line arguments.
Only trusted processes using the same account should access the socket. This is
cooperative resource management, not an untrusted-code sandbox.

## Recovery and limits

- Queue/client restarts do not restart or kill job services. Unique unit names
  let the daemon reconcile surviving jobs. Work with uncertain outcomes is never
  automatically replayed. Rebooted jobs become `lost`; queued jobs survive.
- An unmanaged GPU process blocks new GPU/host-exclusive admissions. gpuq never
  kills it. Missing GPU telemetry also holds those admissions.
- Live `~/.gpuq/tickets` from the earlier queue block **all** new admissions until
  they drain. Those processes and receipts are left alone. Future submissions
  must use the installed command rather than an independent legacy scheduler.
- CPU-only work declares no GPU use and receives an empty `CUDA_VISIBLE_DEVICES`.
  This is a cooperative declaration, not device-access enforcement.
- Quiet checks are sampled. Detected external GPU activity, excessive background
  CPU activity, monitoring errors and scheduler restarts taint exclusive results.
  An idle reading cannot prove absence of all CPU/DRAM/IO interference. Use a
  dedicated host when experimental validity requires stronger isolation.
- systemd enforces CPU quota, runtime and kernel-accounted memory, with swap
  disabled for each job. Driver-managed GPU allocations may not be completely
  represented by memory cgroups. Honest peak estimates and the RAM reserve still
  matter; GPU percentages and memory bandwidth are not hardware-enforced.

## Tests

```sh
python3 -m unittest discover -s tests -v
GPUQ_SYSTEMD_TESTS=1 python3 -m unittest discover -s tests -v
```

The optional tests use tiny CPU-only services in temporary state directories,
including timeout, log bounding and detached-descendant cleanup. They never access
the GPU or modify production queue state. See [design](docs/design.md) for primary
sources and scope, and [validation](docs/validation.md) for deployment evidence.
