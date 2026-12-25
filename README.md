# gpuq

One GPU, many jobs, and answers about what really happened on it.

gpuq is a job queue for a single Linux machine with one NVIDIA GPU. Every program that needs the card asks the queue,
says how much memory it wants, and starts when there is room. Because all the work passes through one place, gpuq can also
answer the questions that are hard to answer later:

| Question | Command | More |
| --- | --- | --- |
| Is B really faster than A? | `gpuq duel -- A -- B` | [duel](docs/duel.md) |
| What can my model see that it should not? | `gpuq run --eyetest -- ...` | [eyetest](docs/eyetest.md) |
| What does my language model job waste? | `gpuq run --insights -- ...` | [insights](docs/insights.md) |
| What exactly did my model server answer on Tuesday? | `gpuq run --receipts -- vllm serve ...`, then `gpuq replay JOB` | [replay](docs/replay.md) |
| Which sentence caused that wrong answer? | `gpuq why JOB ANSWER --good '48'` | [replay](docs/replay.md) |
| Does my training script train what I think? | `gpuq check job.json -- train.py` | [check](docs/check.md) |
| Which data source gave or took an ability? | `gpuq sources rows.jsonl --by vendor -- ./train.sh` | [fine-tunes](docs/fine-tunes.md) |
| My fine-tune forgot something. How far must I turn it down? | `gpuq dial GOOD BAD tests.jsonl` | [fine-tunes](docs/fine-tunes.md) |
| Can the fine-tune answer only its own jobs? | `gpuq gate MODEL ADAPTER jobs.jsonl` | [fine-tunes](docs/fine-tunes.md) |
| Why did the machine go down? | `gpuq blackbox --last-boot` | [below](#why-did-the-machine-go-down) |

Three rules hold for all of them. The program you look into stays **unchanged**. Every finding is shown by **running** something, not by
a rule of thumb. And every page says what was **measured**, on what, and what was not tested.

Each is an ordinary job: it waits for its turn, declares its memory and can be cancelled. `gpuq report ID` shows what was
found again, with `--json` as numbers. The exit status means the same everywhere: 0 the good answer, 3 another answer, 4 it
could not be tested. Nothing leaves the machine.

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

The queue itself needs nothing but Python. The features that look into a model run in the Python of *your*
environment, the one with PyTorch or vLLM: activate it, or name it with `--python`.

Installation copies a versioned release into `~/.local/share/gpuq`, creates
`~/.local/bin/gpuq`, and enables `gpuq.service` in the systemd user manager.
The checkout can move or disappear without breaking the installation. Previous
launchers and service definitions are backed up. Enable user lingering through
normal host administration if jobs must survive logout; installation does not
change host login policy.

From **any** repository:

```sh
id=$(gpuq submit --name train --project my-project --owner agent-one \
  --session task-123 --gb 12 --cpus 4 --gpu-share 50 --gpu-gb 8 --max-min 90 \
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

## Why did the machine go down?

`gpuq install --blackbox` also starts a small recorder. Once a second it writes the state of the machine (memory, pressure,
disk, clocks, jobs, the watchdog) into a file of fixed size, synced to disk. After a crash, a hang or a power cut
`gpuq blackbox --last-boot` prints the last minutes and says what began to go wrong when. It reads only `/proc` and `/sys`,
never the GPU driver, so it cannot be the reason for the trouble it records. It is off unless you ask for it.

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

## On a DGX Spark

What was run on a real GB10, what it found and what is still untested: [docs/gb10.md](docs/gb10.md).

## How it is built

```
gpuq.py                 starts the command line
gpuqueue/               the queue: no dependency beside Python
  cli.py                every command
  daemon.py policy.py store.py backend.py limits.py worker.py install.py blackbox.py
  features/             one file per question in the table above, all with the same shape (see its __init__.py)
    inside/             what `gpuq run --eyetest, --insights, --receipts` loads into your program
tests/                  no GPU needed; tests/gpu/everything.py runs every feature on a real card
docs/                   one page per feature, and the design of the queue
```

## Tests

```sh
python3 -m unittest discover -s tests -v
GPUQ_SYSTEMD_TESTS=1 python3 -m unittest discover -s tests -v
```

The optional tests use tiny CPU-only services in temporary state directories,
including timeout, log bounding and detached-descendant cleanup. They never access
the GPU or modify production queue state. See [design](docs/design.md) for primary
sources and scope, and [validation](docs/validation.md) for what was run where.
