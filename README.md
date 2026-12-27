# Noona

One GPU, many jobs, and answers about what really happened on it.

*Noona* (누나) is what men and boys in Korea call an older sister: she makes everyone wait their turn, remembers what you said, and
won't tell you it is fine when it is not.

**Here for the bit-exact replay of vLLM answers?** It is [on its own page](docs/replay.md): how it works, 598 of 598 answers recomputed on three cards, what it
costs, and where it fails. It is one of the questions Noona answers about the jobs in its queue.

<a href="docs/replay.md"><img src="docs/images/replay.gif" width="480" alt="The same question to the same model at temperature 0, asked twice: one answer says a long and diverse history, the other a long and varied history. Noona computes the second one again, and every bit is the same."></a>

Two real answers of Qwen2.5 1.5B at temperature 0, both on RTX 4090 cards with vLLM 0.9.2. The squares are the requests that shared each step: 16 on one
server, 30 to 40 on the other. The servers were set to cut the work into batches differently (at most 16 requests and 256 words a step, against vLLM's
defaults), and *diverse* became *varied*. Noona computed both answers again from their receipts, and every bit was the same.

![The dashboard: a model server holds the whole card and does nothing while other jobs wait, then four jobs take their turns](docs/images/dashboard.png)

Fifteen real minutes on a rented RTX 3060, as `noona dashboard` shows them. Blue: a model server holds 11.6 GB and does nothing, while others wait. Then, in
the colours of their projects: a training that waits for its own data, a fine-tune, a simulation, a batch too big for the card, and the first training again
with its loading repaired.

Noona is a job queue for a single Linux machine with one NVIDIA GPU. Every program that needs the card asks the queue,
says how much memory it wants, and starts when there is room. Because all the work passes through one place, Noona can also
answer the questions that are hard to answer later (what needs the card also takes `--gpu-share` and `--gpu-gb`; the pages have whole examples):

| Question | Command | More |
| --- | --- | --- |
| Is B really faster than A? | `noona duel -- A -- B` | [duel](docs/duel.md) |
| What can my model see that it should not? | `noona run --eyetest -- ...` | [eyetest](docs/eyetest.md) |
| What does my language model job waste? | `noona run --insights -- ...` | [insights](docs/insights.md) |
| What exactly did my model server answer on Tuesday? (vLLM 0.9.2) | `noona run --receipts -- vllm serve ...`, then `noona replay JOB` | [replay](docs/replay.md) |
| Which sentence caused that wrong answer? (vLLM 0.9.2) | `noona why JOB ANSWER --good '48'` | [replay](docs/replay.md) |
| Does my training script train what I think? | `noona check job.json -- train.py` | [check](docs/check.md) |
| Which data source gave or took an ability? | `noona sources rows.jsonl --by vendor -- ./train.sh` | [fine-tunes](docs/fine-tunes.md) |
| My fine-tune forgot something. How far must I turn it down? | `noona dial GOOD BAD tests.jsonl` | [fine-tunes](docs/fine-tunes.md) |
| Can the fine-tune answer only its own jobs? | `noona gate MODEL ADAPTER jobs.jsonl --write DIR` | [fine-tunes](docs/fine-tunes.md) |
| Which customer makes all the others wait on my model server? | `noona jam log.jsonl --kv-tokens 96144` | [jam](docs/jam.md) |
| Will people like the new version better? | `noona preview log.jsonl --old URL MODEL --new URL MODEL` | [preview](docs/preview.md) |
| What is the card doing, and what did it do all day? | `noona dashboard` | [dashboard](docs/dashboard.md) |
| Why did the machine go down? | `noona blackbox --last-boot` | [below](#why-did-the-machine-go-down) |

Three rules hold for all of them. Your program stays **unchanged**: where Noona looks inside, it loads its own code beside yours when the job starts. Every finding is shown by **running** something, or by playing
it again (`jam`) or asking again (`preview`), not by a rule of thumb. And every page says what was **measured**, on what, and what was not tested.

Each is an ordinary job: it waits for its turn, declares its memory and can be cancelled. `noona report ID` shows what was
found again, with `--json` as numbers. The exit status means the same everywhere: 0 the good answer, 3 another answer, 4 it
could not be tested, 5 still running. Noona sends nothing about you or your work to anybody. The network is used where you ask for it: `preview` talks to the servers
you name, a model given by its Hugging Face name is downloaded from there, and `dashboard --public` shows the page to whoever has its link.

## Start here

Requires Linux, Python 3.10+, a working **systemd user manager**, cgroup v2 resource
controllers, and `nvidia-smi`. That means a real or virtual machine: most rented **containers** (Docker, RunPod, the usual Vast.ai
instance) have no systemd, so there only the dashboard works. The current implementation targets one GPU and one
cooperating Linux account. It is not a multi-user cluster scheduler.

```sh
bin/noona install
export PATH="$HOME/.local/bin:$PATH"
noona doctor
noona guide
```

The queue itself needs nothing but Python. The features that look into a model run in the Python of *your*
environment, the one with PyTorch or vLLM: activate it, or name it with `--python`.

Installation copies a versioned release into `~/.local/share/noona`, creates
`~/.local/bin/noona`, and enables `noona.service` in the systemd user manager.
The checkout can move or disappear without breaking the installation. Previous
launchers and service definitions are backed up. Without lingering the queue and its
jobs end when you log out: `sudo loginctl enable-linger $USER` keeps them. If you install from a virtual
environment, the service uses that Python, so do not delete it.

While a program outside Noona uses the card (Ollama, a notebook, a running training), GPU jobs wait; `noona status` says so.

From **any** repository:

```sh
id=$(noona submit --name train --project my-project --owner agent-one \
  --session task-123 --gb 12 --cpus 4 --gpu-share 50 --gpu-gb 8 --max-min 90 \
  -- .venv/bin/python train.py)
noona wait "$id"
noona logs "$id"
```

`submit` prints an immutable job ID immediately. `run` submits, streams output,
and waits. Both preserve the submitting directory, argument array and environment;
they do not implicitly invoke a shell. Ctrl-C detaches the client. To stop the job,
use `noona cancel ID`. Names may repeat; use the returned ID for automation.

```sh
# Bandwidth/latency measurements: no other queued CPU or GPU workload.
noona run --name bandwidth --project kernels --owner agent-two --session test-4 \
  --gb 8 --cpus 4 --exclusive --gpu-share 100 --gpu-gb 8 --max-min 5 -- ./benchmark

# GPU alone, while CPU-only jobs may coexist.
noona submit --name gpu-alone --gb 16 --cpus 4 --isolation gpu --gpu-gb 20 -- ./experiment

# CPU data preparation may run alongside shared or GPU-exclusive jobs.
noona submit --name prepare --gb 4 --cpus 2 --cpu-only -- ./prepare-data

# Successful dependencies and safe retry of an identical submission.
noona submit --after "$id" --key eval-task-123 --gb 4 --cpus 2 -- ./evaluate
```

`--session` says which chat, script or person a job belongs to. Typed in a terminal it may be left out. Where the GPU shares the RAM
(DGX Spark) a script or an agent has to give it for GPU jobs and big ones, or set `NOONA_SESSION`.

These settings describe resources and isolation, not allowed research topics,
models, commands, repositories, or experiment choices.

### Coming from gpuq

Noona was called gpuq until December 2026. `bin/noona install` takes over an installed gpuq: queue, history, settings, whether it is
paused, and your systemd drop-ins for its jobs. It refuses, and changes nothing, while a gpuq job runs. If Noona does not come up,
gpuq is started again as it was. The command `gpuq` stays as another name for `noona`, with `GPUQ_OWNER`, `GPUQ_SESSION` and
`GPUQ_PROJECT`. Inside a job the variables are now called `NOONA_...`.

## The dashboard

```sh
noona dashboard          # puts up a web page and prints its address
noona dashboard off      # takes it down
```

It goes on when the terminal closes, needs no login and no installation, and only reads: nothing on it can start, stop or change a job.
On a rented server add `-L 7667:localhost:7667` to your usual ssh command and open `http://localhost:7667`.
[What it shows, servers without ssh, and what it costs](docs/dashboard.md).

## Scheduling

| Mechanism | Purpose |
| --- | --- |
| RAM reservations | Count promises before processes allocate; retain a host reserve. |
| Project fairness | Prefer the project with the lowest current dominant resource share. |
| Aging | After five minutes, FIFO age overrides that share ranking. |
| Held reservation | A blocked head job keeps its place against new arrivals. |
| Bounded backfill | A shorter job may fill a gap only if its enforced deadline plus cleanup fits before the reserved start. A job without GPU may also start if there is room for it and the blocked job together, whatever runs: it cannot delay it. |
| Isolation | `shared`, `gpu`, or `host`; `--exclusive` means `host`. |
| Quiet window | Exclusive jobs wait for 60 seconds of observed quiet before starting. |
| Process ownership | One systemd cgroup per job; cancellation and timeout clean up descendants. |

The policy combines dominant-share ranking, aging and conservative backfilling.
It is a practical heuristic, **not a claim of globally optimal scheduling**.
Jobs without a time limit are supported; they cannot fill a gap by their deadline and do not provide
predictable release times. Exclusive jobs form a drain barrier.

`--gb` is peak CPU memory plus file cache in GiB. A GPU job also declares its peak
GPU memory with `--gpu-gb`, not model-weight size. `--cpus` is a
CPU quota in core equivalents, not CPU pinning. `--gpu-share` is a 0–100 admission
estimate, not an enforced percentage or hardware partition. For example, two
light jobs can request 50 each, or four can request 25 each. Actual throughput
must be measured. Shared execution does not guarantee speedup.

Default capacity is host RAM minus 12 GiB (with a card that has its own memory:
minus a tenth of the RAM, 2 to 12 GiB, and the card's memory minus 0.5 GiB), online CPUs minus 2 (on a small machine minus an eighth), four simultaneous
jobs (16 with a card that has its own memory), and 100 GPU share units. Job defaults are 12 GiB, four CPUs and no GPU.
All defaults can be inspected with `doctor`. Edit the numeric settings in
`~/.local/state/noona/config.json` and restart `noona.service` to tune host policy;
safety settings there may only be tightened (see the design notes).
See [configuration and algorithm details](docs/design.md).

## Why did the machine go down?

`noona install --blackbox` also starts a small recorder. Once a second it writes the state of the machine (memory, pressure,
disk, clocks, jobs, the watchdog) into a file of fixed size, synced to disk. After a crash, a hang or a power cut
`noona blackbox --last-boot` prints the last minutes and says what began to go wrong when. It reads only `/proc` and `/sys`,
never the GPU driver, so it cannot be the reason for the trouble it records. It is off unless you ask for it.

## Completion and agent integration

```sh
noona events --project my-project --owner agent-one --session task-123 \
  --after 0 --follow
```

Events are JSON lines with a durable increasing `seq`, immutable `id`, project,
owner, session, state, `terminal`, raw `exit_code` and `measurement_valid` (null for a shared job: never measured alone).
Persist the cursor **after** handling the event. Delivery is replayable; deduplicate
by `seq`. Filters combine with AND. An empty session is an ordinary exact value,
not a wildcard. Omitted filters match all values. `--once-terminal` returns after
the first matching terminal event. `--job-id` accepts an exact immutable ID.

A background `noona wait ID` can notify its invoking tool when it exits. Whether
that wakes an agent depends on the agent host; Noona cannot resume a rate-limited
chat, launch a model, or identify a chat from a process ID. It executes no callback
shell commands. Owner/session labels route events; they are not authentication.

`wait` and `run` return the command status (signals map to 128+signal), 124 for a
systemd runtime timeout, 125 for infrastructure/dependency failure, or 130 for
cancellation. A successful but tainted exclusive measurement returns **78** while
preserving the command's raw `exit_code=0` in its receipt. Check `measurement_valid`
and `interference` before using timings. [Integration contract](docs/integration.md).

## Inspect and operate

```sh
noona status                 # unfinished jobs and blockers
noona explain ID             # complete job record
noona history 20             # terminal records; `log` is an alias
noona logs ID --follow
noona pause                  # pause admissions; running jobs continue
noona resume
noona cancel ID              # only the selected job's cgroup
noona release                # after a crash with jobs running, GPU jobs are held until you say this
systemctl --user status noona.service
journalctl --user -u noona.service
```

State lives under `~/.local/state/noona` (`NOONA_HOME` overrides it for testing).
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
- An unmanaged GPU process blocks new GPU/host-exclusive admissions. Noona never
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
bin/noona               starts the command line
noona/                  the queue: no dependency beside Python
  cli.py                every command
  daemon.py policy.py store.py backend.py limits.py worker.py install.py blackbox.py
  dashboard/            the web page: its server, its one sampler, and the page itself in web/
  features/             one file per question in the table above, all with the same shape (see its __init__.py)
    inside/             what `noona run --eyetest, --insights, --receipts` loads into your program
tests/                  no GPU needed; tests/gpu/everything.py runs every feature on a real card
docs/                   one page per feature, and the design of the queue
```

## Tests

```sh
python3 -m unittest discover -s tests -v
NOONA_SYSTEMD_TESTS=1 python3 -m unittest discover -s tests -v
```

The optional tests use tiny CPU-only services in temporary state directories,
including timeout, log bounding and detached-descendant cleanup. They never access
the GPU or modify production queue state. See [design](docs/design.md) for primary
sources and scope, and [validation](docs/validation.md) for what was run where.

## License

[MIT](LICENSE)
