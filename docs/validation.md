# What was run where

Noona was called gpuq until 25 December 2026. The runs before that day used the old name; this page writes the new one.

The queue's first test on a DGX Spark is at the end. Everything else ran on rented servers with one card, in real virtual
machines with systemd. Numbers of single features stand on their own pages.

## The dashboard, 26 December 2026

A rented RTX 3060, 12 GB, 3 processor cores, in a virtual machine with systemd. Driver 535, PyTorch 2.5.1, vLLM 0.9.2. What was tested of the page itself and
what it costs stands in [dashboard](dashboard.md). Beside it, in one hour and a half, as jobs of the queue:

- `tests/gpu/everything.py`: eyetest, check 5 of 5, insights, sources and duel right. 198 answers computed again, 16,490 of 16,490 word probabilities equal what
  the server told, the planted sentence found. `jam` said 32,811 s, really 33,685 s; a limit promised 65.7 s for a chat answer, really 62.9 s, and 34.6 s for the
  tools, really 33.3 s.
- **What failed.** `preview` never started: with 3 cores there was no room for it beside the server it asks, which ran into its time limit. The receipts step failed once,
  because a new release restarted the queue while the test asked `noona explain`; it does not wait for the queue to come back, as `wait` does. The second try was right.
- **`dial` and `gate` on a real fine-tune** (Qwen 2.5 0.5B, 640 messages, 3 rounds): at full strength 100 % of the new skill and 0 % of the old, on 32 + 32 unseen questions. No strength keeps
  both: exit status 3. The gate opened for 80 of 80 of its own messages and 0 of 172 others.
- **Six duels**: attention plain or flash 9.9 times; double or single precision in a simulation 5.1 times; an image model in full or mixed precision 64.5 %; one text or
  sixteen at once 15.1 times; fp16 or bf16 the same within 5 %; the key-value cache off or on **not settled** for 64 words from a 0.5B model.
- **`eyetest` on an image model** that shrinks 1024 pixels to 224 without antialiasing: 81 % of the pixels never reach the answer.

## Version 0.3: jam, preview and a better queue, 26 December 2026

A rented RTX 3090, 24 GB, in a virtual machine with systemd. PyTorch 2.5.1, vLLM 0.9.2, Qwen 2.5 3B.

- All 658 unit tests, with the real PyTorch and the card visible; the four with real systemd services too.
- `tests/gpu/everything.py`: 21 of 21. 200 of 200 answers computed again, 16,895 of 16,895 word probabilities equal what the server told,
  the planted sentence found, `check` 5 of 5, duel 6.4 times, eyetest, insights and sources right.
- **`jam` on a second model** and with the prefix cache on: the documents made the others wait 17,188 s, really 16,374 s. A limit of one
  document at a time was then really tried: mean answer of the chat 24.2 s promised, 22.4 s real; of the tools 4.8 and 4.3 s.
- **`preview` with a real model server**, for the first time: a prompt that works a sum out step by step against one that answers at once was
  called better, the same prompt twice was called too close.
- **From gpuq to Noona**: 24 of 24 checks, among them a refusal while a job runs and the way back after a failed change.
- **Power cut with jobs running:** the running job is lost and not started again, the waiting GPU job is held until a person says go, the
  black box has every second up to 5.9 s before the next boot.
- **What this run changed.** `preview` waited in the queue for ever, behind a GPU job that waited for the very server `preview` wanted to
  ask. A job without GPU now passes a blocked one if it takes nothing that one waits for. `sources` took 9 s instead of minutes.

`dial` and `gate` ran only in the unit tests this time; on a real card they ran on 25 December, their code is the same.
More about the two new commands: [jam](jam.md), [preview](preview.md).

## The new name, 25 December 2026

A rented RTX 3060, 12 GB, in a virtual machine with systemd. PyTorch 2.5.1, vLLM 0.9.2, Qwen 2.5 3B.

- **From gpuq to Noona.** The first gpuq release was installed with finished jobs, a running and two waiting ones, a pause and a
  CPUAffinity drop-in. Noona refused while the job ran. A Noona broken on purpose gave up, and gpuq answered again 2.6 s later with
  its files, history and pause. The real change took 1.3 s: history, logs, pause, waiting jobs and drop-in were all there, and
  the command `gpuq` reached the same queue. Installing the old gpuq again never left two queues running.
- **Power cut with jobs running:** the running job is lost and not started again, the waiting GPU job is held, the black box
  has every second up to 7.9 s before the next boot. After an orderly reboot the pause and the history were still there.
- **Every feature on the card:** 199 of 199 usable answers computed again (the model had said nothing in the 200th), 16,673 of 16,673
  word probabilities equal what the server told, the planted sentence found; `replay --try` 8 of 8; `check` 5 of 5; duel
  8.4 times; eyetest, insights and sources right. `dial` and `gate` ran only in the unit tests.
- All unit tests with the card visible, and the real systemd tests. Two faults were in the tests, none in the tool: a clean-up
  that PyTorch 2.5 does not survive, and `check` asking for 12 GB on a card with 11.3.

Not tested: the change on the owner's own DGX Spark.

## The whole tool in one piece, 24 and 25 December 2026

Three rented servers with driver 535, an ordinary user, `noona install --blackbox`, everything through the installed `noona`
command. PyTorch 2.5.1, transformers 4.57 and vLLM 0.9.2. `tests/gpu/everything.py` plants something whose right answer is
known and compares.

| | RTX 3060, 12 GB | RTX 3090, 24 GB | L40, 44 GB |
| --- | --- | --- | --- |
| unit tests, all files there were (616 at the end) | pass, an early version | pass | pass |
| real systemd services | pass | not run | pass |
| `duel`: attention, plain against flash | flash, 12.5 times | flash, 6.5 times | flash, 8.3 times |
| `eyetest`: a clean model and one that sees the future | both right | both right | both right |
| `insights`: 8 questions about a language model | 8 answered | 8 answered | 8 answered (Qwen 7B) |
| `run --receipts`, `replay`, `why`: see [replay](replay.md) | Qwen 3B: 200 of 200, cause found | Qwen 3B: 200 of 200, cause found | Qwen 7B: 198 of 198, cause found |
| `replay --try` | supported | supported; Llama 3.2 1B too; an AWQ model: not supported, and it says so | supported (Qwen 7B) |
| `check`: a right training and four planted faults | not run | 5 of 5 right | 5 of 5 right |
| `sources`: a cause planted in the data | found | found | found |
| `dial` and `gate`: see [fine-tunes](fine-tunes.md) | Qwen 1.5B, both work | not run | not run |
| power cut with a running and a waiting GPU job | running: lost, not started again; waiting: held | not run | not run |
| black box after that power cut | every second up to 2.9 s before the next boot | not run | not run |
| queue scenarios (memory hog, foreign program, 15 kills of the queue, exact fit, everyone at once) | 7 of 7 | not run | not run |

On the L40 `insights` first ran out of CPU memory: the test had given a 7B model `--gb 10`. With 24 it passed.
An update of Noona while a replay ran on the card did not disturb that job.

**What only the real cards showed**, all fixed since: vLLM 0.9.2 did not start under the name Noona gave the card;
`insights` took more GPU memory than its job had declared; `check` did not run with PyTorch 2.5; the receipts cost a busy server
11 % and now 2.5 %; replay asked for too much memory on a 12 GB card.

**Reviews.** Three independent ones, reading only: 14 findings, then 9, then 1. All were traced, accepted and fixed,
with tests.

**Not tested:** several cards in one machine, vLLM other than 0.9.2 (0.11 only in part, see [gb10](gb10.md)), models above 7B,
newer cards than the RTX 40 generation, and the merged tool on the owner's own DGX Spark. A rented GB10 without
systemd is on [its own page](gb10.md).

## The queue, 23 and 24 December 2026

RTX 3060 and RTX 3090, driver 535, real PyTorch trainings.

- Eight people start a training of a small GPT at once. Without a queue 4 to 6 of the 8 finish, the others run out of
  memory. With Noona 8 of 8, with the same validation loss as alone, bit for bit.
- Time for the eight: 72 to 80 s against 109 to 111 s one by one; when the trainings wait for data, 86 to 94 s against
  211 to 214 s. **When everything fits on the card, no queue is faster:** 38 s against 57 to 64 s for a sweep of 16.
- A job that takes more memory than it declared is stopped before the others miss theirs, and the size named then works.
- The queue killed 15 times in a row: every job ran exactly once. Reboot, power cut and kernel panic with jobs
  running: the running job is reported lost and not started again, a waiting GPU job is held until a person says go.
- Not seen: memory peaks shorter than 2 s. Not tested: several cards, and any of this on a DGX Spark, whose memory works
  differently.

## Duel, eyetest and insights, 23 December 2026

- Duel, RTX 3060: a planted difference of 10 % was found as 10.0 % (9.9 to 10.0) in 7 pairs. 120 real timings, dealt anew
  1,000 times: a false winner in 2.7 %, a difference of 0.05 % found 1,000 of 1,000 times.
- Eyetest: about 90 public text and image architectures with random weights. It found that Zamba2 in transformers 4.57.0
  lets later words into earlier answers; 5.27.1 does not. (Known: arXiv 2608.22876.) Training ends in the same weights,
  bit for bit, with and without it.
- Insights, RTX 3090, Qwen2.5 1.5B and 7B, SmolLM2 1.7B, one document of 20 facts: 96 to 99 % of the attention cache of a
  document could be deleted with the same answer; the program's own prompts in one batch gave 9 to 31 times the words
  per second. One document and one kind of question: not a promise for others.

## The first version on a DGX Spark, 15 December 2026

Initial implementation, 2026-12-15. Linux aarch64, Python 3.12.3, systemd 255,
cgroup v2, NVIDIA GB10 with shared host/GPU memory.

- 22 deterministic tests passed: resource validation, memory promises, fairness,
  aging, held reservations, bounded backfill, unlimited runtimes, isolation,
  idempotency, dependencies, cancellation, quiet windows, telemetry/legacy
  admission holds, result cleanup, interference and durable filtered events.
- Four real systemd/service tests passed using small CPU-only jobs: captured command
  exit status and log bounding; timeout cleanup of detached descendants; explicit
  cancellation cleanup of detached descendants; abrupt daemon death/restart with
  the same job completing exactly once and filtered completion events replayed.
  No GPU work was run by these tests.

Live legacy training is preserved during deployment. New admission waits for its
queue to drain. These tests establish scheduler/lifecycle behavior; they do not
establish throughput improvements or uncontaminated benchmark timing on a busy
host. Hardware utilization comparisons require representative workload traces and
measured solo/concurrent baselines.

Deployment checks:

- Installed command works from `/tmp`, independent of the source repositories.
- `noona.service` is enabled and active; user lingering was already enabled.
- Production telemetry detects the single GPU and all three currently running
  legacy GPU processes. Five live legacy tickets hold new admissions.
- A maintenance submission stayed queued with the legacy-drain reason and was
  cancelled before start; no legacy job was stopped or resubmitted.
- The old repository entry point forwards future `run` calls to the installed command.
- The final suite passed all 26 tests, including monotonic-clock backfill bounds.

No end-to-end GPU workload or throughput comparison was run during deployment,
because preserving existing training takes priority. Real job-service execution
was validated with CPU-only workloads, and GPU telemetry was checked read-only.

GitHub CI also passed the portable suite on Python 3.10, 3.12 and 3.13:
[initial validation run](https://github.com/VidyasagarDudekula/noona/actions/runs/49608215587).
The four local systemd tests are intentionally skipped on hosted CI.
