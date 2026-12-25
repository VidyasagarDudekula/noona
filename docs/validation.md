# What was run where

The queue's first test on a DGX Spark is at the end. Everything else ran on rented servers with one card, in real virtual
machines with systemd. Numbers of single features stand on their own pages.

RESULTS-OF-THE-MERGED-TOOL

## The queue, 23 and 24 December 2026

RTX 3060 and RTX 3090, driver 535, real PyTorch trainings.

- Eight people start a training of a small GPT at once. Without a queue 4 to 6 of the 8 finish, the others run out of
  memory. With gpuq 8 of 8, with the same validation loss as alone, bit for bit.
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
- `gpuq.service` is enabled and active; user lingering was already enabled.
- Production telemetry detects the single GPU and all three currently running
  legacy GPU processes. Five live legacy tickets hold new admissions.
- A maintenance submission stayed queued with the legacy-drain reason and was
  cancelled before start; no legacy job was stopped or resubmitted.
- The old repository entry point forwards future `run` calls to PATH gpuq.
- The final suite passed all 26 tests, including monotonic-clock backfill bounds.

No end-to-end GPU workload or throughput comparison was run during deployment,
because preserving existing training takes priority. Real job-service execution
was validated with CPU-only workloads, and GPU telemetry was checked read-only.

GitHub CI also passed the portable suite on Python 3.10, 3.12 and 3.13:
[initial validation run](https://github.com/VidyasagarDudekula/gpuq/actions/runs/49608215587).
The four local systemd tests are intentionally skipped on hosted CI.
