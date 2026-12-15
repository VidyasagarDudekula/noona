# Validation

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
