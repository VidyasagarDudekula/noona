# Scheduling and lifecycle design

## Resource vector and admission

Each job requests `(peak GiB, CPU equivalents, GPU share units)` and an isolation
scope. Capacity uses total host RAM minus a reserve, online CPUs minus a reserve,
and 100 GPU units. Admission must satisfy both the declared capacity vector and
current available memory:

```
new_peak + sum(max(0, active_peak - active_cgroup_memory))
    <= MemAvailable - host_reserve
```

The second check accounts for admitted jobs that have not allocated yet. It is
conservative; cgroup accounting and `/proc/meminfo` are not identical, especially
for GPU allocations. Declared peaks remain the principal reservation contract.

Spark CPU and GPU share DRAM. A memory-bandwidth benchmark can be disturbed by
CPU-only work, which is why host isolation is separate from GPU isolation.
[NVIDIA DGX Spark optimization guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/1.0.0/optimization.html).

## Selection

1. Dependencies must have succeeded. A failed/cancelled/lost dependency skips its
   dependents without executing them.
2. Rank eligible jobs by their project's current dominant share (maximum of its
   RAM, CPU and GPU fractions), then submission time. Aged jobs precede this
   ranking in FIFO order. This is inspired by dominant resource fairness, but is
   not the full DRF algorithm or a guarantee of historical service fairness.
3. Hold the selected head while resources are unavailable. New arrivals cannot
   continually replace it.
4. For a shared head, simulate release at running jobs' enforced deadlines plus
   cleanup allowance, using monotonic time so wall-clock corrections cannot extend
   a backfill window. A fitting, bounded shared job may backfill only when its
   entire limit plus cleanup fits before the head's reserved start. Unknown
   runtimes provide no release prediction. This deliberately favors predictable
   reservations over speculative utilization.
5. An exclusive head drains conflicting queued execution; later jobs are not
   backfilled around it. Host scope excludes every queue job. GPU scope excludes
   GPU jobs but permits CPU-only jobs after the exclusive job starts.
6. Recheck actual memory, unmanaged GPU activity, legacy tickets and quiet-window
   requirements immediately before launch. External blockers do not license
   bypassing the reserved head.

A shared job without GPU may also pass the blocked one if everything that runs, the blocked job and this job fit together in
all that this job takes (memory, CPUs, a place among the simultaneous jobs). It can then never delay the blocked job, so its
running time does not matter. Without this rule a program that talks to a model server could wait for ever for that server's end.

The backfill constraint follows the same central idea described by
[Slurm's scheduling documentation](https://slurm.schedmd.com/sched_config.html):
fill idle capacity without delaying reserved higher-priority work. This small
scheduler is not Slurm and does not implement Slurm's full policy or guarantees.
For the underlying resource-fairness motivation, see the original
[Dominant Resource Fairness paper](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types).

There is no preemption or automatic retry. Arbitrary commands may have side
effects, and neither safe replay nor checkpointing can be inferred by a queue.
Submission content is never scored, approved or classified.

## State machine

```
queued -> starting -> running -> succeeded | failed
   |          |          |
   |          +----------+----> lost
   |                     |
   +-> cancelled         +-> stopping -> cancelled
   +-> skipped (dependency failure)
```

The daemon commits launch intent before starting a uniquely named systemd unit.
If launch returns an uncertain result, it queries that unit; it never launches a
second copy. Job workers are sibling services, not children of the daemon's
service cgroup. Receipt reconciliation stops the unit and verifies its cgroup is
empty before freeing reservations, including descendants that called `setsid`.
A boot ID distinguishes reboot recovery from daemon recovery.

The worker captures output with a bounded file, writes an atomic receipt, and
leaves the unit observable until the daemon reaps it. Runtime limits and cgroup
cleanup also apply if the daemon is unavailable. If no trustworthy receipt
exists, the job is failed/lost rather than guessed successful. So a job is started at most once: if the daemon dies
between deciding to start it and starting it, it never ran and is reported lost. The receipt is written over space taken
at the start, which works on a full ext4 or XFS disk but not on every copy-on-write file system. An exclusive job
that crosses a daemon restart is tainted because monitoring had a gap.

Resource controls are the standard systemd mechanisms:
[CPUQuota, MemoryMax and MemorySwapMax](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html),
[RuntimeMaxSec](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html),
and [KillMode=control-group](https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html).
Their accounting/isolation limits still apply; this is not a hardware GPU partition.

## Configuration

Create `~/.local/state/noona/config.json` with only the keys to override:

```json
{
  "reserve_gb": 12,
  "reserve_cpus": 2,
  "max_jobs": 4,
  "quiet_seconds": 60,
  "aging_seconds": 300,
  "cleanup_seconds": 15,
  "poll_seconds": 2,
  "log_mb": 32,
  "host_idle_percent": 10
}
```

Restart `systemctl --user restart noona.service`. Running jobs keep their existing
limits. New admissions use the new capacity and policy. Numeric settings must be
finite and nonnegative; capacity must remain positive.

Safety settings may only be tightened against the defaults shown above, as the
user policy file may only tighten the owner's limits: `reserve_gb`,
`reserve_cpus`, `quiet_seconds`, `cleanup_seconds` and `poll_seconds` may be
raised, `max_jobs` and `host_idle_percent` lowered. A loosening value is ignored,
the default is used, and `noona status` prints a `Config ignored:` line. A
`poll_seconds` above the default polls less often but does not stretch the
telemetry staleness limit, so GPU admissions may wait for a fresh sample.
`host_idle_percent` is a coarse whole-host CPU threshold, not a DRAM bandwidth
measurement. Changing quiet-window settings changes measurement quality, not
which commands are allowed.

The values above are for a host whose GPU shares its RAM. With a GPU that has its own memory the defaults follow the
machine: a tenth of the RAM (2 to 12 GiB) and an eighth of the CPUs (at most 2) are kept back, and up to 16 jobs run at once.

## A job that cannot start or will not stop

When something outside Noona stops the next job in line (a program on the GPU, RAM in use elsewhere), others may pass it:
CPU jobs that leave its place free, at any time; other shared jobs only if their time limit ends inside the current
window of 5 minutes, then 20 minutes, then 4 hours. At the end of each window the blocked job has the first turn.
Nothing passes an exclusive job while it is tried; if it gets no quiet for 30 minutes (running jobs that end in time do
not count), others that end in time get up to 4 hours, then it is tried again. A job that is being stopped keeps its memory until its last process is gone, and
nobody else waits for that. Programs a command leaves running are stopped 30 s after it ends (by the daemon; if it is
down then, once it is back).

On a GPU with its own memory, a job that holds clearly more than its `--gpu-gb` (0.75 GiB and 5 %) is stopped when the
memory other running jobs declared is no longer free. It ends as failed (125) and the reason gives the size to ask for.
Nobody is stopped while the others still have their room. The reading comes every 2 s, so a very fast grower can still
win the race: this is not hard isolation. `"stop_over_gpu": 0` in the configuration only flags such a job.

Where the GPU shares the host's RAM (DGX Spark) this is **off** unless the owner writes `"stop_over_gpu": 1` into the
configuration. Off, a job can take far more than it declared, unseen, and an honest job beside it fails. On, Noona also asks
the driver every 2 s how much each process holds, and stops the job that took too much; but ending a job with much
pinned memory has locked up a DGX Spark. Both were measured only in part: [gb10.md](gb10.md).

## GPUs with their own memory

On an x86 host the card has its own memory and the driver reports it per process. There:

- GPU memory is a separate budget: `--gpu-gb` is checked against the card, `--gb` against host RAM.
- A running job counts with what it declared, or with the most its processes were seen to hold if that is more. While
  a job that passed its declaration is still growing, and for 60 s after, no other GPU job starts. Memory in use by no
  listed process counts too, and 0.5 GiB stays free. Every further job costs another 0.35 GiB, for the CUDA context
  people leave out, unless five earlier runs of the same command stayed at least that much below its declaration.
- Nothing is worked out from host RAM, so jobs that fit together start together.
- If the driver does not report a process's memory (`[N/A]`), it counts twice: nothing is over-admitted, but jobs may
  wait. If it does not report the card's memory, GPU jobs are refused at submit, or held, with the error.
- If the card does not report how busy it is, exclusive jobs are set aside with the reason; shared jobs run.
- A job too big for what is free beside a display or other memory outside Noona is set aside with the reason; the rest
  of the queue goes on.
- The built-in GPU memory limits (80.4 GiB) are for GPUs that share host RAM and do not apply; limits set in a policy
  file do.

On an Arm host GPU memory is treated as host RAM (DGX Spark). An Arm server with an ordinary card is therefore
budgeted more tightly than needed. Both cases use two fixed `nvidia-smi` queries per poll.

## Deliberate boundaries

One account, one production state directory, one GPU. No multi-node placement,
MIG/MPS configuration, authentication between agents sharing an account, arbitrary
webhooks, automatic model calls, or automatic command retries. Different projects
may use the same names: IDs and event cursors carry identity. The queue offers
facts and blocking waits; a separate opted-in host integration owns chat wakeups.
