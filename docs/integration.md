# Agent integration contract, v1

Use `noona` from PATH. Do not copy the scheduler into each repository. Set stable
project and owner labels and a unique resumable session ID, either with explicit
flags or `NOONA_PROJECT`, `NOONA_OWNER`, `NOONA_SESSION`. The queue never discovers
agent identity from private app state.

Submission fields:

| CLI field | Meaning |
| --- | --- |
| `--project` | Fairness grouping and event routing; default is current absolute directory. |
| `--owner`, `--session` | Caller-provided routing labels. |
| `--gb` | Peak CPU + cache GiB, positive. A GPU job declares its GPU memory separately with `--gpu-gb`. |
| `--gpu-gb` | Peak GPU memory in GiB, required for a GPU job. Count the CUDA context too (0.3-0.6 GiB more than PyTorch reports). With a card that has its own memory (x86 hosts) the jobs' GPU memory is read per process: jobs start together when what they declare fits the card, and the job record keeps the most seen (`gpu_peak_gb`). Where GPU memory is host RAM (Arm hosts such as DGX Spark) that reading is not used, and shared GPU jobs load one at a time: the next starts once the last has been seen to take about 80 % of this, or after 10 minutes. What a job declares but never takes stays reserved, so declare what it really uses. |
| `--cpus` | Positive CPU core equivalents; cgroup quota, not pinning. |
| `--gpu-share` | 0–100 cooperative GPU admission units. Without it a job gets no GPU (CUDA hidden), except `--isolation gpu`, which means 50; `--exclusive` needs it or `--cpu-only`. |
| `--cpu-only` | GPU share zero, CUDA visibility disabled. |
| `--isolation shared\|gpu\|host` | Sharing/measurement scope. |
| `--exclusive` | Host isolation compatibility alias. |
| `--max-min` | Hard runtime bound, zero means unlimited. |
| `--after ID` | Repeatable success dependency. |
| `--key KEY` | Idempotency key; identical fields/environment must match. |

Always retain the immutable ID returned by `submit`, including across chat
compaction. Use `explain ID` for its full receipt and `wait ID --json` to block
until terminal. `run --json` outputs the terminal JSON receipt and leaves command
output in `logs ID`; ordinary `run` streams command output and writes queue
messages to stderr. `status --json` includes unfinished jobs; `history --json`
includes recent terminal jobs (default 20, maximum 1000).

Example completion event (extra fields may be added):

```json
{"seq":42,"id":"0123456789abcdef0123456789abcdef","name":"train","project":"demo","owner":"agent-one","session":"task-123","state":"succeeded","exit_code":0,"reason":"command exited","measurement_valid":true,"kind":"completed","time":1797350000.0,"terminal":true}
```

Consumers should filter `events --project P --owner O --session S --after N
--follow`, handle terminal events, and then persist the sequence. Delivery is at
least once across consumer crashes. There is no queue-side ACK or inbox: the
consumer owns its cursor and deduplication. Each independent subscriber has its
own cursor. Use an exact ID with `--job-id` for one job. Sequence numbers may have
gaps because filters hide unrelated events. Unfiltered subscriptions are an
explicit opt-in to all job metadata under the account.

The queue does not send a message to an agent, create a new chat, wake a model,
execute notification scripts, or broadcast results. A host can attach a background
`wait` command to its own task-completion mechanism. A messaging adapter can
consume filtered events and enqueue a concise notification in the matching
session's mailbox. A model is not needed to perform either action.

Client disconnect does not cancel a submitted job. A failed submission connection
can have an uncertain outcome; retry with the same explicit `--key` and identical
submission/environment, or inspect status before submitting again. Names resolve
only if unambiguous across retained history; scripts must use IDs.

During migration, legacy jobs keep their original waits and receipts. New Noona
cannot `wait` on an old ticket/name. Wait using the original already-running client
or inspect its retained log/receipt. All future submissions should use `noona` from PATH.
