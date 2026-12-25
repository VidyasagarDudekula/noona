# Is it really faster? `noona duel`

```sh
noona duel --gpu-share 100 --gpu-gb 8 --must-match 'loss=(\S+)' --metric 'tok/s: ([0-9.]+)' \
  -- python train.py -- python train.py --compile
```

Two timings do not show that B beats A: machines drift, warm up and get disturbed. A duel reserves the host, runs
both commands in pairs whose order a coin decides, and stops by itself once the answer is settled. The result is
`A` or `B` is faster (by how much, and within what limits), `SAME` (with `--same-within PERCENT`), or not settled.

It judges the time of a whole run, start-up included, unless `--metric` names a number the commands print. There is
no verdict if a run fails, if the queue saw anything else use the GPU or too much CPU, if `--must-match` shows that both did
not do the same work, or if one side wins the typical pair but loses on average. Work a command leaves in the
background counts as its time; a program it leaves running for more than 10 s ends the duel. `--json` gives
every pair and the seed of the order; `noona report ID` shows a result again. Exit status: 0 verdict, 3 not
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
