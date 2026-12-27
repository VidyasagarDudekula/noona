# The dashboard

```sh
noona dashboard              # put it up, print the address
noona dashboard off          # take it down
noona dashboard --port 8000  # another port
noona dashboard --public     # for a server you cannot reach by ssh
```

The address is `http://localhost:7667`, or the next free port. It stays the same the next time. Nothing has to be installed first: from a
checkout it is `bin/noona dashboard`.

## What it shows

![First screen](images/dashboard.png)

**Now.** One sentence that says what is going on, and the last 15 minutes, hour, 6 hours or 24 hours as a picture: how busy the card was, its
memory, power and temperature, and under them the jobs on the same time axis. The area under a curve has the colour of a job only while
exactly one GPU job ran; with more than one, nobody can say which one kept the card busy, and it stays grey. Black marks show where the card stood idle
although a job was waiting. If a job holds a good part of the card's memory for two minutes and more and does not use the card, a line on top
says so. Below: every reading of the card beside its limit, who waits and why, the programs on the card, the machine, the
finished jobs. A reading the machine does not report is named as not reported, never shown as 0.

**A job.** Its command, times, the memory it asked for and the most it used, what the card did meanwhile (use, energy, how long the power limit or
heat held the clock back), what Noona found in it, and its output.

| Before: 18 % busy, 149 pictures a second | After: 91 % busy, 799 pictures a second |
| --- | --- |
| ![a training that waits for its data](images/job-loader-slow.png) | ![the same training, its pictures prepared on the card](images/job-loader-fixed.png) |

The same training twice; for this example its loading was made slow on purpose the first time. Nothing was added to the program to see it: the queue ran it, the page shows what the card did meanwhile.

**Found.** Every result of `duel`, `check`, `why` and the others, newest first, each with a picture of its own numbers and the full report.

"Busy" is what NVIDIA calls utilisation: the share of the time in which any program ran on the card. It does not say how much of the chip was used.

## It stays up

Where the systemd user manager outlives your login (`loginctl enable-linger`), the dashboard is a user service: it comes back after a crash and after a
reboot. Everywhere else it is a process of its own that the end of a terminal does not reach, but a reboot does. The command says which one it
is. `noona install` moves a dashboard that is up to the new release.

The queue may be stopped or missing. The page then shows the card and the machine and says that the queue is not running.

## On a rented server (Vast.ai, RunPod and others)

**With ssh**, which is the better way: nothing is opened to the internet. Add this to the ssh command you already use, on your own computer:

```
-L 7667:localhost:7667
```

and open `http://localhost:7667` there. On Vast.ai `noona dashboard` prints the whole ssh line when it knows the address.

**Without ssh:** `noona dashboard --public` listens on all addresses and prints a link with a long random key. There is no login; the link is
the key, and a browser that opened it once remembers it. Two things to know. Whoever has the link sees everything, commands and logs too. And it is
plain http, so the network on the way can read it. `noona dashboard off` makes the old link useless.

A Vast.ai container can only be reached on ports that were asked for when it was rented (`-p 7667:7667` in its docker options). Noona finds such a port
by itself and prints the address from outside; if there is none, it says so. On RunPod the port has to be among the HTTP ports of the pod.

A container has no systemd, so the dashboard ends with the instance: run the command again after a restart, or put it in the start script. The memory
and processors shown are those the container may use, as far as its cgroup says.

## Who may look

Without the key only your own account (or root) on the same machine, asking for `localhost`. Another user of the machine, another website in your
browser and a request that says it comes through a proxy are refused. A proxy that you run yourself under your own account and that hides itself
looks like you: for anything that can be reached from outside use `--public`, where nobody gets in without the key. The page answers questions and has no way to change anything. Keys and passwords in
commands, logs and results are masked where they are recognised (`--api-key ...`, `HF_TOKEN=...`), which is a help and not a guarantee. The environment of a job
is never read.

## What it costs

One `nvidia-smi` process serves all browsers. It is asked every 2 seconds while somebody looks and every 15 seconds otherwise; a hidden tab does not
count as looking. Only named readings are asked for, never the full report of the driver. The history of 24 hours is kept in memory and saved every 5
minutes. The server runs at low priority (nice 10).

Measured on a rented RTX 3060 (3 processor cores, driver 535), six runs without the dashboard and six with somebody looking, in turn:

| | without | somebody looking |
| --- | --- | --- |
| 500 large matrix products | 8.497 s (8.477 to 8.511) | 8.502 s (8.484 to 8.517) |
| 300,000 tiny ones | 3.254 s (3.182 to 3.381) | 3.315 s (3.178 to 3.376) |

The large products take 0.06 % longer, less than the runs differ among themselves. The tiny ones differ by up to 6 % in both directions, so a small cost
there is not excluded. The dashboard and its `nvidia-smi` take 0.17 % of one core when nobody looks and 1.4 % while somebody does, and 40 MB of memory.

## Tested, and not

On that server, on 26 December 2026:

- All 32 named readings against the real driver: it knew every name (this card reports no memory temperature and no margin to its limit), and what it says to
  an unknown one.
- The user service: it came back after `kill -9`, after its `nvidia-smi` was killed, after a new release, and after a reboot with nobody logged in, with its
  history.
- A Docker container made like one of Vast.ai (no systemd, one mapped port, its variables visible only to process 1, 4 GB and 2 processors): it found
  the port and the limits by itself. From outside without the key: refused.
- 23 results of real runs on one page: `duel` (6), `check` (5), `eyetest` (3), `jam` (2), `insights`, `sources`, `dial`, `gate`, `replay`, `why` and receipts.
- Read through an ssh tunnel, in Chromium.

The tests without a GPU are in `tests/test_dashboard.py`.

Not tested: a container rented from Vast.ai or RunPod itself, several real cards, a DGX Spark, drivers after 535, Firefox and Safari.

![Four of the results](images/found.png)

A small model learned to sort customer messages and forgot the capitals of 32 countries, all of which it had known. `dial` found no strength that keeps both, and says so. `gate` then opened for 80 of
80 of its own messages and for 0 of 172 others. `why` found the sentence behind a wrong price. `duel` measured what sixteen texts at once bring.
