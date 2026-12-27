import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import uuid

from . import __version__
from . import features
from .policy import ACTIVE, TERMINAL

GUIDE = """Noona agent contract (same Linux account, any repository)
1. Use noona submit or noona run for GPU work and substantial CPU/RAM work.
2. Declare CPU + cache GiB (--gb) and CPU cores (--cpus). GPU work must ask for the
   GPU: --gpu-share 1..100 (an admission hint, not a GPU quota) or --isolation gpu,
   and declare its GPU memory with --gpu-gb (the job sees it as NOONA_GPU_GB).
   Without --gpu-share or --isolation gpu the job gets no GPU: CUDA is hidden from it.
3. Use --exclusive (host isolation) for bandwidth or timing measurements.
   --isolation gpu allows CPU jobs alongside it; shared permits co-runners.
4. Supply --project, --owner, --session so results route to the right consumer.
5. --max-min defaults to 180 minutes. --max-min 0 is unlimited, but such a job
   cannot backfill ahead of a reserved job. Timeouts kill the whole job cgroup.
6. Save the immutable job ID. Use wait ID or filtered events, not repeated model turns.
   events --project P --owner O --session S --after CURSOR --follow is durable JSONL.
   Save seq after handling an event; replay is at least once. Deduplicate by seq.
7. Jobs survive client disconnect/daemon restart. Ctrl-C detaches; cancel ID stops.
   Do not cancel another owner's work. A failed command is never retried automatically.
8. --after ID runs only after success. --key KEY deduplicates an identical submission.
9. Use timings only when measurement_valid is true in the receipt. null (None): a shared job, never
   protected from company. false: something disturbed it, see interference.
   Exit 78 means the command succeeded but an exclusive measurement was tainted.
10. noona --help lists what noona can find out about a job or a model. noona report ID shows
   the result again, with --json as numbers. Quote a result with its limits.
11. To claim that B is faster than A, do not compare two timings: run
   noona duel --gpu-share N --gpu-gb G --json -- COMMAND_A -- COMMAND_B
   and quote its "text". Exit 0 verdict, 3 not settled, 4 a run failed, 5 still running,
   78 disturbed. A verdict is about speed; --must-match checks that both did the same work.
These are resource/lifecycle rules. The queue does not judge workload content.
A waiting CLI can signal completion to its caller; waking a chat needs host support.
"""


def rpc(home, request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(40)
        try:
            client.connect(str(Path(home) / "queue.sock"))
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise type(exc)(exc.errno, "the queue is not running (systemctl --user status noona.service; "
                            "not installed yet: bin/noona install). No answer at", str(Path(home) / "queue.sock")) from None
        client.sendall(json.dumps(request).encode() + b"\n")
        with client.makefile("rb") as stream:
            response = json.loads(stream.readline())
    if not response["ok"]:
        raise ValueError(response["error"])
    return response["data"]


def read_rpc(home, request):
    # Read-only waits reconnect across a daemon restart without resubmitting work.
    deadline = time.monotonic() + 30
    while True:
        try:
            return rpc(home, request)
        except (OSError, json.JSONDecodeError):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


DEFAULT_GB = 12
NO_GPU = "no GPU requested: CUDA is hidden from this job; use --gpu-share N for GPU work"


def gpu_request(args, isolation):
    """Returns (share, notices). A job gets the GPU only when it asks for it."""
    if args.cpu_only and args.gpu_share is not None:
        raise ValueError("--cpu-only and --gpu-share contradict each other; choose one")
    if args.gpu_gb is not None and (args.cpu_only or (args.gpu_share is None and isolation != "gpu")):
        raise ValueError("--gpu-gb needs a GPU job: add --gpu-share N")
    if args.gpu_share is not None:
        return args.gpu_share, []
    if args.cpu_only:
        return 0, []
    if isolation == "gpu":
        return 50, []  # GPU isolation is a GPU job; 50 was the share it always had
    if isolation == "host":
        raise ValueError("an exclusive (host) job must say --gpu-share N for a GPU benchmark "
                         "or --cpu-only for a CPU one")
    return 0, [NO_GPU]


def exit_status(job):
    code = job["exit_code"]
    if code == 0 and job["measurement_valid"] is False:
        return 78
    if code is None:
        return 125
    return min(255, 128 - code if code < 0 else code)


def pump_log(home, identifier, offset):
    path = Path(home) / "jobs" / identifier / "output.log"
    try:
        with path.open("rb") as stream:
            stream.seek(offset)
            while chunk := stream.read(65536):
                sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            return stream.tell()
    except FileNotFoundError:
        return offset


def follow_job(home, identifier, stream):
    """Blocks until the job has ended, passing its output on if asked to. Returns its final record."""
    job = read_rpc(home, dict(op="get", id=identifier))
    identifier = job["id"]
    offset, told = 0, None
    while job["state"] not in TERMINAL:
        if stream:
            offset = pump_log(home, identifier, offset)
            why = re.sub(r"[0-9.]+", "", job.get("reason") or "")  # a countdown in it is not a new reason
            if job["state"] == "queued" and why not in ("", "queued", told):
                print(f"[noona] waiting: {job['reason']}", file=sys.stderr)
                told = why
        job = read_rpc(home, dict(op="wait", id=identifier, timeout=1 if stream else 25))
    if stream:
        pump_log(home, identifier, offset)
    return job


def show_report(home, job, json_output):
    """What the features found in this job, in words or as numbers."""
    found, lines, code = features.findings(home, job)
    if not found:
        raise ValueError(f"nothing found for {job['id']} ({job['state']}: {job['reason']}); see noona logs {job['id']}")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(json.dumps(found) if json_output else "\n".join(lines))
    return code


def show_result(home, name, job, json_output):
    """The end of `noona replay ...`: the result of the job that has just ended, or why there is none."""
    report = features.result(home, name, job)
    if report is None:
        print(f"noona: no result: the job {job['state']}, {job['reason']}; see noona logs {job['id']}", file=sys.stderr)
        return exit_status(job) or 125
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(json.dumps(report) if json_output else report["text"])
    return report["exit_code"]


def feature_command(args, home):
    """Checks the options of a feature and returns what its job will run. May fill in job options that were not given."""
    feature = features.load(args.action)
    if args.command and not feature.COMMAND:
        raise ValueError(f"noona {args.action} takes no command after --")
    if feature.COMMAND and not args.command:
        raise ValueError(f"what is to be run? noona {args.action} [options] -- {feature.COMMAND}")
    spec = feature.prepare(args, lambda identifier: read_rpc(home, dict(op="get", id=identifier)))
    return features.job_command(args.action, features.user_python(args.python, feature.NEEDS), spec, args.command)


def wait_job(home, identifier, stream=False, json_output=False, notices=()):
    job = follow_job(home, identifier, stream)
    if json_output:
        print(json.dumps(dict(job, notices=list(notices)) if notices else job))
    else:
        print(f"[noona] DONE {job['name']} id={identifier} state={job['state']} "
              f"exit={job['exit_code']} measurement_valid={job['measurement_valid']} "
              f"reason={job['reason']}", file=sys.stderr if stream else sys.stdout)
        if job.get("left_running"):
            print("[noona] the command ended but left programs running; they were stopped. Let the command wait for them",
                  file=sys.stderr)
        peak, asked = job.get("gpu_peak_gb"), job.get("gpu_gb") or 0
        if peak and asked > 1.25 * peak + 0.5:
            print(f"[noona] highest GPU memory sampled: {peak:g} of the {asked:g} GiB it reserved. A smaller --gpu-gb lets "
                  "more jobs run beside it, but it is read every 2 s: a shorter peak is not in it, so leave room", file=sys.stderr)
    return exit_status(job)


def default_session():
    """Agents have to name themselves; a person who types the command need not."""
    return os.environ.get("NOONA_SESSION") or ("terminal" if sys.stdin and sys.stdin.isatty() else "")


def job_options(p):
    """What every job can say about itself, whether it is a command of the user or a feature of noona."""
    p.add_argument("--name", default="job")
    p.add_argument("--owner", default=os.environ.get("NOONA_OWNER", os.environ.get("USER", "local")))
    p.add_argument("--session", default=default_session(), help="which chat, script or person this job belongs to "
                   "(default: NOONA_SESSION, or 'terminal' for a command typed in one)")
    p.add_argument("--project", default=os.environ.get("NOONA_PROJECT", str(Path.cwd())))
    p.add_argument("--gb", type=float, default=None, help=f"peak CPU + cache memory in GiB (default {DEFAULT_GB}; GPU memory: --gpu-gb)")
    p.add_argument("--cpus", type=float, default=None, help="CPU limit (default 4, or all a smaller machine offers)")
    p.add_argument("--gpu-share", type=float, default=None, help="ask for the GPU: admission share 1..100 (default: no GPU)")
    p.add_argument("--gpu-gb", type=float, default=None, help="GPU memory in GiB a GPU job will use (required with --gpu-share)")
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--max-min", type=float, default=180, help="hard runtime limit in minutes (default %(default)s); 0 is unlimited")
    p.add_argument("--isolation", choices=["shared", "gpu", "host"], default="shared", help="default: %(default)s")
    p.add_argument("--exclusive", action="store_true", help="alias for host isolation")
    p.add_argument("--after", action="append", default=[], metavar="JOB_ID")
    p.add_argument("--key", help="idempotency key for retrying this exact submission")
    p.add_argument("--json", action="store_true")


def parse(argv):
    """The command line as options. What stands behind the first -- of a feature is somebody else's command, also when it
    looks like options of ours, so it is set aside first. (submit and run take everything after their options as it is.)"""
    words, p, first = list(argv), parser(), 0
    while first < len(words) and words[first].startswith("-"):
        first += 2 if words[first] == "--home" else 1
    if words[first:first + 1] and words[first] in (*features.COMMANDS, "feature-run"):
        middle = words.index("--") if "--" in words else len(words)
        args = p.parse_args(words[:middle])
        args.command = words[middle + 1:]
        return p, args
    if words[first:first + 1] == ["blackbox"]:  # has options of its own, see blackbox.main
        args = p.parse_args(words[:first + 1])
        args.command = words[first + 1:]
        return p, args
    return p, p.parse_args(words)


def usage(name, feature, p):
    """One line without the many options every job has."""
    words = [f"[{a.metavar} ...]" if a.nargs == "*" else a.metavar for a in p._actions if not a.option_strings]
    return " ".join(["noona", name, *words, "[options]", *(["--", feature.COMMAND] if feature.COMMAND else [])])


def parser():
    root = argparse.ArgumentParser(description="Deterministic single-host GPU/CPU job queue")
    root.add_argument("--version", action="version", version=__version__)
    root.add_argument("--home", default=os.environ.get("NOONA_HOME", str(Path.home() / ".local/state/noona")))
    sub = root.add_subparsers(dest="action", metavar="COMMAND")
    for name in ("submit", "run"):
        p = sub.add_parser(name, help="queue a command" if name == "submit" else "queue a command and wait for it")
        job_options(p)
        p.add_argument("--eyetest", action="store_true",
                       help="PyTorch: show what the model can and cannot see (future tokens, padding, other rows, pixels)")
        p.add_argument("--insights", action="store_true",
                       help="Hugging Face language models: show what is wasted, each finding proven by running it (minutes of GPU time)")
        p.add_argument("--receipts", action="store_true",
                       help="vLLM servers: keep a receipt of every answer, so that noona replay and noona why can compute it again")
        p.add_argument("command", nargs=argparse.REMAINDER)
    for name in features.COMMANDS:
        feature = features.load(name)
        p = sub.add_parser(name, help=feature.HELP, description=feature.HELP)
        job_options(p)
        p.add_argument("--python", help="the Python of your model's environment (default: the active one)"
                       if feature.NEEDS else argparse.SUPPRESS)
        feature.arguments(p)
        p.usage = p.usage or usage(name, feature, p)
        p.set_defaults(name=name, **feature.DEFAULTS)
    for name in ("status", "history", "log", "doctor"):
        p = sub.add_parser(name)
        p.add_argument("--json", action="store_true")
        if name in ("history", "log"):
            p.add_argument("limit", type=int, nargs="?", default=20)
    p = sub.add_parser("wait")
    p.add_argument("ids", nargs="+")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("report", help="show again what a feature found in a job")
    p.add_argument("id")
    p.add_argument("--json", action="store_true")
    for name in ("cancel", "explain"):
        p = sub.add_parser(name)
        p.add_argument("id")
    p = sub.add_parser("logs")
    p.add_argument("id")
    p.add_argument("--follow", action="store_true")
    p = sub.add_parser("events")
    for flag in ("owner", "session", "project", "job-id"):
        p.add_argument("--" + flag)
    p.add_argument("--after", type=int, default=0)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--once-terminal", action="store_true")
    for name in ("pause", "resume", "guide", "daemon"):
        sub.add_parser(name)
    p = sub.add_parser("install", help="install or update noona for this account and start its service")
    p.add_argument("--blackbox", action="store_true", help="also record the machine's state every second, to explain a crash later")
    sub.add_parser("blackbox", add_help=False, help="what happened before the machine went down? noona blackbox --last-boot")
    p = sub.add_parser("dashboard", help="a web page of the GPU and the queue; `noona dashboard off` takes it down")
    p.add_argument("off", nargs="?", choices=["off"], help="take it down")
    p.add_argument("--public", action="store_true", help="for a server without ssh: listen on all addresses, behind a key in the link")
    p.add_argument("--port", type=int, help="the port to use (default: 7667 or the next free one)")
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("release", help="lift safe mode and every quarantine (asks first unless --yes)")
    p.add_argument("--yes", action="store_true", help="for the owner only: do not ask; the release is recorded with who sent it")
    p = sub.add_parser("feature-run")
    p.add_argument("feature", choices=features.COMMANDS)
    p.add_argument("spec")
    p = sub.add_parser("worker")
    p.add_argument("id")
    return root


def confirm_release(home, yes):
    """X4: show what a release lifts and ask, unless --yes. Without a terminal it refuses rather
    than wait. N6: the refusal does not show the way around it: lifting safe mode is the owner's
    decision, so an unattended caller (an agent) is told to stop and ask the owner. --yes is for the
    owner and is documented in `noona release --help`; the daemon records who sent any release."""
    status = rpc(home, dict(op="status"))
    safe = status.get("safe_mode")
    quarantined = status.get("quarantined") or []
    if safe:
        print(f"SAFE MODE since {time.ctime(safe['since'])}: {safe['reason']}", file=sys.stderr)
    else:
        print("Safe mode is off.", file=sys.stderr)
    for q in quarantined:
        print(f"  quarantined {q['id'][:12]} {q['name']} ({q['state']}): {q['why']}", file=sys.stderr)
    if yes:
        return True
    if not sys.stdin.isatty():
        print("noona: not released. Lifting safe mode is the owner's decision: the host went down while a "
              "job ran. If you are an agent, stop here and ask the owner; do not release it yourself.",
              file=sys.stderr)
        return False
    answer = input(f"Release safe mode and {len(quarantined)} quarantined job(s)? [y/N] ")
    if answer.strip().lower() in ("y", "yes"):
        return True
    print("noona: not released", file=sys.stderr)
    return False


def called_by_the_old_name():
    """Noona was called gpuq. Its command stays as a link (see install.py), with the labels that scripts set for it."""
    for name in ("OWNER", "SESSION", "PROJECT"):
        if f"GPUQ_{name}" in os.environ:
            os.environ.setdefault(f"NOONA_{name}", os.environ[f"GPUQ_{name}"])
    print("[noona] gpuq is now called noona; this command still works", file=sys.stderr)


def main(argv=None):
    if argv is None and Path(sys.argv[0]).name == "gpuq":
        called_by_the_old_name()
    p, args = parse(sys.argv[1:] if argv is None else argv)
    home = str(Path(args.home).expanduser().resolve())
    try:
        if args.action is None:
            p.print_help()
            return 0
        if args.action == "guide":
            print(GUIDE)
            return 0
        if args.action == "daemon":
            from .daemon import serve
            serve(home)
            return 0
        if args.action == "dashboard":
            from .dashboard import command as dashboard
            return dashboard(args, home)
        if args.action == "blackbox":
            from .blackbox import main as blackbox
            return blackbox(["--ring", str(Path(home) / "blackbox.ring"), "--heartbeat", str(Path(home) / "heartbeat.json"),
                             *args.command])
        if args.action == "worker":
            from .worker import run
            return run(home, args.id)
        if args.action == "install":
            from .install import install
            install(home, args.blackbox)
            return 0
        if args.action == "feature-run":
            return features.run_in_job(home, args.feature, json.loads(args.spec), args.command)
        if args.action in ("submit", "run", *features.COMMANDS):
            if args.action in features.COMMANDS:
                command = feature_command(args, home)
            else:
                command = args.command[1:] if args.command[:1] == ["--"] else args.command
            isolation = "host" if args.exclusive else args.isolation
            if not command:
                p.error("provide a command after --")
            looks = [look for look in features.LOOKS if getattr(args, look, False)]
            gpu, notices = gpu_request(args, isolation)
            request = dict(op="submit", name=args.name, owner=args.owner, session=args.session,
                           project=args.project, cwd=str(Path.cwd()), argv=command, env=features.look_environment(dict(os.environ), looks),
                           gb=DEFAULT_GB if args.gb is None else args.gb, gpu_gb=args.gpu_gb, cpus=args.cpus, gpu=gpu, isolation=isolation,
                           max_seconds=args.max_min * 60, after=args.after, key=args.key or uuid.uuid4().hex,
                           notices=notices)
            try:
                job = rpc(home, request)
            except (OSError, json.JSONDecodeError):
                print(f"[noona] no answer, so the job may or may not be queued. Repeat the same command with --key "
                      f"{request['key']}: it is never queued twice", file=sys.stderr)
                raise
            if job.get("repeated"):
                print(f"[noona] this --key was used before: nothing new was queued. Job {job['id']} is {job['state']}; "
                      "use a new --key to run it again", file=sys.stderr)
            hint = job.get("size_hint")
            if hint:
                print(f"[noona] the last {hint['runs']} good runs of this command used at most {hint['highest_gb']:g} GiB of GPU "
                      f"memory; --gpu-gb {hint['gpu_gb']:g} might do and lets more jobs run beside it. It is read every 2 s: a shorter "
                      "peak (a validation step, a checkpoint) is not in it. Keep yours if that is possible, or if this run "
                      "is bigger (data, batch size, model)", file=sys.stderr)
            for notice in notices:
                print(f"[noona] {notice}", file=sys.stderr)
            if args.action == "submit":
                print(json.dumps(dict(job, notices=notices)) if args.json else job["id"])
                return 0
            print(f"[noona] submitted {job['id']} ({job['name']}); Ctrl-C detaches", file=sys.stderr)
            if args.action in features.COMMANDS:
                return show_result(home, args.action, follow_job(home, job["id"], stream=not args.json), args.json)
            return wait_job(home, job["id"], stream=not args.json, json_output=args.json, notices=notices)
        if args.action == "wait":
            code = 0
            for identifier in args.ids:
                current = wait_job(home, identifier, json_output=args.json)
                code = code or current
            return code
        if args.action == "report":
            return show_report(home, read_rpc(home, dict(op="get", id=args.id)), args.json)
        if args.action in ("explain", "cancel"):
            print(json.dumps(rpc(home, dict(op="get" if args.action == "explain" else "cancel", id=args.id)), indent=2))
            return 0
        if args.action == "logs":
            job = read_rpc(home, dict(op="get", id=args.id))
            offset = 0
            while True:
                offset = pump_log(home, job["id"], offset)
                if not args.follow or job["state"] in TERMINAL:
                    break
                job = read_rpc(home, dict(op="wait", id=job["id"], timeout=1))
            return 0
        if args.action == "release" and not confirm_release(home, args.yes):
            return 1
        if args.action in ("pause", "resume", "release"):
            print(json.dumps(rpc(home, dict(op=args.action))))
            return 0
        if args.action == "events":
            cursor = args.after
            while True:
                events = read_rpc(home, dict(op="events", after=cursor, owner=args.owner,
                                  session=args.session, project=args.project, job_id=args.job_id,
                                  timeout=25 if args.follow or args.once_terminal else 0))
                for event in events:
                    print(json.dumps(event), flush=True)
                    cursor = event["seq"]
                    if args.once_terminal and event["terminal"]:
                        return 0
                if not args.follow and not args.once_terminal and len(events) < 256:
                    return 0
        status = rpc(home, dict(op="status", history=args.action in ("history", "log"),
                                limit=getattr(args, "limit", 20)))
        if args.action == "doctor":
            print(json.dumps(status if args.json else {k: v for k, v in status.items() if k != "jobs"}, indent=2))
            trouble = [x for x in ((status.get("telemetry") or {}).get("gpu_error"), status.get("limits_error"), status.get("error"),
                                   (status.get("safe_mode") or {}).get("reason")) if x]
            print("noona: " + ("NOT READY for GPU jobs: " + "; ".join(trouble) if trouble else
                               "ready" + (", but paused: noona resume" if status["paused"] else "")), file=sys.stderr)
            return 1 if trouble else 0
        if args.json:
            print(json.dumps(status, indent=2))
        else:
            terminal = args.action in ("history", "log")
            jobs = [j for j in status["jobs"] if (j["state"] in TERMINAL) == terminal]
            if terminal:
                jobs = jobs[-max(1, args.limit):]
            print(f"{'ID':12} {'STATE':10} {'GiB':>6} {'CPU':>5} {'GPU':>5} {'MODE':6} NAME / PROJECT / OWNER")
            for j in jobs:
                print(f"{j['id'][:12]} {j['state']:10} {j['gb']:6g} {j['cpus']:5g} {j['gpu']:5g} "
                      f"{j['isolation']:6} {j['name']} / {j['project']} / {j['owner']}")
                if j["state"] == "queued":
                    print(f"  {j['reason']}")
                for flag in j.get("flags") or []:
                    print(f"  FLAG: {flag}")
            if not jobs:
                print("(none)")
            elif any(j["gpu"] == 0 for j in jobs):
                print("GPU 0 = no GPU requested: CUDA is hidden from those jobs.")
            if status["legacy"]:
                print(f"Legacy queue: {len(status['legacy'])} live tickets; new admissions held.")
            if status["paused"]:
                print("Admissions paused.")
            if status.get("safe_mode"):
                safe = status["safe_mode"]
                print(f"SAFE MODE since {time.ctime(safe['since'])}: {safe['reason']}")
                for q in status.get("quarantined", []):
                    print(f"  quarantined {q['id'][:12]} {q['name']} ({q['state']}): {q['why']}")
                print(f"  {safe['release']}")
            for warning in status.get("warnings", []):
                print(f"Warning: {warning['warning']}")
            for item in status.get("config_ignored") or []:
                print(f"Config ignored: {item['key']}={item['value']!r}: {item['why']}")
            if status["error"]:
                print(f"Admission held: {status['error']}")
        return 0
    except KeyboardInterrupt:
        print("\n[noona] detached; submitted jobs continue. Use noona cancel ID to stop one.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"noona: {exc}", file=sys.stderr)
        return 2
