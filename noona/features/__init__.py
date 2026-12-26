"""What noona can find out about a job or a model. One file per feature, two kinds.

LOOKS are flags of `noona run` and `noona submit`. Their code, in inside/, is loaded into the user's own unchanged
program (see inside/sitecustomize.py) and writes what it finds into the job's folder.

COMMANDS are commands of their own: `noona duel ...`. Each one is an ordinary job, so it waits for its turn, declares its
memory and can be cancelled like any other. Its module has this shape, and nothing outside knows more about it:

    HELP                         one line for `noona --help`
    NEEDS                        packages the user's Python must have; () means that noona's own Python is enough
    DEFAULTS                     other defaults for the usual job options, e.g. dict(max_min=60)
    COMMAND                      what stands after --, for the usage line; "" if the feature takes no command
    arguments(parser)            its own options
    prepare(args, find) -> spec  in the terminal: check everything that can be checked before waiting in the queue, make
                                 paths absolute, return plain JSON data. May fill in job options that are still None.
                                 find(ID) gives the record of an earlier job. The command after -- is args.command.
    run(spec, command, save) -> exit status
                                 in the job, with the user's Python. save(report) keeps plain JSON data; it may be called
                                 again and again, the last one counts. Heavy imports belong in here.
    final(report, job) -> report with "text" (the result in plain words) and "exit_code", after the job has ended

Exit status, the same everywhere: 0 the good answer (faster, every bit the same, cause found, nothing wrong), 3 it ran and
the answer is another one, 4 it could not be tested and the text says why, 5 the job is still running. Anything else is a
failure of the job itself.

`noona report ID` shows the result of either kind again, with the same exit status. For that a look has FILE (its name in the
job's folder), read(path), tell(data) -> lines and status(data).
"""
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ..policy import TERMINAL

GOOD, OTHER, CANNOT, RUNNING = 0, 3, 4, 5  # exit status, see above
COMMANDS = ("duel", "replay", "why", "check", "dial", "sources", "gate", "jam", "preview")
LOOKS = ("eyetest", "insights", "receipts")
INSIDE = Path(__file__).resolve().parent / "inside"
ENTRY = Path(__file__).resolve().parents[2] / "bin/noona"


def load(name):
    if name not in COMMANDS:
        raise ValueError(f"unknown feature {name!r}")
    return importlib.import_module(f"{__name__}.{name}")


def job_folder(home, identifier):
    return Path(home) / "jobs" / identifier


def look_environment(env, looks):
    """The environment of a job that is to be looked into: its Python finds inside/ first."""
    if not looks:
        return env
    path = str(INSIDE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return dict(env, NOONA_LOOK=",".join(looks), PYTHONPATH=path)


def user_python(wanted, needs):
    """The Python a feature runs with. One that needs PyTorch or vLLM takes the one of the active environment.
    Asking it for the packages now takes a moment; finding out after an hour in the queue would not be nice."""
    if not needs:
        return sys.executable
    python = shutil.which(wanted or "python") or (None if wanted else shutil.which("python3"))
    if python is None:
        raise ValueError(f"no Python called {wanted or 'python'!r} here; name one with --python")
    code = f"import sys, importlib.util as u; print(*[n for n in {list(needs)!r} if u.find_spec(n) is None]); sys.exit(sys.version_info < (3, 10))"
    try:
        done = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"{python} does not start: {exc}") from None
    if done.returncode or done.stdout.strip():
        what = f"has no {', '.join(done.stdout.split())}" if done.stdout.strip() else "is older than 3.10 or does not start"
        raise ValueError(f"{python} {what}; activate the environment of your model, or name its Python with --python")
    return python


def job_command(name, python, spec, command=()):
    """What the job of a feature runs: noona itself, with that feature's run()."""
    return [python, str(ENTRY), "feature-run", name, json.dumps(spec), "--", *command]


def run_in_job(home, name, spec, command):
    """The other end of job_command, inside the job."""
    from ..backend import atomic_json
    identifier = os.environ["NOONA_JOB_ID"]
    path = job_folder(home, identifier) / f"{name}.json"
    try:
        return load(name).run(spec, command, lambda report: atomic_json(path, report))
    finally:
        # The result itself is not printed here: the job's receipt, which can still overrule it, comes after the job.
        print(f"\nThe {name} job has ended. Its result: noona report {identifier}", flush=True)


def result(home, name, job):
    """The finished report of a feature's job, or None if it left none. The job has the last word: a good result does not
    count if the job was stopped or failed after it had been saved."""
    try:
        report = json.loads((job_folder(home, job["id"]) / f"{name}.json").read_text())
    except FileNotFoundError:
        return None
    report = load(name).final(report, job)
    if report["exit_code"] == GOOD and job["state"] not in TERMINAL:
        report["exit_code"] = RUNNING
    elif report["exit_code"] == GOOD and job["state"] != "succeeded":
        report["text"] = f"NOT FINISHED, the job {job['state']}: {job['reason']}. Until then:\n{report['text']}"
        report["exit_code"] = CANNOT
    return report


def findings(home, job):
    """Everything features left in a job's folder: ({feature: data}, lines of text, exit status). Of several the worst."""
    folder, found, lines, codes = job_folder(home, job["id"]), {}, [], []
    for name in COMMANDS:
        report = result(home, name, job)
        if report is not None:
            found[name] = report
            lines.append(report["text"])
            codes.append(report["exit_code"])
    for look in LOOKS:
        module = importlib.import_module(f"{__name__}.inside.noona_{look}")
        if (folder / module.FILE).exists():
            found[look] = module.read(folder / module.FILE)
            lines += module.tell(found[look])
            # What a look has seen stays true if the program fails later, and a server is meant to be cancelled one day.
            codes.append(module.status(found[look]) if job["state"] in TERMINAL else RUNNING)
    return found, lines, max(codes, default=CANNOT)
