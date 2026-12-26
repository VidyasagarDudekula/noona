"""`noona dashboard`: a web page on this machine that shows the card and the queue. It only reads.

Up: a service of the systemd user manager if that outlives the terminal (lingering), else a detached process. One per
--home: whoever holds the lock of <home>/dashboard.lock is the one that is up."""
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

from .. import __version__, install
from ..backend import atomic_json
from . import where

UNIT = "noona-dashboard.service"
DEFAULT_HOME = Path.home() / ".local/state/noona"
UNIT_TEXT = """[Unit]
Description=Noona dashboard: a read-only web page of the GPU and the queue

[Service]
Type=exec
ExecStart={python} {entry} --home {home} dashboard --serve
Restart=always
RestartSec=5
Nice=10
UMask=0077

[Install]
WantedBy=default.target
"""


def own_entry():
    """The noona to start. An installed release is started through the launcher, which a new release moves along."""
    entry = Path(__file__).resolve().parents[2] / "bin/noona"
    if entry.is_relative_to(Path.home() / ".local/share/noona/releases"):
        return str(Path.home() / ".local/bin/noona")
    return str(entry)


def read_state(home):
    try:
        return json.loads((Path(home) / "dashboard.json").read_text())
    except (OSError, ValueError):
        return {}


def write_state(home, state):
    atomic_json(Path(home) / "dashboard.json", state)  # 0600: it holds the key


def lock(home):
    """The open lock file if nobody holds it, else None."""
    stream = open(Path(home) / "dashboard.lock", "a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        return None
    return stream


def running(home):
    held = lock(home)
    if held:
        held.close()
    return held is None


def has_service(home):
    """Can a user service keep it up? Only for the usual state folder, and only if services outlive the terminal."""
    if Path(home).resolve() != DEFAULT_HOME.resolve():
        return False
    try:
        linger = subprocess.run(["loginctl", "show-user", str(os.getuid()), "--property=Linger"], capture_output=True, text=True, timeout=10)
        manager = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return linger.stdout.strip() == "Linger=yes" and manager.returncode == 0


def unit_file():
    return Path.home() / ".config/systemd/user" / UNIT


def spawn(home, entry):
    """A process of its own session, which the end of the terminal does not reach."""
    log = os.open(Path(home) / "dashboard.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        subprocess.Popen([sys.executable, entry, "--home", str(home), "dashboard", "--serve"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, cwd="/", start_new_session=True)
    finally:
        os.close(log)


def start(home, entry):
    """Starts it as the state file says and waits until it listens. A start that fails leaves nothing behind: no service
    that tries again for ever, and nothing that `noona install` would switch on."""
    try:
        return launch(home, entry)
    except BaseException:
        port = read_state(home).get("port")
        stop(home)
        write_state(home, dict(on=False, port=port))
        raise


def launch(home, entry):
    """Returns the state the new process wrote."""
    service = has_service(home)
    if service:
        try:
            install.write_unit(UNIT, UNIT_TEXT, Path(home) / "dashboard.service.previous", python=sys.executable, entry=entry, home=home)
            install.systemctl("daemon-reload")
            install.systemctl("enable", UNIT)
            install.systemctl("restart", UNIT)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"noona: no user service ({exc}); starting a plain process instead", file=sys.stderr)
            service = False
    if not service:
        spawn(home, entry)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        state = read_state(home)
        if state.get("pid") and running(home):
            return dict(state, service=service)
        if state.get("error"):
            break
        time.sleep(0.05)
    raise RuntimeError(f"the dashboard did not start: {read_state(home).get('error') or f'see {home}/dashboard.log'}")


def stop(home):
    """Takes down whatever is up for this state folder."""
    if unit_file().exists() and Path(home).resolve() == DEFAULT_HOME.resolve():
        subprocess.run(["systemctl", "--user", "disable", "--now", UNIT], capture_output=True)
        unit_file().unlink()
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True)
    pid = read_state(home).get("pid")
    if not running(home):
        return
    if pid is None:  # one that could not start and is on its way out has not said who it is
        deadline = time.monotonic() + 10
        while running(home) and time.monotonic() < deadline:
            time.sleep(0.05)
        pid = read_state(home).get("pid")
    for kind, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 3)):
        try:  # the lock is held, and the process of that number still looks like ours: a reused number is not touched
            if b"--serve" not in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"):
                break
            os.kill(pid, kind)
        except (OSError, TypeError):
            break
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if not running(home):
                return
            time.sleep(0.05)
    if running(home):
        raise RuntimeError(f"the dashboard (process {pid}) did not stop")


def up(home, public=False, port=None, entry=None):
    """`noona dashboard`: makes sure it is up as asked for, and returns what to print."""
    if os.environ.get("NOONA_JOB_ID"):
        raise ValueError("this is a job of the queue: a dashboard started here would be stopped with it. Run it outside")
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    entry = entry or own_entry()
    env, state = where.environment(), read_state(home)
    release = [__version__, os.path.realpath(entry)]
    same = state.get("public") == public and port in (None, state.get("port")) and state.get("release") == release
    if running(home) and same:
        state["service"] = unit_file().exists() and home.resolve() == DEFAULT_HOME.resolve()
    else:
        previous = state.get("port")
        stop(home)
        write_state(home, dict(on=True, public=public, port=port or previous, fixed=port is not None,
                               key=state.get("key") or secrets.token_urlsafe(16), release=release))
        state = start(home, entry)
    after_reboot = bool(state.get("service"))
    return where.message(state["port"], state["key"], public, after_reboot, env)


def down(home):
    home = Path(home)
    was = running(home) or bool(read_state(home).get("on"))
    if was:
        stop(home)
        # the key goes with it: the next --public link is a new one. The port stays.
        write_state(home, dict(on=False, port=read_state(home).get("port")))
    return "Noona dashboard is off." if was else "Noona dashboard was not up."


def move(home, entry):
    """After `noona install`: a dashboard that is switched on goes on with the new release."""
    state = read_state(home)
    if not state.get("on"):
        return
    try:
        stop(home)
        write_state(home, dict(state, pid=None, error=None, release=[__version__, os.path.realpath(entry)]))
        start(home, str(entry))
        print(f"The dashboard now runs the new release on port {read_state(home).get('port')}.")
    except (OSError, RuntimeError) as exc:
        print(f"noona: the dashboard did not move to the new release: {exc}. Run noona dashboard", file=sys.stderr)


def serve(home):
    """The process itself (`dashboard --serve`): until SIGTERM."""
    from . import data, sampler, server
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    held = lock(home)
    for _ in range(100):  # the one before may still be on its way out
        if held:
            break
        time.sleep(0.1)
        held = lock(home)
    if not held:
        raise RuntimeError("another dashboard is up for this state folder")
    state = read_state(home)
    public = bool(state.get("public"))
    env = where.environment()
    asked = state.get("port")
    ports = [asked] if state.get("fixed") and asked else where.candidates(env, public, asked)
    shown = data.Data(home)
    server.be_gentle(shown)
    cards = sampler.Sampler(home, where.in_container(env), shown.status)
    app = server.App(shown, cards, state.get("key") or secrets.token_urlsafe(16))
    done = []
    for kind in (signal.SIGTERM, signal.SIGINT):
        signal.signal(kind, lambda *_: done.append(True))
    try:
        port = app.start(public, ports)
    except OSError as exc:
        write_state(home, dict(state, pid=None, error=str(exc)))
        raise
    write_state(home, dict(state, on=True, port=port, key=app.key, pid=os.getpid(), error=None))
    print(f"listening on port {port}", flush=True)
    while not done:
        time.sleep(1)  # not signal.pause(): a signal just before it would be lost
    app.close()
    return 0


def command(args, home):
    if args.serve:
        return serve(home)
    if args.off == "off":
        print(down(home))
    else:
        print(up(home, args.public, args.port))
    return 0
