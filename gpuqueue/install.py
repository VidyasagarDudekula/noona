"""Install an immutable release, a PATH entry and the user services."""
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

QUEUE_UNIT = """[Unit]
Description=Local resource-aware GPU job queue

[Service]
Type=exec
ExecStart={python} {entry} --home {home} daemon
Restart=on-failure
RestartSec=2
UMask=0077

[Install]
WantedBy=default.target
"""

# No Requires= or After= on the queue, on purpose: the recorder has to go on while the queue is stopped or stuck. It must
# come back whatever ends it, so there is no start limit. Its memory is locked, so that it still records while the machine
# runs out of it, and bounded.
BLACKBOX_UNIT = """[Unit]
Description=gpuq black box: records the last minutes before a crash
StartLimitIntervalSec=0

[Service]
Type=exec
ExecStart={python} {entry} --home {home} blackbox --record --mlock
Restart=always
RestartSec=5
TimeoutStopSec=5
UMask=0077
LimitMEMLOCK=infinity
MemoryMax=128M
MemorySwapMax=0

[Install]
WantedBy=default.target
"""


def quote(value):
    return json.dumps(str(value).replace("%", "%%"))


def systemctl(*words):
    subprocess.run(["systemctl", "--user", *words], check=True)


def write_unit(name, text, backup, **values):
    """Puts a unit file in place in one step and keeps the one that was there."""
    unit = Path.home() / ".config/systemd/user" / name
    unit.parent.mkdir(parents=True, exist_ok=True)
    if unit.exists():
        shutil.copy2(unit, backup)
    pending = unit.with_suffix(".service.tmp")
    pending.write_text(text.format(**{key: quote(value) for key, value in values.items()}))
    os.replace(pending, unit)


def copy_release(root, stamp):
    source = Path(__file__).resolve().parent.parent
    release = root / "releases" / stamp
    release.mkdir(parents=True, mode=0o700)
    shutil.copy2(source / "gpuq.py", release / "gpuq.py")
    shutil.copytree(source / "gpuqueue", release / "gpuqueue", ignore=shutil.ignore_patterns("__pycache__"))
    entry = release / "gpuq.py"
    entry.chmod(0o755)
    return entry


def wait_until_ready(state_home, seconds=10):
    from .cli import rpc
    deadline = time.monotonic() + seconds
    while True:
        try:
            return rpc(state_home, dict(op="status"))
        except (OSError, ValueError):
            if time.monotonic() >= deadline:
                raise RuntimeError("queue did not become ready; previous PATH launcher retained; "
                                   "inspect journalctl --user -u gpuq.service") from None
            time.sleep(0.2)


def install(state_home, blackbox=False):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    root = Path.home() / ".local/share/gpuq"
    entry = copy_release(root, stamp)
    values = dict(python=sys.executable, entry=entry, home=state_home)

    bindir = Path.home() / ".local/bin"
    bindir.mkdir(parents=True, exist_ok=True)
    target = bindir / "gpuq"
    backup = root / ("previous-launcher-" + stamp)
    if target.is_symlink():
        backup.symlink_to(os.readlink(target))
    elif target.exists():
        shutil.copy2(target, backup)

    write_unit("gpuq.service", QUEUE_UNIT, root / ("previous-service-" + stamp), **values)
    systemctl("daemon-reload")
    systemctl("enable", "gpuq.service")
    systemctl("restart", "gpuq.service")
    wait_until_ready(state_home)

    # Only now, when the new queue answers, does the command on the PATH point to it.
    temporary = bindir / (".gpuq-" + stamp)
    temporary.symlink_to(entry)
    os.replace(temporary, target)

    recorder = Path.home() / ".config/systemd/user/gpuq-blackbox.service"
    if blackbox or recorder.exists():  # once switched on, it moves along with every new release
        write_unit(recorder.name, BLACKBOX_UNIT, root / ("previous-blackbox-" + stamp), **values)
        systemctl("daemon-reload")
        systemctl("enable", recorder.name)
        systemctl("restart", recorder.name)

    print(f"Installed {target} -> {entry}\nState: {state_home}\nPrevious launcher: {backup}")
    print("Use gpuq doctor and gpuq guide. Existing job services survive queue restarts.")
    if not (blackbox or recorder.exists()):
        print("The black box, which records the last minutes before a crash, is off: gpuq install --blackbox switches it on.")
