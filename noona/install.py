"""Install an immutable release, a PATH entry and the user services."""
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

# Conflicts=: two queues would hand out the same GPU twice, and Noona was called gpuq before (see Switch).
QUEUE_UNIT = """[Unit]
Description=Noona: local resource-aware GPU job queue
Conflicts=gpuq.service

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
Description=Noona black box: records the last minutes before a crash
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


def need_user_manager():
    """Before anything is written: without it the queue cannot start."""
    try:
        found = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, text=True, timeout=20)
        why = "" if found.returncode == 0 else found.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        found, why = None, str(exc)
    if found is None or found.returncode:
        raise RuntimeError(f"the queue needs a systemd user manager, and here none answers ({why}). Nothing was installed. Most "
                           "containers have none (rent a virtual machine instead); WSL needs systemd=true in /etc/wsl.conf; after "
                           "su or sudo, log in directly. noona dashboard works without it")


def lingers():
    try:
        told = subprocess.run(["loginctl", "show-user", str(os.getuid()), "--property=Linger"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return True  # unknown: no false alarm
    return (told.stdout or "").strip() != "Linger=no"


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
    (release / "bin").mkdir(parents=True, mode=0o700)
    shutil.copy2(source / "bin/noona", release / "bin/noona")
    shutil.copytree(source / "noona", release / "noona", ignore=shutil.ignore_patterns("__pycache__"))
    entry = release / "bin/noona"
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
                                   "inspect journalctl --user -u noona.service") from None
            time.sleep(0.2)


def active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def running_jobs(tool):
    listed = subprocess.run(["systemctl", "--user", "list-units", f"{tool}-job-*", "--plain", "--no-legend",
                             "--state=active,activating,deactivating"], check=True, capture_output=True, text=True)
    return [line.split()[0] for line in listed.stdout.splitlines() if line.strip()]


class Switch:
    """Noona was called gpuq until December 2026. The first installation takes over what an installed gpuq has: its queue with
    the history, the settings and whether it is paused, and the owner's systemd settings for its jobs. Never two queues at
    once, never while a job runs, and if Noona does not come up, gpuq is put back as it was."""
    UNITS = ("gpuq.service", "gpuq-blackbox.service")

    def __init__(self, state_home, root, stamp):
        self.units, self.home = Path.home() / ".config/systemd/user", Path(state_home)
        self.kept = root / ("gpuq-" + stamp)  # its unit files
        self.found = [name for name in self.UNITS if (self.units / name).exists()]
        self.queue, self.state, self.settings = "gpuq.service" in self.found, None, []
        self.running = [name for name in self.found if active(name)]
        if self.queue:
            told = re.search(r'--home "([^"]+)"', (self.units / "gpuq.service").read_text())
            self.old = Path(told[1].replace("%%", "%")) if told else Path.home() / ".local/state/gpuq"

    def begin(self, old_policy=Path("/etc/gpuq/policy.json"), policy=Path("/etc/noona/policy.json")):
        if not self.queue:
            return
        if old_policy.exists() and not policy.exists():
            raise RuntimeError(f"the owner's limits are in {old_policy}, where Noona does not look. Nothing was changed. "
                               f"First: sudo cp -rp {old_policy.parent} {policy.parent}")
        try:
            systemctl("stop", *self.found)  # first, so that it cannot start a job while we look
            jobs = running_jobs("gpuq")
            if jobs:
                raise RuntimeError(f"gpuq still runs {len(jobs)} job(s): {', '.join(jobs)}. Nothing was changed, and gpuq goes on. "
                                   "Install Noona when they have ended")
            if (self.old / "queue.sqlite3").exists() and not (self.home / "queue.sqlite3").exists():
                self.home.parent.mkdir(parents=True, exist_ok=True)
                os.rename(self.old, self.home)
                self.state = self.old
            for name in ("gpuq.service.d", "gpuq-.service.d", "gpuq-job-.service.d", "gpuq-blackbox.service.d"):
                target = self.units / name.replace("gpuq", "noona", 1)
                if (self.units / name).is_dir() and not target.exists():
                    self.settings.append(target)
                    shutil.copytree(self.units / name, target)
        except BaseException:
            self.undo()
            raise

    def undo(self):
        if not self.queue:
            return
        if self.state:
            os.rename(self.home, self.state)
        for folder in self.settings:
            shutil.rmtree(folder)
        systemctl("daemon-reload")
        if self.running:
            systemctl("start", *self.running)

    def back_out(self):
        """Noona was started but gives no answer."""
        if not self.queue:
            return
        subprocess.run(["systemctl", "--user", "disable", "--now", "noona.service"])  # fails if it was never set up: all right
        left = running_jobs("noona") + ["noona.service"] * active("noona.service")
        if left:
            raise RuntimeError(f"Noona gave no answer but {', '.join(left)} still runs, so gpuq was not started again: two queues "
                               "would share the GPU. Inspect journalctl --user -u noona.service")
        self.undo()
        print("noona: gpuq is back as it was" + (" and runs again" if self.running else ""), file=sys.stderr)

    def finish(self):
        """Noona answers. The old unit files go out of reach, so that nothing starts the old queue again."""
        if not self.queue:
            return
        systemctl("disable", *self.found)
        self.kept.mkdir()
        for name in self.found:
            os.replace(self.units / name, self.kept / name)
        launcher = Path.home() / ".local/bin/gpuq"
        if os.path.lexists(launcher):
            os.replace(launcher, self.kept / "gpuq")
        systemctl("daemon-reload")
        print(f"Noona has taken over from gpuq. Its unit files and command are kept in {self.kept}")
        if self.state:
            print(f"Its queue, history and settings moved from {self.state} to {self.home}")


def point(link, entry, stamp):
    temporary = link.parent / f".{link.name}-{stamp}"
    temporary.symlink_to(entry)
    os.replace(temporary, link)


def install(state_home, blackbox=False):
    need_user_manager()
    if len(os.fsencode(str(Path(state_home) / "queue.sock"))) > 107:
        raise RuntimeError(f"the path of the state folder is too long for a Unix socket: {state_home}. Nothing was installed. "
                           "Name a shorter one with --home")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    root = Path.home() / ".local/share/noona"
    entry = copy_release(root, stamp)
    values = dict(python=sys.executable, entry=entry, home=state_home)

    bindir = Path.home() / ".local/bin"
    bindir.mkdir(parents=True, exist_ok=True)
    target = bindir / "noona"
    backup = root / ("previous-launcher-" + stamp)
    if target.is_symlink():
        backup.symlink_to(os.readlink(target))
    elif target.exists():
        shutil.copy2(target, backup)

    kept, unit = root / ("previous-service-" + stamp), Path.home() / ".config/systemd/user/noona.service"
    was_up = active("noona.service")
    switch = Switch(state_home, root, stamp)
    switch.begin()
    try:
        write_unit("noona.service", QUEUE_UNIT, kept, **values)
        systemctl("daemon-reload")
        systemctl("enable", "noona.service")
        systemctl("restart", "noona.service")
        wait_until_ready(state_home)
    except BaseException:
        switch.back_out()
        if kept.exists():  # an update that does not come up: the release before it goes on
            os.replace(kept, unit)
            systemctl("daemon-reload")
            systemctl("restart" if was_up else "stop", "noona.service")
            print("noona: the release before this one is back" + (" and runs again" if was_up else ""), file=sys.stderr)
        elif not switch.queue and unit.exists():  # the first installation: nothing stays that would try again for ever
            subprocess.run(["systemctl", "--user", "disable", "--now", "noona.service"])
            unit.unlink()
            systemctl("daemon-reload")
        raise
    switch.finish()

    # Only now, when the new queue answers, does the command on the PATH point to it.
    point(target, entry, stamp)
    if switch.queue:  # scripts that still say gpuq reach the same queue
        point(bindir / "gpuq", entry, stamp)

    recorder = Path.home() / ".config/systemd/user/noona-blackbox.service"
    blackbox = blackbox or "gpuq-blackbox.service" in switch.found
    if blackbox or recorder.exists():  # once switched on, it moves along with every new release
        write_unit(recorder.name, BLACKBOX_UNIT, root / ("previous-blackbox-" + stamp), **values)
        systemctl("daemon-reload")
        systemctl("enable", recorder.name)
        systemctl("restart", recorder.name)

    from .dashboard import move
    move(state_home, target)  # a dashboard that is switched on goes on with this release

    print(f"Installed {target} -> {entry}\nState: {state_home}\nPrevious launcher: {backup}")
    if not lingers():
        print("The queue and its jobs end when you log out. To keep them: sudo loginctl enable-linger $USER")
    print("Use noona doctor and noona guide. Existing job services survive queue restarts.")
    if not (blackbox or recorder.exists()):
        print("The black box, which records the last minutes before a crash, is off: noona install --blackbox switches it on.")
