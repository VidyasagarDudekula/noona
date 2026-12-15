"""Install an immutable release, a PATH entry and a user service."""
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def install(state_home):
    source = Path(__file__).resolve().parent.parent
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    root = Path.home() / ".local/share/gpuq"
    release = root / "releases" / stamp
    release.mkdir(parents=True, mode=0o700)
    shutil.copy2(source / "gpuq.py", release / "gpuq.py")
    shutil.copytree(source / "gpuqueue", release / "gpuqueue", ignore=shutil.ignore_patterns("__pycache__"))
    entry = release / "gpuq.py"
    entry.chmod(0o755)
    bindir = Path.home() / ".local/bin"
    bindir.mkdir(parents=True, exist_ok=True)
    target = bindir / "gpuq"
    backup = root / ("previous-launcher-" + stamp)
    if target.is_symlink():
        backup.symlink_to(os.readlink(target))
    elif target.exists():
        shutil.copy2(target, backup)
    temporary = bindir / (".gpuq-" + stamp)
    temporary.symlink_to(entry)
    unitdir = Path.home() / ".config/systemd/user"
    unitdir.mkdir(parents=True, exist_ok=True)
    unit = unitdir / "gpuq.service"
    if unit.exists():
        shutil.copy2(unit, root / ("previous-service-" + stamp))
    def quote(value):
        return json.dumps(str(value).replace("%", "%%"))
    service = """[Unit]
Description=Local resource-aware GPU job queue

[Service]
Type=exec
ExecStart={python} {entry} --home {home} daemon
Restart=on-failure
RestartSec=2
UMask=0077

[Install]
WantedBy=default.target
""".format(python=quote(sys.executable), entry=quote(entry), home=quote(state_home))
    pending_unit = unit.with_suffix(".service.tmp")
    pending_unit.write_text(service)
    os.replace(pending_unit, unit)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "gpuq.service"], check=True)
    subprocess.run(["systemctl", "--user", "restart", "gpuq.service"], check=True)
    from .cli import rpc
    deadline = time.monotonic() + 10
    while True:
        try:
            rpc(state_home, dict(op="status"))
            break
        except (OSError, ValueError):
            if time.monotonic() >= deadline:
                temporary.unlink(missing_ok=True)
                raise RuntimeError("queue did not become ready; previous PATH launcher retained; inspect journalctl --user -u gpuq.service")
            time.sleep(0.2)
    os.replace(temporary, target)
    print(f"Installed {target} -> {entry}\nState: {state_home}\nPrevious launcher: {backup}")
    print("Use gpuq doctor and gpuq guide. Existing job services survive queue restarts.")
