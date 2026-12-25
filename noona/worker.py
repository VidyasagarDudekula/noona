"""Runs inside its own systemd cgroup, independently of the queue daemon."""
import json
import os
from pathlib import Path
import select
import subprocess
import time
from .backend import atomic_json, sync_directory

RECEIPT_BYTES = 4096
LEFTOVER_SECONDS = 30.0  # how long programs the command left behind may keep the job open after it ended


def write_result(root, result):
    """Overwrites the receipt's space, which was taken when the job started: that works on a full disk too."""
    data = json.dumps(result).encode()
    with (root / "result.reserve").open("r+b", buffering=0) as stream:
        stream.write(data.ljust(RECEIPT_BYTES))
        os.fsync(stream.fileno())
    os.replace(root / "result.reserve", root / "result.json")
    sync_directory(root)


def run(home, identifier):
    root = Path(home) / "jobs" / identifier
    manifest = json.loads((root / "manifest.json").read_text())
    started = time.time()
    result = dict(started=started, exit_code=127, error=None)
    count = 0
    limit = manifest["log_bytes"]
    log_error = None
    try:
        with (root / "result.reserve").open("wb", buffering=0) as stream:  # no room for a receipt: do not even start
            stream.write(b"\0" * RECEIPT_BYTES)
            os.fsync(stream.fileno())
        with (root / "output.log").open("ab", buffering=0) as log:
            env = manifest["env"]
            env.update(NOONA_JOB_ID=identifier, NOONA_HOME=str(home))
            env.setdefault("PYTHONUNBUFFERED", "1")  # else Python holds its output back and the job looks silent
            if manifest["gpu"] == 0:
                env["CUDA_VISIBLE_DEVICES"] = ""
            else:
                # noona only works on a machine with one card, so 0 is that card. Not its long name (GPU-...): vLLM up to
                # 0.9.2 reads this as a number and does not start with a name.
                env.setdefault("CUDA_VISIBLE_DEVICES", "0")
                env["NOONA_GPU_GB"] = f"{manifest.get('gpu_gb', 0):g}"  # the job's GPU memory budget
                # These two take most of the card at their start, whatever they need, and the neighbour then
                # runs out of memory. Whoever wants that, or sets a fraction, sets the variable: it is kept.
                if "XLA_PYTHON_CLIENT_MEM_FRACTION" not in env and "XLA_CLIENT_MEM_FRACTION" not in env:
                    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
                env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
            child = subprocess.Popen(manifest["argv"], cwd=manifest["cwd"], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            # Free memory pressure from captured environments early.
            manifest.clear()
            pipe, give_up = child.stdout.fileno(), None
            while True:
                if give_up is None and child.poll() is not None:
                    give_up = time.monotonic() + LEFTOVER_SECONDS
                if give_up is not None and time.monotonic() >= give_up:
                    # A program it left behind still holds the output. Waiting for it would keep the job's
                    # memory reserved up to the time limit; the daemon stops the leftovers with the service.
                    result["left_running"] = True
                    break
                if not select.select([pipe], [], [], 1.0)[0]:
                    continue
                chunk = os.read(pipe, 65536)
                if not chunk:
                    break
                if count < limit and log_error is None:
                    try:
                        rest = memoryview(chunk)[:max(0, limit - count)]
                        while rest:  # a raw write may take only a part
                            rest = rest[log.write(rest):]
                    except OSError as exc:  # a full disk costs the rest of the log, not the job
                        log_error = f"{type(exc).__name__}: {exc}"
                count += len(chunk)
            child.stdout.close()
            result["exit_code"] = child.wait()
            if result.get("left_running") and log_error is None:
                log.write(b"\n[noona: the command ended but left programs running; they are stopped]\n")
            if count > limit and log_error is None:
                log.write(b"\n[noona: log capture limit reached; remaining output discarded]\n")
            try:
                os.fsync(log.fileno())  # the receipt says the job ended: its output must be there after a power cut
            except OSError as exc:
                log_error = log_error or f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(ended=time.time(), output_bytes=count, log_truncated=count > limit or log_error is not None)
    if log_error:
        result["log_error"] = log_error
    result["error"] = result["error"] and result["error"][:1000]
    if (root / "result.reserve").exists():
        write_result(root, result)
    else:
        atomic_json(root / "result.json", result)
    return 0
