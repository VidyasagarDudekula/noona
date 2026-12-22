"""Runs inside its own systemd cgroup, independently of the queue daemon."""
import json
import os
from pathlib import Path
import subprocess
import time
from .backend import atomic_json


def run(home, identifier):
    root = Path(home) / "jobs" / identifier
    manifest = json.loads((root / "manifest.json").read_text())
    started = time.time()
    result = dict(started=started, exit_code=127, error=None)
    count = 0
    limit = manifest["log_bytes"]
    try:
        with (root / "output.log").open("ab", buffering=0) as log:
            env = manifest["env"]
            env.update(GPUQ_JOB_ID=identifier, GPUQ_HOME=str(home))
            if manifest["gpu"] == 0:
                env["CUDA_VISIBLE_DEVICES"] = ""
            else:
                env.setdefault("CUDA_VISIBLE_DEVICES", manifest["gpu_uuid"])
                env["GPUQ_GPU_GB"] = f"{manifest.get('gpu_gb', 0):g}"  # the job's GPU memory budget
            child = subprocess.Popen(manifest["argv"], cwd=manifest["cwd"], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            # Free memory pressure from captured environments early.
            manifest.clear()
            while True:
                chunk = child.stdout.read1(65536)
                if not chunk:
                    break
                if count < limit:
                    log.write(chunk[:max(0, limit - count)])
                count += len(chunk)
            child.stdout.close()
            result["exit_code"] = child.wait()
            if count > limit:
                log.write(b"\n[gpuq: log capture limit reached; remaining output discarded]\n")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result.update(ended=time.time(), output_bytes=count, log_truncated=count > limit)
    atomic_json(root / "result.json", result)
    return 0
