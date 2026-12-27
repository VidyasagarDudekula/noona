"""Owner limits: built-in defaults, a root-owned system file, and a user file that may only tighten.

load_limits() never falls back silently: every file it ignores,
and every user value it does not apply, is reported in "notes".
"""
import json
import math
import os
from pathlib import Path
import stat as stat_module

SYSTEM_PATH = Path("/etc/noona/policy.json")

# Owner decisions 2026-12-19. None means "not enforced".
DEFAULTS = dict(
    max_job_gpu_gb=80.4,            # GPU memory of one job (util .66 of 121.7 GiB is 80.32)
    max_total_gpu_gb=80.4,          # GPU memory of all running jobs together, shared mode included
    session_required_over_gb=16.0,  # jobs with gb above this, and all GPU jobs, need a session
    max_gpu_job_cpu_gb=None,        # CPU + cache GiB of a GPU job: undecided, needs a measured run
    max_job_gb=None,                # CPU + cache GiB of any job: no owner number
    max_total_gb=None,              # CPU + cache GiB of all running jobs: no owner number
)
# A card with its own memory is limited by its size; the two GPU numbers above are for a GPU that shares host RAM.
# There a job without a session is no danger either: one job cannot take the whole machine down.
SEPARATE_MEMORY_DEFAULTS = dict(DEFAULTS, max_job_gpu_gb=None, max_total_gpu_gb=None, session_required_over_gb=None)


class LimitsError(ValueError):
    pass


def _check_values(data, where, allow_null):
    if not isinstance(data, dict):
        raise LimitsError(f"{where}: must be a JSON object of limits")
    unknown = sorted(set(data) - set(DEFAULTS))
    if unknown:
        raise LimitsError(f"{where}: unknown keys {unknown}; known keys are {sorted(DEFAULTS)}")
    for key, value in data.items():
        if value is None and allow_null:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LimitsError(f"{where}: {key} must be a number of GiB, not {type(value).__name__}"
                              + ("" if allow_null else " (a user file cannot remove a limit)"))
        if not math.isfinite(value) or value < 0:
            raise LimitsError(f"{where}: {key} must be finite and >= 0, not {value}")
    return data


def _read_json(path, where):
    try:
        return json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise LimitsError(f"{where}: malformed JSON: {exc}") from None


def _trusted(path, stat):
    """Returns None if the system file may be trusted, else why not."""
    try:
        parent, info = stat(os.path.dirname(path)), stat(path)
    except FileNotFoundError:
        return "missing"
    except OSError as exc:
        return f"cannot inspect it: {exc}"
    if not stat_module.S_ISREG(info.st_mode):
        return "not a regular file"
    for what, item in (("file", info), ("directory", parent)):
        if item.st_uid != 0:
            return f"its {what} is owned by uid {item.st_uid}, not root"
        if item.st_mode & (stat_module.S_IWGRP | stat_module.S_IWOTH):
            return f"its {what} is writable by group or others (mode {stat_module.S_IMODE(item.st_mode):o})"
    return None


def load_limits(system_path=SYSTEM_PATH, user_path=None, stat=os.lstat, defaults=DEFAULTS):
    """Returns dict(limits=..., source=..., notes=[...]).

    The system file counts only if it and its directory are owned by root and not writable by
    group or others (checked with lstat, so a symlink is refused). The user file may only tighten:
    per key, min(system-or-default, user). Invalid content in either file raises LimitsError.
    """
    limits, source, notes = dict(defaults), {key: "default" for key in defaults}, []
    system_path = str(system_path)
    why = _trusted(system_path, stat)
    if why == "missing":
        notes.append(f"system policy {system_path} not present; built-in defaults apply")
    elif why:
        notes.append(f"system policy {system_path} IGNORED: {why}; built-in defaults apply")
    else:
        try:
            data = _read_json(system_path, f"system policy {system_path}")
        except OSError as exc:
            notes.append(f"system policy {system_path} IGNORED: cannot read it: {exc}; built-in defaults apply")
        else:
            for key, value in _check_values(data, f"system policy {system_path}", allow_null=True).items():
                limits[key], source[key] = value, "system"
    if user_path is not None:
        user_path = str(user_path)
        try:
            data = _read_json(user_path, f"user policy {user_path}")
        except FileNotFoundError:
            data = {}
        for key, value in _check_values(data, f"user policy {user_path}", allow_null=False).items():
            if limits[key] is None or value < limits[key]:
                limits[key], source[key] = value, "user"
            elif value > limits[key]:
                notes.append(f"user policy {user_path}: {key}={value:g} IGNORED; it may only tighten "
                             f"the {source[key]} value {limits[key]:g}")
    return dict(limits=limits, source=source, notes=notes)
