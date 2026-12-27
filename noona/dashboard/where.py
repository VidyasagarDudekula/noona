"""Where are we (desktop, ssh server, rented container), which ports can be reached from outside, and what to tell the user."""
import os
from pathlib import Path
import re
import socket

DEFAULT_PORT = 7667


def read_environment(path, separator):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return {}
    found = {}
    for part in text.split(separator):
        name, equals, value = part.strip().partition("=")
        if equals:
            found[name.removeprefix("export ").strip()] = value.strip().strip("\"'")
    return found


def environment(env=None, init="/proc/1/environ", file="/etc/environment"):
    """The environment with what a rented container was started with: ssh sessions there often do not have it."""
    return {**read_environment(file, "\n"), **read_environment(init, "\0"), **(os.environ if env is None else env)}


def in_container(env):
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists() or env.get("container"):
        return True
    try:
        return bool(re.search(r"docker|kubepods|containerd|lxc", Path("/proc/1/cgroup").read_text()))
    except OSError:
        return False


def on_vast(env):
    return any(name in env for name in ("VAST_TCP_PORT_22", "VAST_CONTAINERLABEL"))


def mapped_ports(env):
    """{port inside: port outside} of a Vast instance. Only these can be reached from outside. A "port" from 70000 up
    asks Vast for an identity map: a random port that is the same inside and outside, the one the variable holds."""
    found = {}
    for name, value in env.items():
        match = re.fullmatch(r"VAST_TCP_PORT_(\d+)", name)
        if match and value.isdigit() and int(match[1]) not in (22, 8080):
            found[int(value) if int(match[1]) >= 70000 else int(match[1])] = int(value)
    return found


def candidates(env, public, port):
    """Ports to try, best first. port: the one of last time, so that the address stays the same."""
    wanted = [port or DEFAULT_PORT, *range(DEFAULT_PORT, DEFAULT_PORT + 20), 0]
    if public and on_vast(env):
        mapped = sorted(mapped_ports(env))
        wanted = [*([port] if port in mapped else []), *mapped, *wanted]
    return list(dict.fromkeys(wanted))


def own_address():
    """The address other machines would use, as far as this one knows it. No packet is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
        except OSError:
            return socket.gethostname()


def message(port, key, public, after_reboot, env):
    """What `noona dashboard` prints. after_reboot: will it come back by itself?"""
    ssh = any(env.get(name) for name in ("SSH_CONNECTION", "SSH_TTY"))
    headless = ssh or not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))
    vast, container = on_vast(env), in_container(env)
    first = ["Noona dashboard:", *public_links(port, key, env)] if public else [f"Noona dashboard: http://localhost:{port}"]
    lines = [*first,
             "Stays up if this terminal closes. " + ("Returns after a reboot." if after_reboot else "Does not return after a reboot."),
             "Stop: noona dashboard off"]
    if public:
        lines += ["", "Anyone with this link can look, commands and logs too. Plain http: the network on the way can read it."]
    elif headless or vast:
        lines += ["", f"From your computer, add to your usual ssh command:  -L {port}:localhost:{port}",
                  f"then open http://localhost:{port}"]
        if vast and env.get("VAST_TCP_PORT_22") and env.get("PUBLIC_IPADDR"):
            lines.append(f"  ssh -p {env['VAST_TCP_PORT_22']} root@{env['PUBLIC_IPADDR']} -L {port}:localhost:{port}")
        if not container:
            lines.append("No ssh? noona dashboard --public")
    if vast and not after_reboot:
        lines.append("After the instance restarts, run: noona dashboard" + (" --public" if public else ""))
    if container and not public:
        lines.append(f"Behind a tunnel or proxy to http://localhost:{port}, open it with ?key={key}")
    return "\n".join(lines)


def public_links(port, key, env):
    if on_vast(env):
        outside = mapped_ports(env).get(port)
        if outside and env.get("PUBLIC_IPADDR"):
            return [f"  http://{env['PUBLIC_IPADDR']}:{outside}/?key={key}"]
        return ["This instance has no free open port for it. Reach it through your ssh command:",
                f"  ssh ... -L {port}:localhost:{port}   then http://localhost:{port}/?key={key}",
                f"or add a tunnel to http://localhost:{port} in the Instance Portal and append /?key={key}"]
    if env.get("RUNPOD_POD_ID"):
        return [f"  https://{env['RUNPOD_POD_ID']}-{port}.proxy.runpod.net/?key={key}",
                f"  (the pod must list {port} under its HTTP ports)"]
    return [f"  http://{own_address()}:{port}/?key={key}",
            "  (if that is a private address, use the server's public one; the firewall must let the port through)"]
