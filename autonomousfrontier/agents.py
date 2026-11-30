# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Install, start, stop and reach the node agent (agent/) on each execution node.

Used by the controller service in ui/; the CLI reaches these through that service's API.
The agent listens on 127.0.0.1 on its node. For a remote node the controller opens an SSH
tunnel (local port -> node's 127.0.0.1:AGENT_PORT), so no network port is ever opened.
"""
from __future__ import annotations

import json
import shlex
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

AGENT_PORT = 8771
AGENT_DIR = ".af-agent"
# For pgrep/pkill: the brackets match the literal path but not this pattern's own text, so a
# shell running the command never matches itself.
AGENT_PROC = "[.]af-agent/agent[.]py"
_tunnels: dict = {}
_tunnel_lock = threading.Lock()


def _agent_files(root: Path) -> list[Path]:
    here = Path(__file__).resolve().parent / "node_agent"   # shipped inside the package
    return [here / "agent.py", here / "telemetry.py"]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def local_port(node) -> int:
    """The controller-side port that reaches this node's agent (opening a tunnel if needed)."""
    if not node.ssh:
        return AGENT_PORT
    with _tunnel_lock:
        return _open_tunnel(node)


def _open_tunnel(node) -> int:
    t = _tunnels.get(node.name)
    if t and t["proc"].poll() is None:
        return t["port"]
    port = _free_port()
    proc = subprocess.Popen(["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
                             "-o", "ServerAliveInterval=15", "-L", f"{port}:127.0.0.1:{AGENT_PORT}", node.ssh],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _tunnels[node.name] = {"proc": proc, "port": port}
    for _ in range(40):  # wait for the tunnel to accept connections
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            if proc.poll() is not None:
                break
            time.sleep(0.25)
    return port


def close_tunnels() -> None:
    for t in _tunnels.values():
        t["proc"].terminate()
    _tunnels.clear()


def call(node, path: str, timeout: float = 5):
    """GET a path from the node's agent; returns parsed JSON, or raises OSError if unreachable."""
    url = f"http://127.0.0.1:{local_port(node)}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def status(node) -> dict:
    if not node.reachable():
        return {"node": node.name, "agent": "offline", "detail": "node unreachable"}
    try:
        h = call(node, "/health", timeout=3)
        return {"node": node.name, "agent": "running", **h}
    except (OSError, ValueError):
        installed = node.sh(f"test -f {shlex.quote(node.dir)}/{AGENT_DIR}/agent.py && echo yes || true",
                            check=False).strip() == "yes"
        return {"node": node.name, "agent": "stopped" if installed else "not installed"}


def check(node) -> list[tuple[str, str, str]]:
    """Can an agent be installed here? (status, item, detail) rows, like `af check`."""
    rows = []
    if not node.reachable():
        return [("FAIL", "ssh" if node.ssh else "local", "not reachable")]
    rows.append(("ok", "ssh" if node.ssh else "local", node.ssh or "this machine"))
    d = shlex.quote(node.dir)
    probe = (f"mkdir -p {d} && test -w {d} && echo writable; "
             f"python3 -c 'import sys; print(\"python\", sys.version.split()[0])'; "
             f"for t in nvidia-smi neuron-monitor ioreg; do command -v $t >/dev/null && echo tool $t; done; "
             f"test -x /opt/aws/neuron/bin/neuron-monitor && echo tool neuron-monitor; "
             f"sudo -n true 2>/dev/null && echo sudo yes || echo sudo no; "
             f"(echo > /dev/tcp/127.0.0.1/{AGENT_PORT}) 2>/dev/null && echo port busy || echo port free; "
             f"pgrep -f '{AGENT_PROC}' >/dev/null && echo agent running || true")
    out = node.sh(f"bash -c {shlex.quote(probe)}", check=False)
    lines = out.splitlines()
    rows.append(("ok" if "writable" in lines else "FAIL", "path", node.dir))
    py = next((l.split()[1] for l in lines if l.startswith("python ")), None)
    rows.append(("ok" if py else "FAIL", "python3", py or "not found"))
    tools = {l.split()[1] for l in lines if l.startswith("tool ")}
    need = {"cuda": "nvidia-smi", "neuron": "neuron-monitor", "mps": "ioreg"}.get(node.type)
    if need:
        rows.append(("ok" if need in tools else "FAIL", "metrics tool", need + ("" if need in tools else " not found")))
    sudo = "sudo yes" in lines
    if node.type == "mps":
        rows.append(("ok" if sudo else "warn", "sudo",
                     "passwordless: GPU power and temperature available" if sudo else
                     "needs a password: GPU power and temperature unavailable "
                     "(allow with: <user> ALL=(root) NOPASSWD: /usr/bin/powermetrics)"))
    running = "agent running" in lines
    if running:
        rows.append(("ok", "agent", "already running"))
    else:
        rows.append(("ok" if "port free" in lines else "FAIL", "port", f"127.0.0.1:{AGENT_PORT} "
                     + ("free" if "port free" in lines else "in use by another program")))
    return rows


SERVICE = "af-agent"                        # systemd unit name on Linux
LAUNCHD_LABEL = "ai.dlyog.af-agent"         # launchd label on macOS


def _q(x: str) -> str:
    return shlex.quote(x)


def _platform(node) -> str:
    """'linux-sudo' (systemd system service), 'macos' (launchd user agent) or 'linux-user' (no sudo)."""
    out = node.sh("uname -s; sudo -n true 2>/dev/null && echo sudo", check=False).split()
    if out and out[0] == "Darwin":
        return "macos"
    return "linux-sudo" if "sudo" in out else "linux-user"


def _service_files(node, python: str) -> dict:
    """Desired service definition for this node, by platform."""
    d = f"{node.dir}/{AGENT_DIR}"
    args = [python, f"{d}/agent.py", "--root", node.dir, "--port", str(AGENT_PORT), "--kind", node.type]
    user = node.sh("id -un").strip()
    unit = (f"[Unit]\nDescription=AutonomousFrontier node agent\nAfter=network.target\n\n"
            f"[Service]\nUser={user}\nWorkingDirectory={node.dir}\nExecStart={' '.join(_q(a) for a in args)}\n"
            f"Restart=always\nRestartSec=3\nStandardOutput=append:{d}/agent.log\n"
            f"StandardError=append:{d}/agent.log\n\n[Install]\nWantedBy=multi-user.target\n")
    plist = ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
             '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0"><dict>\n'
             f"<key>Label</key><string>{LAUNCHD_LABEL}</string>\n<key>ProgramArguments</key><array>"
             + "".join(f"<string>{a}</string>" for a in args) + "</array>\n"
             f"<key>WorkingDirectory</key><string>{node.dir}</string>\n"
             "<key>KeepAlive</key><true/>\n<key>RunAtLoad</key><true/>\n"
             f"<key>StandardOutPath</key><string>{d}/agent.log</string>\n"
             f"<key>StandardErrorPath</key><string>{d}/agent.log</string>\n</dict></plist>\n")
    return {"unit": unit, "plist": plist}


def _write_if_changed(node, path: str, content: str, sudo: bool = False) -> bool:
    """Make the file at `path` hold `content`; True if it had to change."""
    current = node.sh(f"{'sudo -n ' if sudo else ''}cat {_q(path)} 2>/dev/null || true", check=False)
    if current == content:
        return False
    write = f"sudo -n tee {_q(path)} > /dev/null" if sudo else f"cat > {_q(path)}"
    node.sh(f"{'sudo -n ' if sudo else ''}mkdir -p {_q(str(Path(path).parent))} && {write}", stdin=content)
    return True


def _service(node, plat: str, action: str) -> str:
    uid = node.sh("id -u").strip() if plat == "macos" else ""
    plist = f"$HOME/Library/LaunchAgents/{LAUNCHD_LABEL}.plist"
    cmds = {
        ("linux-sudo", "start"): f"sudo -n systemctl daemon-reload && sudo -n systemctl enable --now {SERVICE}",
        ("linux-sudo", "restart"): f"sudo -n systemctl daemon-reload && sudo -n systemctl restart {SERVICE}",
        ("linux-sudo", "stop"): f"sudo -n systemctl stop {SERVICE} 2>/dev/null || true",
        ("linux-sudo", "remove"): f"sudo -n systemctl disable --now {SERVICE} 2>/dev/null; "
                                  f"sudo -n rm -f /etc/systemd/system/{SERVICE}.service; sudo -n systemctl daemon-reload",
        ("linux-sudo", "active"): f"systemctl is-active {SERVICE} 2>/dev/null || true",
        ("macos", "start"): f"launchctl print gui/{uid}/{LAUNCHD_LABEL} >/dev/null 2>&1 || "
                            f"launchctl bootstrap gui/{uid} {plist}",
        ("macos", "restart"): f"launchctl bootout gui/{uid}/{LAUNCHD_LABEL} 2>/dev/null; sleep 1; "
                              f"launchctl bootstrap gui/{uid} {plist}",
        ("macos", "stop"): f"launchctl bootout gui/{uid}/{LAUNCHD_LABEL} 2>/dev/null || true",
        ("macos", "remove"): f"launchctl bootout gui/{uid}/{LAUNCHD_LABEL} 2>/dev/null; rm -f {plist}",
        ("macos", "active"): f"launchctl print gui/{uid}/{LAUNCHD_LABEL} >/dev/null 2>&1 && echo active || true",
    }
    if plat == "linux-user":  # no sudo: run in the background with a pid file (not restarted at boot)
        d, root = _q(f"{node.dir}/{AGENT_DIR}"), _q(node.dir)
        cmds.update({
            ("linux-user", "start"): f"(test -f {d}/pid && kill -0 $(cat {d}/pid) 2>/dev/null) || "
                                     f"{{ cd {root}; nohup python3 {d}/agent.py --root {root} --port {AGENT_PORT} "
                                     f"--kind {node.type} >> {d}/agent.log 2>&1 < /dev/null & echo $! > {d}/pid; }}",
            ("linux-user", "stop"): f"test -f {d}/pid && kill $(cat {d}/pid) 2>/dev/null; rm -f {d}/pid; true",
            ("linux-user", "active"): f"test -f {d}/pid && kill -0 $(cat {d}/pid) 2>/dev/null && echo active || true",
        })
        cmds[("linux-user", "restart")] = cmds[("linux-user", "stop")] + "; sleep 1; " + cmds[("linux-user", "start")]
        cmds[("linux-user", "remove")] = cmds[("linux-user", "stop")]
    return node.sh(cmds[(plat, action)], check=False)


def apply(node, desired: str = "present") -> dict:
    """Bring the node's agent to the desired state, changing only what differs (idempotent).

    Returns {"node", "state", "changes": [(item, "ok"|"changed", detail)], ...status}."""
    if not node.reachable():
        raise RuntimeError(f"{node.name} is not reachable")
    plat = _platform(node)
    d = f"{node.dir}/{AGENT_DIR}"
    changes = []
    if desired == "absent":
        was = _service(node, plat, "active").strip() == "active"
        _service(node, plat, "remove")
        changes.append(("service", "changed" if was else "ok", "stopped and removed" if was else "not present"))
        existed = node.sh(f"test -d {_q(d)} && echo yes || true", check=False).strip() == "yes"
        node.sh(f"rm -rf {_q(d)}", check=False)
        changes.append(("files", "changed" if existed else "ok", f"{d} removed" if existed else "not present"))
        t = _tunnels.pop(node.name, None)
        if t:
            t["proc"].terminate()
        return {"node": node.name, "platform": plat, "changes": changes, **status(node)}

    python = node.sh("command -v python3", check=False).strip() or "python3"
    files_changed = False
    for f in _agent_files(node.root):
        changed = _write_if_changed(node, f"{d}/{f.name}", f.read_text())
        files_changed |= changed
        changes.append((f.name, "changed" if changed else "ok", f"{d}/{f.name}"))
    node.sh(f"touch {_q(node.dir)}/.af-node", check=False)  # marks an af execution path (for cleanup)
    # One agent serves every workspace on this node: register this one's path, and keep the path
    # the installed service watched before (another workspace) registered too.
    previous = node.sh(f"sed -n 's/.* --root \\([^ ]*\\) .*/\\1/p' /etc/systemd/system/{SERVICE}.service "
                       f"2>/dev/null | head -1", check=False).strip().strip("'")
    for path in dict.fromkeys(p for p in (node.dir, previous) if p):
        node.sh(f"mkdir -p ~/.config/autonomousfrontier && f=~/.config/autonomousfrontier/roots && "
                f"(grep -qxF {_q(path)} $f 2>/dev/null || echo {_q(path)} >> $f)", check=False)
    defs = _service_files(node, python)
    if plat == "linux-sudo":
        unit_changed = _write_if_changed(node, f"/etc/systemd/system/{SERVICE}.service", defs["unit"], sudo=True)
        changes.append(("systemd unit", "changed" if unit_changed else "ok", f"/etc/systemd/system/{SERVICE}.service"))
    elif plat == "macos":
        home = node.sh("echo $HOME").strip()
        unit_changed = _write_if_changed(node, f"{home}/Library/LaunchAgents/{LAUNCHD_LABEL}.plist", defs["plist"])
        changes.append(("launchd agent", "changed" if unit_changed else "ok",
                        f"~/Library/LaunchAgents/{LAUNCHD_LABEL}.plist"))
    else:
        unit_changed = False
        changes.append(("service", "ok", "no passwordless sudo: background process, not restarted at boot"))
    active = _service(node, plat, "active").strip() == "active"
    if active and (files_changed or unit_changed):
        _service(node, plat, "restart")
        changes.append(("agent", "changed", "restarted with the new version"))
    elif not active:
        _service(node, plat, "start")
        changes.append(("agent", "changed", "started"))
    else:
        changes.append(("agent", "ok", "running"))
    for _ in range(30):  # wait until it answers
        st = status(node)
        if st["agent"] == "running":
            break
        time.sleep(0.5)
    else:
        log = node.sh(f"tail -5 {_q(d)}/agent.log 2>/dev/null", check=False).strip()
        raise RuntimeError(f"agent on {node.name} did not answer: {log or 'no log'}")
    return {"node": node.name, "platform": plat, "changes": changes, **st}


def install(node) -> dict:
    return apply(node, "present")


def uninstall(node) -> dict:
    """Stop the agent service and delete <path>/.af-agent. Runs, models and data stay."""
    return apply(node, "absent")


def start(node) -> dict:
    if status(node)["agent"] == "not installed":
        raise RuntimeError(f"no agent on {node.name}; install it first")
    _service(node, _platform(node), "start")
    time.sleep(1.5)
    return status(node)


def stop(node) -> dict:
    """Stop the agent for now; `apply`/`install` starts it again."""
    _service(node, _platform(node), "stop")
    t = _tunnels.pop(node.name, None)
    if t:
        t["proc"].terminate()
    time.sleep(0.5)
    return status(node)


def _safe_to_delete(node, path: str) -> str | None:
    """Why `path` must not be deleted, or None if it is an af execution path."""
    p = path.rstrip("/")
    home = node.sh("echo $HOME").strip().rstrip("/")
    if p in ("", "/", home) or p.count("/") < 2:
        return f"refusing to delete {path or '/'}: not an af execution path"
    marker = node.sh(f"test -d {_q(p)}/runs -o -f {_q(p)}/.af-node -o -d {_q(p)}/{AGENT_DIR} && echo yes || true",
                     check=False).strip()
    return None if marker == "yes" else f"refusing to delete {path}: it has no af runs, agent or marker"


def cleanup_plan(node, cache_dir: str | None) -> dict:
    """What `cleanup` would delete on the node, with sizes. Deletes nothing."""
    if not node.reachable():
        raise RuntimeError(f"{node.name} is not reachable")
    items = []
    for path, what in [(node.dir, "execution path: runs, models, logs, copied datasets, agent"),
                       (cache_dir, "data cache: downloaded shards and tokenizer")]:
        if not path:
            continue
        path = node.sh(f"p={path}; cd \"$p\" 2>/dev/null && pwd || echo missing", check=False).strip()
        if path == "missing":
            continue
        size = node.sh(f"du -sk {_q(path)} 2>/dev/null | cut -f1", check=False).strip()
        items.append({"path": path, "what": what, "mb": round(int(size or 0) / 1024)})
    warnings = []
    if node.dir.rstrip("/") + "/" in (node.env or ""):
        warnings.append(f"this node's Python environment ({node.env.replace('source ', '')}) is inside "
                        f"{node.dir}; cleaning up deletes it and af will not run on this node until you "
                        f"recreate it or change 'activate' in af.json")
    return {"node": node.name, "items": items, "warnings": warnings}


def cleanup(node, cache_dir: str | None) -> dict:
    """Delete everything af put on the node: agent service, execution path, and the data cache if given."""
    plan = cleanup_plan(node, cache_dir)
    for item in plan["items"]:
        if item["path"].rstrip("/") == node.dir.rstrip("/"):
            reason = _safe_to_delete(node, item["path"])
        else:
            reason = None if "/.cache/" in item["path"] else f"refusing to delete {item['path']}: not a data cache"
        if reason:
            raise RuntimeError(reason)
    plan["agent"] = apply(node, "absent")["changes"]
    for item in plan["items"]:
        node.sh(f"rm -rf {_q(item['path'])}", check=False)
    plan["deleted"] = True
    return plan
