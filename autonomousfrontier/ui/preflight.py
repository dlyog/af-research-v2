# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Preflight for the UI service: is the controller ready, and can each execution node take an agent?

Run by `af ui check`; safe to run again at any time.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("AF_WORKSPACE") or Path.cwd()).resolve()   # the workspace (af.json)


def show(rows):
    for status, item, detail in rows:
        print(f"  {status:5} {item:14} {detail}")
    ready = all(s != "FAIL" for s, _, _ in rows)
    print(f"  => {'ready' if ready else 'NOT ready'}\n")
    return ready


def controller() -> bool:
    print(f"controller ({platform.node()})")
    rows = [("ok", "python", f"{platform.python_version()} at {sys.executable}")]
    try:
        from importlib.metadata import version
        import flask  # noqa: F401
        import waitress  # noqa: F401
        rows.append(("ok", "web server", f"flask {version('flask')}, waitress {version('waitress')}"))
    except ImportError as e:
        rows.append(("FAIL", "web server", f"{e}; reinstall: pip install autonomousfrontier"))
    rows.append(("ok" if shutil.which("ssh") else "FAIL", "ssh", shutil.which("ssh") or "not found"))
    sudo = subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0
    rows.append(("ok" if sudo else "warn", "sudo", "passwordless" if sudo else
                 "needs a password; only needed for GPU power and temperature on this Mac"))
    try:
        from autonomousfrontier.cli import Project
        p = Project(ROOT)
        n = len(p.nodes())
        rows.append(("ok", "af.json", f"{n} execution node(s), one per host"))
        rows.append(("ok", "database", f"{p.db_path.name} {'present' if p.db_path.exists() else 'created on first run'}"))
    except SystemExit as e:
        rows.append(("FAIL", "af.json", str(e.code)))
        p = None
    port = int(os.environ.get("AF_UI_PORT", "8770"))
    with socket.socket() as s:
        free = s.connect_ex(("127.0.0.1", port)) != 0
    rows.append(("ok", "port", f"127.0.0.1:{port} " + ("free" if free else "in use (the service may already be running)")))
    ready = show(rows)
    return ready and p is not None


def nodes() -> None:
    from autonomousfrontier import agents
    from autonomousfrontier.cli import Project
    p = Project(ROOT)
    for name in p.nodes():
        node = p.node(name)
        hw = f"{node.type}/{node.subtype}" if node.subtype else node.type
        print(f"{name} ({hw}) on {node.ssh or 'this machine'}")
        show(agents.check(node))


def main() -> int:
    if not controller():
        return 1
    nodes()
    print("next: af ui start, then open http://127.0.0.1:8770 "
          "(install agents from the page, or with af <node> agent install)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
