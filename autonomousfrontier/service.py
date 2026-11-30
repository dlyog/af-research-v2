# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Start, stop and inspect the Control Center service (`af ui ...`) for one workspace.

The service is `python -m autonomousfrontier.ui.app`, run with the same interpreter as af, in the
background. Its pid and log live in the workspace: logs/ui.pid and logs/ui.log.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def port() -> int:
    return int(os.environ.get("AF_UI_PORT", "8770"))


def url() -> str:
    return f"http://127.0.0.1:{port()}"


def _files(root: Path) -> tuple[Path, Path]:
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    return logs / "ui.pid", logs / "ui.log"


def pid(root: Path) -> int | None:
    pidf, _ = _files(root)
    try:
        n = int(pidf.read_text())
        os.kill(n, 0)
        return n
    except (OSError, ValueError):
        return None


def serving() -> str | None:
    """The workspace served by the Control Center on the port, or None when nothing answers."""
    try:
        with urllib.request.urlopen(f"{url()}/api/health", timeout=2) as r:
            return json.loads(r.read()).get("workspace") or "a workspace of an older af"
    except (OSError, ValueError):
        return None


def taken_by_other(root: Path) -> str | None:
    """A message if the port is held by the Control Center of another workspace."""
    other = serving()
    if other and other != str(root):
        return (f"port {port()} is used by the Control Center of {other}. Stop it there (af ui stop), "
                f"or give this workspace its own port: AF_UI_PORT={port() + 10} af ui start")
    return None


def start(root: Path) -> tuple[bool, str]:
    if pid(root) and serving() == str(root):
        return True, f"already running (pid {pid(root)}) at {url()}"
    other = taken_by_other(root)
    if other:
        return False, other
    try:
        import flask  # noqa: F401
        import waitress  # noqa: F401
    except ImportError as e:
        return False, f"{e}. The Control Center needs Flask and Waitress: pip install autonomousfrontier"
    pidf, log = _files(root)
    env = dict(os.environ, AF_WORKSPACE=str(root), AF_UI_PORT=str(port()))
    with open(log, "a") as out:
        proc = subprocess.Popen([sys.executable, "-m", "autonomousfrontier.ui.app"], cwd=root, env=env,
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    pidf.write_text(str(proc.pid))
    for _ in range(20):
        time.sleep(0.5)
        if serving() == str(root):
            return True, f"started (pid {proc.pid}) at {url()}"
        if proc.poll() is not None:
            break
    pidf.unlink(missing_ok=True)
    tail = "".join(log.read_text().splitlines(keepends=True)[-20:])
    return False, f"failed to start; last log lines:\n{tail}"


def stop(root: Path) -> str:
    n = pid(root)
    pidf, _ = _files(root)
    pidf.unlink(missing_ok=True)
    if not n:
        return "not running"
    os.kill(n, 15)
    return "stopped"


def status(root: Path) -> str:
    n = pid(root)
    return f"running   pid {n}   {url()}" if n else "not running (start with: af ui start)"
