# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""AutonomousFrontier node agent: one per execution node. Standard library only.

    python agent.py --root <execution path> [--port 8771]

Samples the accelerator and host once a second, keeps the last hour in memory, and tells
whether the node is TRAINING (an af run is active under <root>/runs of any workspace registered in
~/.config/autonomousfrontier/roots, or their campaigns/*/runs) or IDLE. It serves this
as JSON on 127.0.0.1 only; the controller reaches it through an SSH tunnel, so no network
port is opened. A lock file allows one agent per host.

    GET /health          version, hardware kind, host, uptime
    GET /capabilities    the metrics this node reports
    GET /metrics         latest sample and training state
    GET /history?seconds=600
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telemetry import CAPABILITIES, detect_kind, make_host_reader, make_sampler  # noqa: E402

VERSION = "0.2.3"
# Execution paths of every af workspace that uses this node (written by `af agent install`).
ROOTS_FILE = Path.home() / ".config" / "autonomousfrontier" / "roots"   # written by every af run on this machine
STEP_LINE = re.compile(r"step (\d+)\s*\|\s*loss ([\d.]+).*?tok/s ([\d,]+)")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


class Agent:
    def __init__(self, root: Path, kind: str):
        self.root, self.kind = root, kind
        state = root / ".af-agent"
        state.mkdir(parents=True, exist_ok=True)
        self.sampler = make_sampler(kind, str(state))
        self.host = make_host_reader()
        self.history: collections.deque = collections.deque(maxlen=3600)
        self.started = time.time()
        self.lock = threading.Lock()

    def roots(self) -> list[Path]:
        """This agent's own execution path and those of the other workspaces using this node."""
        out = [self.root]
        try:
            for line in ROOTS_FILE.read_text().splitlines():
                p = Path(line.strip()).expanduser()
                if line.strip() and p not in out:
                    out.append(p)
        except OSError:
            pass
        return out

    @staticmethod
    def running_run_dirs() -> set:
        """Run folders of af jobs alive on this machine, from their environment (AF_RUN_DIR), whatever
        workspace or path started them: nothing has to be registered."""
        found = set()
        proc = Path("/proc")
        if proc.is_dir():                                    # Linux: each process's environment
            for env in proc.glob("[0-9]*/environ"):
                try:
                    data = env.read_bytes()
                except OSError:                              # another user's process, or it just ended
                    continue
                for item in data.split(b"\0"):
                    if item.startswith(b"AF_RUN_DIR="):
                        found.add(Path(item[11:].decode(errors="replace")))
        else:                                                # macOS: ps shows the environment of our processes
            try:
                out = subprocess.run(["ps", "-axwwE", "-o", "command="], capture_output=True, text=True,
                                     timeout=10).stdout
                found.update(Path(m) for m in re.findall(r"AF_RUN_DIR=(\S+)", out))
            except (OSError, subprocess.SubprocessError):
                pass
        return found

    def training(self) -> dict:
        """The af runs still going on this machine, with their latest step line: found from running
        processes, and from the runs/ folders of every workspace that has used this machine."""
        active = []
        pid_files = {f for r in self.roots() for f in (*r.glob("runs/*/pid"), *r.glob("campaigns/*/runs/*/pid"))}
        pid_files |= {d / "pid" for d in self.running_run_dirs() if (d / "pid").exists()}
        for pid_file in sorted(pid_files):
            folder = pid_file.parent
            if (folder / "done").exists():
                continue
            try:
                pid = int(pid_file.read_text().strip())
            except ValueError:
                continue
            if not alive(pid):
                continue
            campaign = folder.parent.parent.name if folder.parent.parent.parent.name == "campaigns" else None
            info = {"run": folder.name, "campaign": campaign, "elapsed_s": round(time.time() - pid_file.stat().st_mtime)}
            log = folder / "run.log"
            if log.exists():
                with open(log, "rb") as f:
                    f.seek(max(0, log.stat().st_size - 20000))
                    tail = f.read().decode(errors="replace")
                steps = STEP_LINE.findall(tail)
                if steps:
                    step, loss, tps = steps[-1]
                    info.update(step=int(step), loss=float(loss), tokens_per_s=int(tps.replace(",", "")))
                else:
                    info["phase"] = "starting or compiling"
            active.append(info)
        return {"state": "TRAINING" if active else "IDLE", "runs": active}

    def sample_once(self) -> dict:
        host, compilers, _ = self.host.sample()
        rec = {"t": time.time(), "host": host, "accel": self.sampler.sample(), "compilers": compilers}
        rec.update(self.training())
        with self.lock:
            self.history.append(rec)
        return rec

    def loop(self) -> None:
        while True:
            try:
                self.sample_once()
            except Exception as e:  # keep sampling whatever happens
                print(f"sample failed: {e}", file=sys.stderr, flush=True)
            time.sleep(1)

    def latest(self) -> dict:
        with self.lock:
            return self.history[-1] if self.history else self.sample_once()

    def since(self, seconds: float) -> list:
        cut = time.time() - seconds
        with self.lock:
            return [r for r in self.history if r["t"] >= cut]

    def health(self) -> dict:
        return {"ok": True, "version": VERSION, "kind": self.kind, "host": socket.gethostname(),
                "root": str(self.root), "uptime_s": round(time.time() - self.started),
                "hardware": getattr(self.sampler, "hardware", {})}

    def capabilities(self) -> dict:
        return {"kind": self.kind, "metrics": CAPABILITIES["host"] + CAPABILITIES.get(self.kind, [])
                + CAPABILITIES["training"]}


def make_handler(agent: Agent):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, payload) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            routes = {"/health": agent.health, "/capabilities": agent.capabilities, "/metrics": agent.latest,
                      "/history": lambda: agent.since(float(q.get("seconds", ["600"])[0]))}
            if url.path in routes:
                self._send(200, routes[url.path]())
            else:
                self._send(404, {"error": f"unknown path {url.path}", "paths": list(routes)})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="AutonomousFrontier node agent")
    ap.add_argument("--root", required=True, help="the node's execution path")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--kind", default="", help="cuda, neuron, mps or cpu (default: detect)")
    a = ap.parse_args()
    # One agent per host: hold an exclusive lock for as long as this process lives.
    lock = open(os.path.join(os.path.expanduser("~"), ".af-agent.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another af agent is already running on this host", file=sys.stderr)
        return 3
    lock.write(str(os.getpid()))
    lock.flush()
    agent = Agent(Path(a.root).expanduser().resolve(), a.kind or detect_kind())
    threading.Thread(target=agent.loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(agent))
    print(f"af agent {VERSION}: {agent.kind} on {socket.gethostname()}, 127.0.0.1:{a.port}", flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
