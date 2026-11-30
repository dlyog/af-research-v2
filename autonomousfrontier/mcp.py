# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""`af mcp`: AutonomousFrontier as an MCP server (stdio), for Claude Desktop, the Codex app, or any
MCP client. Standard library only.

    af mcp --workspace ~/af-work

Each tool runs the matching `af` command in the workspace, so results and the record are the same
as on the command line. Connecting starts a recorded session named after the client; every run
started through the server carries it. Long runs: `start_run` returns at once, `wait_run` blocks
for at most a few minutes per call (MCP clients cannot be woken later), then call it again.
"""
from __future__ import annotations

import getpass
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROTOCOL = "2025-06-18"
AF = [sys.executable, "-m", "autonomousfrontier"]


def _s(desc: str) -> dict:
    return {"type": "string", "description": desc}


TOOLS = {
    "status": ("What is running on each node now; records runs that finished.", {}, []),
    "feedback_active": ("Human feedback in force. Follow every entry; it overrides your own plans.", {}, []),
    "feedback_add": ("Add human feedback that every agent must follow.",
                     {"text": _s("the guidance"), "node": _s("only for this node (optional)")}, ["text"]),
    "knowledge_table": ("The Table of Knowledge: distilled lessons with evidence and confidence for a platform.",
                        {"platform": _s("neuron, cuda, mps or cpu (optional)")}, []),
    "ask_memory": ("A named question to the experiment database: best | recent | untried | failed | "
                   "tried SETTING | block NAME | changes RUN | schema.",
                   {"question": _s("e.g. 'best', 'tried MATRIX_LR', 'changes r014'")}, ["question"]),
    "sql": ("Read-only SQL on the experiment database (af.db).", {"query": _s("a SELECT statement")}, ["query"]),
    "read_train_py": ("The current profile's train.py (what the next run will execute).", {}, []),
    "edit_train_py": ("Replace one exact piece of text in the profile's train.py (must occur exactly once).",
                      {"old": _s("exact text to replace"), "new": _s("replacement text")}, ["old", "new"]),
    "start_run": ("Start a training run on a node and return at once. Runs go through af, so they are recorded.",
                  {"message": _s("the hypothesis: what this run tests and why"),
                   "node": _s("node name, type or subtype, e.g. trn2 or dgx (default: the default node)"),
                   "minutes": {"type": "number", "description": "training time budget in minutes (default: profile)"},
                   "settings": {"type": "array", "items": {"type": "string"},
                                "description": "KEY=VALUE settings for this run, e.g. MATRIX_LR=0.04"}},
                  ["message"]),
    "wait_run": ("Wait until a run finishes, for at most max_minutes (default 8), then report it. If it is still "
                 "running, call again.", {"run": _s("run name, e.g. r007"),
                                          "max_minutes": {"type": "number", "description": "default 8"}}, ["run"]),
    "run_log": ("The end of a run's log.", {"run": _s("run name"),
                                             "lines": {"type": "number", "description": "default 60"}}, ["run"]),
    "note": ("Record what a run taught you.", {"run": _s("run name"), "text": _s("the lesson")}, ["run", "text"]),
    "compare": ("Runs side by side: score, hardware, time and every metric.",
                {"runs": {"type": "array", "items": {"type": "string"}}}, ["runs"]),
    "sessions": ("Agent sessions: agent and version, goal, runs and best score.", {}, []),
    "migrate_scan": ("CUDA-only code in train.py and the Neuron way for each.", {}, []),
}


class Server:
    def __init__(self, workspace: Path):
        self.ws = workspace
        self.env = dict(os.environ)
        self.session = None

    # -- af ----------------------------------------------------------------------------------
    def af(self, *args: str, timeout: float = 600) -> str:
        r = subprocess.run([*AF, *args], cwd=self.ws, env=self.env, capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)
        out = (r.stdout + ("\n" + r.stderr if r.stderr.strip() else "")).strip()
        return out or ("ok" if r.returncode == 0 else f"exit {r.returncode}")

    def project(self):
        os.chdir(self.ws)
        from .cli import Project
        return Project.find()

    def open_session(self, client: str) -> None:
        """A recorded session for this connection, named after the client."""
        from .cli import now
        try:
            p = self.project()
            con = p.con()
            with con:
                cur = con.execute("INSERT INTO sessions (agent, agent_version, goal, started_by, profile, node, "
                                  "started_at) VALUES (?,?,?,?,?,?,?)",
                                  (f"mcp:{client}", None, "(interactive, through the MCP server)",
                                   getpass.getuser(), p.profile, p.cfg.get("default_node"), now()))
            self.session = cur.lastrowid
            self.env.update(AF_SESSION=str(self.session), AF_WHO=f"mcp:{client}", AF_AUTHOR=f"mcp:{client}")
        except (SystemExit, Exception) as e:  # the server still works without a workspace record
            print(f"af mcp: no session recorded: {e}", file=sys.stderr)

    def close_session(self) -> None:
        if self.session is None:
            return
        from .cli import now
        try:
            con = self.project().con()
            with con:
                con.execute("UPDATE sessions SET ended_at=?, exit_code=0 WHERE id=?", (now(), self.session))
        except (SystemExit, Exception):
            pass

    # -- tools ---------------------------------------------------------------------------------
    def call(self, name: str, a: dict) -> str:
        if name == "status":
            return self.af("status")
        if name == "feedback_active":
            return self.af("feedback", "active")
        if name == "feedback_add":
            return self.af("feedback", "add", a["text"], *(["--node", a["node"]] if a.get("node") else []))
        if name == "knowledge_table":
            return self.af("knowledge", "table", *([a["platform"]] if a.get("platform") else []))
        if name == "ask_memory":
            return self.af("q", *a["question"].split())
        if name == "sql":
            return self.af("sql", a["query"])
        if name in ("read_train_py", "edit_train_py"):
            path = self.ws / self.project().script
            text = path.read_text()
            if name == "read_train_py":
                return f"{path.relative_to(self.ws)}\n\n{text}"
            n = text.count(a["old"])
            if n != 1:
                return f"not changed: the text occurs {n} times in {path.name}; give a unique piece"
            path.write_text(text.replace(a["old"], a["new"]))
            return f"{path.relative_to(self.ws)} updated"
        if name == "start_run":
            args = ["run", "--detach", "-m", a["message"]]
            if a.get("node"):
                args += ["--node", a["node"]]
            if a.get("minutes"):
                args.append(f"{a['minutes']}min")
            for kv in a.get("settings") or []:
                args += ["--set", kv]
            return self.af(*args)
        if name == "wait_run":
            deadline = time.time() + 60 * float(a.get("max_minutes") or 8)
            while True:
                out = self.af("sql", f"SELECT status FROM runs WHERE name = '{a['run'].replace(chr(39), '')}'")
                if "running" not in out.split("\n", 2)[-1]:
                    return self.af("q", "changes", a["run"]) + "\n\n" + self.af("log", a["run"], "-n", "15")
                if time.time() > deadline:
                    return f"{a['run']} is still running; call wait_run again."
                time.sleep(20)
                self.af("sync")
        if name == "run_log":
            return self.af("log", a["run"], "-n", str(int(a.get("lines") or 60)))
        if name == "note":
            return self.af("note", a["run"], a["text"])
        if name == "compare":
            return self.af("compare", *a["runs"])
        if name == "sessions":
            return self.af("sessions")
        if name == "migrate_scan":
            return self.af("migrate", "scan")
        raise KeyError(name)

    # -- JSON-RPC over stdio (one message per line) --------------------------------------------
    def handle(self, msg: dict):
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            client = (msg.get("params", {}).get("clientInfo") or {}).get("name", "client")
            self.open_session(client)
            from . import __version__
            return {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "autonomousfrontier", "version": __version__},
                    "instructions": "Machine-learning research with memory. Start with feedback_active, then "
                                    "knowledge_table and ask_memory before proposing a run; one hypothesis per "
                                    "run; start_run, then wait_run; record lessons with note."}
        if method == "tools/list":
            return {"tools": [{"name": n, "description": d,
                               "inputSchema": {"type": "object", "properties": props, "required": req}}
                              for n, (d, props, req) in TOOLS.items()]}
        if method == "tools/call":
            p = msg.get("params", {})
            try:
                text = self.call(p["name"], p.get("arguments") or {})
                return {"content": [{"type": "text", "text": text}], "isError": False}
            except subprocess.TimeoutExpired:
                return {"content": [{"type": "text", "text": "timed out"}], "isError": True}
            except KeyError as e:
                return {"content": [{"type": "text", "text": f"unknown tool or argument: {e}"}], "isError": True}
        if method == "ping":
            return {}
        if mid is not None:
            raise LookupError(method)
        return None  # a notification

    def serve(self) -> None:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            try:
                result = self.handle(msg)
                reply = {"jsonrpc": "2.0", "id": msg.get("id"), "result": result}
            except LookupError as e:
                reply = {"jsonrpc": "2.0", "id": msg.get("id"),
                         "error": {"code": -32601, "message": f"method not found: {e}"}}
            if msg.get("id") is not None:
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
        self.close_session()


def run(workspace: Path) -> None:
    Server(workspace).serve()
