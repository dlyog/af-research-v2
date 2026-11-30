# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Start a coding agent (Claude Code or Codex) on a research goal, inside the workspace.

The agent is the real `claude` or `codex` command, interactive in this terminal. af gives it a
short briefing (the goal, the profile and metric, the node, the human feedback in force, and
where memory stands) and records the session: every run the agent starts and every memory read
it makes carry the session's id, so any session can be traced and compared later, whichever
agent or agent version ran it.
"""
from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import sys

AGENTS = {
    "claude": {"command": "claude", "who": "claude-code", "name": "Claude Code",
               "install": "npm install -g @anthropic-ai/claude-code"},
    "codex": {"command": "codex", "who": "codex", "name": "Codex",
              "install": "npm install -g @openai/codex"},
}


def read_goal() -> str:
    """A goal typed or pasted at the terminal; it may span lines. Ends with Ctrl-D or a line '.'"""
    print("Paste or type the goal. Finish with a line containing only '.' (or Ctrl-D):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            print()
            break
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def version(command: str) -> str:
    try:
        out = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=20)
        return (out.stdout or out.stderr).strip().splitlines()[0][:100]
    except (OSError, subprocess.TimeoutExpired, IndexError):
        return "unknown"


def briefing(p, con, goal: str, node, session: int) -> str:
    """The first message the agent receives. Short: the rest is in AGENTS.md and in memory."""
    better = "higher" if p.order == "DESC" else "lower"
    best = p.best(con)
    runs = con.execute("SELECT COUNT(*) FROM runs WHERE profile=?", (p.profile,)).fetchone()[0]
    on_platform = con.execute("SELECT COUNT(*) FROM runs WHERE node_type=? AND status='done'",
                              (node.type,)).fetchone()[0]
    lessons = con.execute("SELECT COUNT(*) FROM lessons WHERE platform=?", (node.type,)).fetchone()[0]
    feedback = con.execute("SELECT id, text FROM feedback WHERE active=1 AND (node IS NULL OR node=?) "
                           "ORDER BY id", (node.name,)).fetchall()
    others = [n for n in p.nodes() if n != node.name]
    memory = (f"{runs} runs on this profile; best {p.metric} = {best[0]['metric']:.6f} ({best[0]['name']})"
              if best else f"{runs} runs on this profile, none scored yet")
    lines = [
        "You are doing machine-learning research in an AutonomousFrontier workspace. "
        "Follow AGENTS.md in this folder.",
        "",
        "GOAL (from " + (os.environ.get("AF_AUTHOR") or getpass.getuser()) + "):",
        goal,
        "",
        "Context:",
        f"- Training profile: {p.profile}. Metric: {p.metric}, {better} is better. "
        f"Script: {p.script}.",
        f"- Node: {node.name} ({node.type}/{node.subtype or '?'})"
        + (f". Other nodes: {', '.join(others)}." if others else "."),
        f"- Memory: {memory}. {on_platform} finished runs on {node.type} hardware, "
        "imported knowledge included."
        + (f" Table of Knowledge: {lessons} rows for {node.type} (af knowledge table {node.type})." if lessons else ""),
        f"- This is session {session}: af records every run you start and every memory read you make under it.",
        "",
        "Human feedback in force (it overrides your own plans):",
        *([f"  {r['id']}. {r['text']}" for r in feedback] or ["  none"]),
        "",
        "Rules: start with step 0 of AGENTS.md. Run every experiment with `af run` (never python or torchrun "
        "directly) so it is recorded and comparable; one hypothesis per run; record what you learned with "
        "`af note`. When the goal is met, or the user stops you, summarize what was tried and what worked.",
    ]
    return "\n".join(lines)


def ready(p, agent: str, node_name: str | None):
    """(agent command path, node), or exit with what to fix: checked before asking for a goal."""
    spec = AGENTS[agent]
    command = shutil.which(spec["command"])
    if not command:
        sys.exit(f"af: `{spec['command']}` ({spec['name']}) is not installed or not on PATH. "
                 f"Install it: {spec['install']}")
    return command, p.node(node_name)


def start(p, agent: str, goal: str, node_name: str | None, extra: list[str], brief: bool = True) -> int:
    """Run one agent session in the foreground and return its exit code."""
    from .cli import now
    spec = AGENTS[agent]
    command, node = ready(p, agent, node_name)
    if not goal:
        sys.exit("af: a goal is needed: what should the agent achieve?")
    con = p.con()
    with con:
        cur = con.execute("INSERT INTO sessions (agent, agent_version, goal, started_by, profile, node, started_at)"
                          " VALUES (?,?,?,?,?,?,?)",
                          (spec["who"], version(command), goal, os.environ.get("AF_AUTHOR") or getpass.getuser(),
                           p.profile, node.name, now()))
    session = cur.lastrowid
    prompt = briefing(p, con, goal, node, session) if brief else goal   # no briefing: exactly the goal
    env = dict(os.environ, AF_SESSION=str(session), AF_AUTHOR=spec["who"], AF_WHO=spec["who"])
    print(f"session {session}: starting {spec['name']} in {p.root} (exit it to come back to af)\n")
    try:
        code = subprocess.run([command, *extra, prompt], cwd=p.root, env=env).returncode
    except KeyboardInterrupt:
        code = 130
    with con:
        con.execute("UPDATE sessions SET ended_at=?, exit_code=? WHERE id=?", (now(), code, session))
    summary(p, con, session)
    # knowledge grows by itself: distill this workspace's runs (lessons recorded with af lesson are kept)
    runs = con.execute("SELECT COUNT(*) FROM runs WHERE status='done' AND parent IS NOT NULL").fetchone()[0]
    if runs >= 2:
        r = subprocess.run([sys.executable, "-m", "autonomousfrontier", "knowledge", "distill", "local",
                            "--title", "Learned in this workspace"], cwd=p.root, capture_output=True, text=True,
                           env=dict(os.environ, AF_NO_MEMORY_LOG="1"))
        print(f"  knowledge: {r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else 'not refreshed'}")
    return code


def summary(p, con, session: int) -> None:
    s = con.execute("SELECT * FROM sessions WHERE id=?", (session,)).fetchone()
    if not s:
        sys.exit(f"af: no session {session}")
    runs = con.execute("SELECT name, status, metric, why FROM runs WHERE session=? ORDER BY started_at",
                       (session,)).fetchall()
    reads = con.execute("SELECT COUNT(*) FROM memory_log WHERE session=?", (session,)).fetchone()[0]
    done = [r for r in runs if r["status"] == "done" and r["metric"] is not None]
    best = (max if p.order == "DESC" else min)(done, key=lambda r: r["metric"]) if done else None
    goal = s["goal"].splitlines()[0][:100] if s["goal"] else ""
    print(f"\nsession {s['id']}  {s['agent']} {s['agent_version'] or ''}  {s['started_at']} -> "
          f"{s['ended_at'] or 'running'}")
    print(f"  goal: {goal}")
    print(f"  runs: {len(runs)} ({len(done)} scored, {sum(r['status'] == 'failed' for r in runs)} failed)"
          f"   memory reads: {reads}")
    if best:
        print(f"  best this session: {best['name']} {p.metric} = {best['metric']:.6f}")
    for r in runs[-10:]:
        score = f"{r['metric']:.6f}" if r["metric"] is not None else "-"
        print(f"    {r['name']:12} {r['status']:8} {score:>10}  {(r['why'] or '')[:60]}")
