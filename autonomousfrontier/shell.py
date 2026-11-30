# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""`af shell` (or `af` alone): an af prompt for one workspace.

Every af command works without the `af` prefix. `claude` and `codex` start a coding agent on a
goal you paste, guided by memory and human feedback (see research.py), and return here when the
agent exits. The shell runs only af and the two agents; it is not a system shell.
"""
from __future__ import annotations

import cmd
import shlex
import subprocess
import sys
from pathlib import Path

from . import research

AF = [sys.executable, "-m", "autonomousfrontier"]


def _history(root: Path):
    try:
        import readline
    except ImportError:  # e.g. Windows without pyreadline
        return None
    path = root / "logs" / "shell_history"
    path.parent.mkdir(exist_ok=True)
    try:
        readline.read_history_file(path)
    except OSError:
        pass
    readline.set_history_length(1000)
    return readline, path


class Shell(cmd.Cmd):
    def __init__(self, project, commands: set[str]):
        super().__init__()
        self.p = project
        self.commands = sorted(commands | {"claude", "codex", "exit"})
        self.history = _history(project.root)
        self.prompt = f"af {self.p.profile}> "

    # -- startup and prompt ------------------------------------------------
    def preloop(self):
        con = self.p.con()
        best = self.p.best(con)
        active = con.execute("SELECT COUNT(*) FROM feedback WHERE active=1").fetchone()[0]
        node = self.p.cfg.get("default_node") or next(iter(self.p.nodes()), "?")
        print(f"AutonomousFrontier  workspace {self.p.root}")
        print(f"profile {self.p.profile} ({self.p.metric}, {'higher' if self.p.order == 'DESC' else 'lower'} "
              f"is better)   default node {node}   active feedback {active}")
        if best:
            print(f"best so far: {best[0]['name']} {self.p.metric} = {best[0]['metric']:.6f}")
        print("\n  claude [node]       start Claude Code on a goal you paste"
              "\n  codex [node]        start Codex on a goal you paste"
              "\n  feedback add TEXT   guidance every agent must follow"
              "\n  status | q best | knowledge | sessions | ui open | help | exit\n")

    def postloop(self):
        if self.history:
            readline, path = self.history
            try:
                readline.write_history_file(path)
            except OSError:
                pass

    def emptyline(self):
        return False

    def completenames(self, text, *ignored):
        return [c for c in self.commands if c.startswith(text)]

    # -- agents --------------------------------------------------------------
    def _agent(self, agent: str, arg: str):
        words = shlex.split(arg)
        node = words[0] if words else None
        try:
            research.ready(self.p, agent, node)          # a missing agent or unknown node: say so first
            goal = research.read_goal()
            if not goal:
                print("no goal given; nothing started")
                return
            research.start(self.p, agent, goal, node, [])
        except SystemExit as e:  # a missing agent or an unknown node: report and stay in the shell
            if e.code not in (0, None):
                print(e.code)

    def do_claude(self, arg):
        """claude [node]: start Claude Code on a goal you paste, guided by memory and human feedback"""
        self._agent("claude", arg)

    def do_codex(self, arg):
        """codex [node]: start Codex on a goal you paste, guided by memory and human feedback"""
        self._agent("codex", arg)

    # -- everything else is an af command ------------------------------------
    def default(self, line):
        try:
            words = shlex.split(line)
        except ValueError as e:
            print(f"af: {e}")
            return False
        if words and words[0] in ("af", "./af.sh", "af.sh"):
            words = words[1:]
        if not words:
            return False
        try:
            subprocess.run([*AF, *words], cwd=self.p.root)
        except KeyboardInterrupt:
            print()
        return False

    def do_help(self, arg):
        """help [command]: af's help, or one command's"""
        subprocess.run([*AF, *(shlex.split(arg) + ["--help"] if arg else ["--help"])], cwd=self.p.root)

    def do_exit(self, arg):
        """exit: leave the shell (runs keep going on their nodes)"""
        return True

    do_quit = do_exit

    def do_EOF(self, arg):
        print()
        return True


def run(project, commands: set[str]) -> None:
    shell = Shell(project, commands)
    while True:
        try:
            shell.cmdloop()
            return
        except KeyboardInterrupt:  # Ctrl-C clears the line, as in any shell
            print("^C")
            shell.preloop = lambda: None
