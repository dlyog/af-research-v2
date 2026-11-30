# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Shared safeguards for fresh, headless study sessions (standard library only)."""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path


def agent_options(agent: str) -> list[str]:
    if agent == "codex":
        # --approve-for-me already selects workspace-write; the CLI rejects both flags together.
        return ["exec", "--approve-for-me",
                "-c", "sandbox_workspace_write.network_access=true", "--ephemeral",
                "--ignore-user-config", "--skip-git-repo-check", "--json"]
    if agent == "claude":
        return ["-p", "--allowedTools", "Bash(af:*),Read,Edit,Write,Glob,Grep",
                "--output-format", "stream-json", "--verbose"]
    raise ValueError(f"unknown agent: {agent}")


def require_fresh(ws: Path) -> None:
    # Even an empty existing folder might belong to an interrupted previous test.
    if ws.exists():
        sys.exit(f"{ws} exists: every test uses a new workspace (pass a new --ws)")
    mem = Path.home() / ".claude" / "projects" / str(ws.resolve()).replace("/", "-").replace(".", "-")
    if mem.exists() and any(mem.rglob("*.md")):
        sys.exit(f"Claude Code already has memory for {ws}: use a new --ws")


def require_installed(repo: Path, af_bin: Path) -> None:
    out = subprocess.run([str(af_bin / "python"), "-c", "import autonomousfrontier; "
                          "print(autonomousfrontier.__path__[0])"], capture_output=True, text=True,
                         cwd=af_bin, check=True)
    installed = Path(out.stdout.strip())
    package = repo / "autonomousfrontier"
    files = [f.relative_to(package) for f in package.rglob("*")
             if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc"]
    stale = [str(f) for f in files if not (installed / f).is_file()
             or (installed / f).read_bytes() != (package / f).read_bytes()]
    if stale:
        sys.exit(f"the af in {af_bin} differs from the repository ({', '.join(stale[:12])}): "
                 f"install the current commit into a new venv")


def session_env(af_bin: Path) -> dict[str, str]:
    # Controller bookkeeping must not leak the parent's session into a fresh test.
    env = {k: v for k, v in os.environ.items()
           if k not in ("AF_SESSION", "AF_AUTHOR", "AF_WHO", "AF_NO_MEMORY_LOG", "AF_PROFILE",
                        "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT")}
    env.update(PATH=f"{af_bin}:{os.environ['PATH']}", BASH_DEFAULT_TIMEOUT_MS="3600000",
               BASH_MAX_TIMEOUT_MS="3600000", AF_RUN_LIMIT="3", AF_FULL_RUN_LIMIT="1")
    return env


def full_results(ws: Path) -> tuple[list[tuple], float | None]:
    with sqlite3.connect(ws / "af.db") as db:
        rows = db.execute("SELECT name,status,metric,why FROM runs ORDER BY started_at,name").fetchall()
        # Run duration is recorded as a setting; the prose reason is not a reliable classifier.
        scores = db.execute("SELECT r.metric FROM runs r JOIN params p ON p.run=r.name "
                            "WHERE r.session IS NOT NULL AND r.status='done' AND r.metric IS NOT NULL "
                            "AND p.key='TIME_BUDGET' AND p.num >= 1800").fetchall()
    return rows, min((r[0] for r in scores), default=None)
