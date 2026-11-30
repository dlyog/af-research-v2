# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Record one real demo step as an asciinema v2 cast (and a plain-text transcript).

    python demo/record.py demo/recordings/03_baseline --cwd ~/af-demo \\
        --show 'af gpt-cuda> dgx train 3min -m "baseline"' -- af dgx train 3min -m baseline

The command runs for real under a pseudo-terminal; its output is stored with the times it
appeared. --show is what the viewer sees typed at the prompt (the command itself by default).
With --agent the command is a headless Claude Code session (--output-format stream-json):
each event is rendered the way Claude Code shows it, and the raw stream is kept as .jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import pty
import select
import subprocess
import sys
import textwrap
import time
from pathlib import Path

WIDTH, HEIGHT = 110, 34
DIM, BOLD, GREEN, CYAN, RESET = "\x1b[2m", "\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[0m"


class Cast:
    def __init__(self, path: Path):
        self.f = open(path.with_suffix(".cast"), "w")
        self.txt = open(path.with_suffix(".txt"), "w")
        self.t0 = time.time()
        self.f.write(json.dumps({"version": 2, "width": WIDTH, "height": HEIGHT,
                                 "timestamp": int(self.t0)}) + "\n")

    def out(self, data: str, at: float | None = None) -> None:
        t = time.time() - self.t0 if at is None else at
        self.f.write(json.dumps([round(t, 3), "o", data]) + "\n")
        self.f.flush()
        self.txt.write(data.replace("\r\n", "\n"))
        self.txt.flush()

    def typed(self, text: str) -> None:
        for ch in text:
            self.out(ch)
            time.sleep(0.035)
        self.out("\r\n")


def text_lines(text: str) -> list[str]:
    """The agent's text as shown: its own line breaks kept, long lines wrapped, **bold** made bold."""
    out = []
    for line in text.splitlines():
        line = line.replace("**", "\x00")
        parts = line.split("\x00")
        line = "".join(f"{BOLD}{x}{RESET}" if i % 2 else x for i, x in enumerate(parts))
        out += textwrap.wrap(line, WIDTH - 4, subsequent_indent="  " if line.lstrip().startswith(("-", "1", "2", "3", "4")) else "") or [""]
    return out


def agent_lines(event: dict) -> list[str]:
    """Render Claude stream-json or Codex exec JSONL, keeping the raw event separately."""
    t = event.get("type")
    if t == "thread.started":
        return [f"{DIM}Codex · fresh thread {event.get('thread_id', '')}{RESET}"]
    if t in ("item.started", "item.completed"):
        item = event.get("item", {})
        kind = item.get("type")
        if kind == "agent_message" and t == "item.completed":
            return text_lines(item.get("text", ""))
        if kind == "command_execution":
            if t == "item.started":
                return [f"{GREEN}●{RESET} {BOLD}Bash{RESET}({item.get('command', '')[:WIDTH - 12]})"]
            lines = item.get("aggregated_output", "").splitlines()
            return [f"  {DIM}{x[:WIDTH - 8]}{RESET}" for x in lines[:8]] + [
                f"{DIM}command exit {item.get('exit_code', '?')}{RESET}"]
        if kind == "file_change" and t == "item.completed":
            return [f"{GREEN}●{RESET} {change.get('kind', 'edit')} {change.get('path', '')}"
                    for change in item.get("changes", [])]
        return []
    if t in ("turn.failed", "error"):
        return [f"Codex {t}: {event.get('message') or event.get('error')}"]
    if t == "turn.completed":
        return [f"{CYAN}✻ Codex session finished{RESET}"]
    if t == "system" and event.get("subtype") == "init":
        return [f"{DIM}Claude Code {event.get('claude_code_version', '')} · {event.get('model', '')} · "
                f"{event.get('cwd', '')}{RESET}"]
    if t == "assistant":
        out = []
        for c in event["message"]["content"]:
            if c.get("type") == "text" and c["text"].strip():
                body = text_lines(c["text"].strip())
                out += [f"{GREEN}●{RESET} {body[0]}"] + [f"  {x}" for x in body[1:]]
            elif c.get("type") == "tool_use":
                i = c.get("input", {})
                arg = i.get("command") or i.get("file_path") or i.get("pattern") or ""
                out.append(f"{GREEN}●{RESET} {BOLD}{c['name']}{RESET}({arg[:WIDTH - 12]})")
        return out
    if t == "user":
        out = []
        for c in event["message"]["content"]:
            if isinstance(c, dict) and c.get("type") == "tool_result":
                content = c.get("content")
                if isinstance(content, list):
                    content = "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
                lines = (content or "").splitlines() or [""]
                shown = lines[:8]
                out += [f"  {DIM}⎿  {shown[0][:WIDTH - 8]}{RESET}"] + [f"     {DIM}{x[:WIDTH - 8]}{RESET}"
                                                                        for x in shown[1:]]
                if len(lines) > 8:
                    out.append(f"     {DIM}… +{len(lines) - 8} lines{RESET}")
        return out
    if t == "result":
        return [f"{CYAN}✻ session finished: {event.get('num_turns')} turns in "
                f"{event.get('duration_ms', 0) / 60000:.1f} min{RESET}"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output path without extension")
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--show", help="what the viewer sees typed (default: the command)")
    ap.add_argument("--prompt", default="$ ", help="prompt shown before the typed command")
    ap.add_argument("--agent", action="store_true", help="the command streams Claude Code stream-json")
    ap.add_argument("cmd", nargs="+")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cast = Cast(out)
    raw = open(out.with_suffix(".jsonl"), "w") if a.agent else None
    cast.out(a.prompt)
    cast.typed(a.show or shlex.join(a.cmd))

    # A nested Claude Code refuses to start inside another session's environment.
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
                                                             "CLAUDE_CODE_SSE_PORT")}
    env.update(TERM="xterm-256color", COLUMNS=str(WIDTH), LINES=str(HEIGHT))
    env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "900000")   # agent commands: long runs block in the foreground
    env.setdefault("BASH_MAX_TIMEOUT_MS", "900000")
    master, slave = pty.openpty()
    proc = subprocess.Popen(a.cmd, cwd=os.path.expanduser(a.cwd), env=env, stdin=subprocess.DEVNULL,
                            stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    pending = b""
    while True:
        ready, _, _ = select.select([master], [], [], 0.5)
        if ready:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            if not a.agent:
                cast.out(chunk.decode("utf-8", "replace"))
                continue
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                text = line.decode("utf-8", "replace").rstrip("\r")
                try:
                    event = json.loads(text)
                except ValueError:  # af's own lines around the agent: shown as they are
                    cast.out(text + "\r\n")
                    continue
                raw.write(text + "\n")
                raw.flush()
                for shown in agent_lines(event):
                    cast.out(shown + "\r\n")
        elif proc.poll() is not None:
            break
    code = proc.wait()
    if pending:
        cast.out(pending.decode("utf-8", "replace"))
    cast.out(a.prompt)
    print(f"recorded {out.with_suffix('.cast')} (exit {code}, {time.time() - cast.t0:.0f} s)", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
