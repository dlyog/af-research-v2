# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Full 30-minute runs: AWS's baseline train.py, then one fresh agent session that writes its
best train.py in one go from the Table of Knowledge and makes ONE 30-minute run (one-shot-goal.md).

Every test needs a new workspace. Uses the af in AF_BIN_DIR.

    AF_BIN_DIR=~/af-env/bin python study/full30/run.py [trn2|dgx]
"""
from __future__ import annotations

import json
import ast
import re
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from study.session import agent_options, full_results, require_fresh, require_installed, session_env
from autonomousfrontier import source
sys.path.insert(0, str(REPO / "study" / "transfer"))
from run import HOST, NODE, af, log, wait_idle  # noqa: E402  (same node and helpers as the transfer study)

AF_BIN = Path(os.environ.get("AF_BIN_DIR") or Path.home() / "af-env" / "bin")
# The same protocol on each kind of machine, each in its own workspace (no shared memory between them).
MACHINES = {
    "trn2": {"node": "aws-trn2", "ws": Path.home() / "af-full", "spec": dict(NODE, path="/home/ubuntu/af-full"),
             "hardware": "Trainium2 (trn2.3xlarge)"},
    "dgx": {"node": "dgx-gb10", "ws": Path.home() / "af-full-dgx", "hardware": "NVIDIA GB10 (DGX)",
            "spec": {"type": "cuda", "subtype": "gb10", "ssh": "dlyog@dgx1", "path": "/home/dlyog/af-full",
                     "activate": "source /home/dlyog/autonomous-frontier/.venv/bin/activate", "python": "python",
                     "command": "torchrun --standalone --nproc_per_node=1 {script}"}},
}
import argparse as _argparse
_ap = _argparse.ArgumentParser()
_ap.add_argument("machine", nargs="?", default="trn2", choices=list(MACHINES))
_ap.add_argument("--ws", help="workspace folder (default: the machine's)")
_ap.add_argument("--baseline-from", help="take the baseline r001 from this workspace instead of running it again")
_ap.add_argument("--profile", default="aws-baseline", help="training profile (default: AWS's baseline on ClimbMix)")
_ap.add_argument("--profile-from", help="workspace to copy the profile (and its local dataset) from")
_ap.add_argument("--data", help="what the profile trains on, for the goal (e.g. 'TinyStories, short stories')")
_ap.add_argument("--control", action="store_true",
                 help="no knowledge: a workspace without Tables of Knowledge and control-goal.md (same steps)")
_ap.add_argument("--prepare-only", action="store_true", help="af init and configure a fresh manual-test workspace; launch nothing")
_ap.add_argument("--agent", choices=("claude", "codex"), default="claude", help="fresh headless coding agent")
_ap.add_argument("--seed-from", help="controlled rerun: take the exact scored script from this workspace")
_ap.add_argument("--seed-run", help="controlled rerun: source run name")
_ap.add_argument("--seed", type=int, help="controlled rerun: new initialization SEED")
ARGS = _ap.parse_args()
if any(x is not None for x in (ARGS.seed_from, ARGS.seed_run, ARGS.seed)):
    if any(x is None for x in (ARGS.seed_from, ARGS.seed_run, ARGS.seed)):
        _ap.error("controlled reruns require --seed-from, --seed-run and --seed")
    ARGS.baseline_from = ARGS.baseline_from or ARGS.seed_from
M = MACHINES[ARGS.machine]
WS, NODE_NAME = Path(ARGS.ws).expanduser() if ARGS.ws else M["ws"], M["node"]
if ARGS.ws:   # its own folder on the node too
    M["spec"] = dict(M["spec"], path=M["spec"]["path"].rsplit("/", 1)[0] + "/" + WS.name)
RUNS = 3          # up to two 3-minute check runs, and the one full 30-minute run (as one-shot-goal.md says)
GOAL_FILE = Path(__file__).resolve().parent / "one-shot-goal.md"
OLD_GOAL = """Lower public_val_bpb of the aws-baseline profile on Trainium (node aws-trn2) with full 30-minute runs
(TIME_BUDGET 1800 is set; keep it). r001 is AWS's original baseline: {base:.6f}.
Before choosing, read the Table of Knowledge: af knowledge table neuron. It was learned on a larger, tuned
277M-parameter model, so treat its lessons as hypotheses for this one, not rules.
Budget: {runs} runs. A run takes about 40 minutes with compilation and evaluation: run each `af run` in the
foreground with a 60-minute command timeout. Stop after {runs} runs and summarize what worked."""


def copy_baseline(src: Path) -> None:
    """r001 (its record, settings, metrics and exact source) from another workspace: nothing else."""
    if not (src / "af.db").is_file():
        sys.exit(f"no baseline database in {src}")
    with sqlite3.connect(f"file:{src / 'af.db'}?mode=ro", uri=True) as source_db:
        row = source_db.execute("SELECT status,metric,profile,node FROM runs WHERE name='r001'").fetchone()
    if not row or row[0] != "done" or row[1] is None or row[2:] != (ARGS.profile, NODE_NAME):
        sys.exit(f"{src}: baseline must be scored, done, and on {ARGS.profile}/{NODE_NAME}; got {row}")
    con = sqlite3.connect(WS / "af.db")
    con.execute("ATTACH DATABASE ? AS src", (f"file:{src / 'af.db'}?mode=ro",))
    with con:
        con.execute("INSERT INTO runs (name, parent, node, node_type, node_subtype, status, why, author, source_sha, "
                    "started_at, finished_at, seconds, metric, metric_name, profile, exit_code, log_tail) "
                    "SELECT name, parent, node, node_type, node_subtype, status, why, author, source_sha, started_at, "
                    "finished_at, seconds, metric, metric_name, profile, exit_code, log_tail FROM src.runs WHERE name='r001'")
        con.execute("INSERT INTO params SELECT * FROM src.params WHERE run='r001'")
        con.execute("INSERT INTO metrics SELECT * FROM src.metrics WHERE run='r001'")
        con.execute("INSERT OR IGNORE INTO sources SELECT s.* FROM src.sources s JOIN src.runs r ON r.source_sha=s.sha "
                    "WHERE r.name='r001'")
    con.close()


def setup() -> None:
    if (WS / "af.json").exists():
        return
    af(Path.home(), "init", str(WS), *(["--no-knowledge"] if ARGS.control else []))   # else: shipped knowledge
    cfg = json.loads((WS / "af.json").read_text())
    if ARGS.profile_from:   # a profile built elsewhere (af dataset build), with its dataset
        import shutil
        src = Path(ARGS.profile_from).expanduser()
        shutil.copytree(src / "profiles" / ARGS.profile, WS / "profiles" / ARGS.profile)
        spec = json.loads((WS / "profiles" / ARGS.profile / "profile.json").read_text())
        data = (spec.get("data") or {}).get("path")
        if data:
            shutil.copytree(src / data, WS / data)
    cfg.update(profile=ARGS.profile, default_node=NODE_NAME, settings={"TIME_BUDGET": 1800})
    cfg["controller"]["python"] = str(AF_BIN / "python")
    cfg["execution_nodes"] = {NODE_NAME: M["spec"]}
    (WS / "af.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if ARGS.baseline_from:
        copy_baseline(Path(ARGS.baseline_from).expanduser())
    if ARGS.seed_from:
        seed_script()


def seed_variant(text: str, new_seed: int) -> tuple[str, str, int, str]:
    """Change a known SEED setting or one unambiguous literal torch initializer."""
    calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == "manual_seed"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "torch"]
    settings = source.settings(text)
    if type(settings.get("SEED")) is int and any(
            isinstance(n, ast.Name) and n.id == "SEED" for c in calls for a in c.args for n in ast.walk(a)):
        old_seed, prepared, binding = settings["SEED"], text, "setting"
        expected = source.apply_settings(text, {"SEED": str(new_seed), "TIME_BUDGET": "1800"})
    elif (len(calls) == 1 and len(calls[0].args) == 1 and not calls[0].keywords
          and isinstance(calls[0].args[0], ast.Constant) and type(calls[0].args[0].value) is int):
        arg = calls[0].args[0]
        if arg.lineno != arg.end_lineno:
            sys.exit("literal initialization seed must occupy one line")
        old_seed, binding = arg.value, "literal"
        lines = text.splitlines(keepends=True)
        line = lines[arg.lineno - 1]
        first = len(line.encode()[:arg.col_offset].decode())
        last = len(line.encode()[:arg.end_col_offset].decode())
        lines[arg.lineno - 1] = line[:first] + str(new_seed) + line[last:]
        prepared = "".join(lines)
        expected = source.apply_settings(prepared, {"TIME_BUDGET": "1800"})
    else:
        sys.exit("seed rerun needs a torch initializer using integer SEED or one literal integer")
    if old_seed == new_seed:
        sys.exit("seed rerun requires an initialization seed different from the source run")
    return prepared, expected, old_seed, binding


def seed_script() -> None:
    """Provide an exact scored script; no prior session, notes, or knowledge is imported."""
    original = Path(ARGS.seed_from).expanduser() / "af.db"
    with sqlite3.connect(f"file:{original}?mode=ro", uri=True) as con:
        row = con.execute("SELECT r.status,r.metric,r.profile,r.node,s.text,p.num,r.source_sha FROM runs r "
                          "JOIN sources s ON s.sha=r.source_sha JOIN params p ON p.run=r.name "
                          "AND p.key='TIME_BUDGET' WHERE r.name=?", (ARGS.seed_run,)).fetchone()
    if not row or row[0] != "done" or row[1] is None or row[2:4] != (ARGS.profile, NODE_NAME) or row[5] < 1800:
        sys.exit("seed source must be a scored full run on the same profile and node")
    if source.sha(row[4]) != row[6]:
        sys.exit("seed source script does not match its recorded hash")
    prepared, expected, old_seed, binding = seed_variant(row[4], ARGS.seed)
    (WS / "profiles" / ARGS.profile / "train.py").write_text(prepared)
    (WS / "seed-protocol.json").write_text(json.dumps({
        "source_workspace": Path(ARGS.seed_from).name, "source_run": ARGS.seed_run,
        "original_seed": old_seed, "seed": ARGS.seed, "binding": binding,
        "expected_source_sha": source.sha(expected), "verified": None}, indent=2) + "\n")


def verify_seed_run() -> bool:
    """Verify the scored script differs only by the requested initialization seed."""
    manifest = WS / "seed-protocol.json"
    protocol = json.loads(manifest.read_text())
    with sqlite3.connect(f"file:{WS / 'af.db'}?mode=ro", uri=True) as con:
        rows = con.execute("SELECT s.text FROM runs r JOIN sources s ON s.sha=r.source_sha "
                           "JOIN params p ON p.run=r.name AND p.key='TIME_BUDGET' "
                           "WHERE r.session IS NOT NULL AND r.status='done' AND r.metric IS NOT NULL "
                           "AND p.num >= 1800").fetchall()
    verified = len(rows) == 1 and source.sha(rows[0][0]) == protocol["expected_source_sha"]
    protocol["verified"] = verified
    manifest.write_text(json.dumps(protocol, indent=2) + "\n")
    return verified


def claude_memory_dir(ws: Path) -> Path:
    """Where Claude Code keeps project memory for a folder (path with / and . as -)."""
    return Path.home() / ".claude" / "projects" / str(ws.resolve()).replace("/", "-").replace(".", "-")


def af_version() -> str:
    """The af that runs the test: its git commit when installed from this repository, else its version."""
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "autonomousfrontier",
                            "study/full30/run.py", "study/migrate30/run.py", "study/session.py", "demo/record.py"],
                           capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + (" (uncommitted changes)" if dirty else "")


def require_clean_start() -> None:
    """A test starts with nothing but the baseline and the shipped knowledge: refuse anything else."""
    require_fresh(WS)


def require_installed_matches_repo() -> None:
    """The installed af must be this repository's: knowledge, agent instructions and CLI byte for byte."""
    require_installed(REPO, AF_BIN)


def record_result(version: str, base, best, count: int, outcome: str) -> None:
    kind = "CONTROL, no knowledge" if ARGS.control else "knowledge"
    if ARGS.seed_from:
        kind = f"initialization-seed rerun of {Path(ARGS.seed_from).name}/{ARGS.seed_run}, SEED={ARGS.seed}"
    fmt = lambda x: "-" if x is None else f"{x:.4f}"
    stamp = time.strftime('%Y-%m-%d %H:%M', time.gmtime())
    with open(Path(__file__).parent / "iterations.md", "a") as f:
        f.write(f"| {stamp} | {NODE_NAME} | {WS.name} | {ARGS.agent} | af {version}, {kind}, {ARGS.profile} | "
                f"{fmt(base)} | {fmt(best)} | {count} runs; {outcome} |\n")


def check_clean_workspace() -> None:
    con = sqlite3.connect(WS / "af.db")
    runs = [r for (r,) in con.execute("SELECT name FROM runs")]
    extra = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("sessions", "notes", "memory_log")}
    if runs not in ([], ["r001"]) or any(extra.values()):
        sys.exit(f"not a clean start: runs {runs}, {extra}")


def write_goal(base=None) -> None:
    if ARGS.seed_from:
        protocol = json.loads((WS / "seed-protocol.json").read_text())
        seed_option = f" --set SEED={ARGS.seed}" if protocol["binding"] == "setting" else ""
        goal = (f"This is a controlled initialization-seed rerun of the recorded full script "
                f"{Path(ARGS.seed_from).name}/{ARGS.seed_run}, provided in profiles/{ARGS.profile}/train.py. "
                "The generic knowledge/research-edit steps do not apply. Do not change the script, model, "
                "optimizer, training loop, data, tokenizer, evaluation, other files, or run-budget environment. "
                "Do not read other workspaces, memories, knowledge tables or references. "
                "Run exactly one full training attempt in the foreground: "
                f"af run --node {NODE_NAME}{seed_option} "
                f"-m 'controlled initialization-seed rerun: SEED={ARGS.seed}; other source fixed'. "
                "Resume any yielded command with waits of about 60 seconds. No checks or retry launches. "
                "No new resources, cloud changes or external data uploads. Keep the configured node. "
                "Report the full score or the failure; do not claim independent algorithm discovery. "
                "The requested seed changes torch initialization; any other explicit RNG constants remain fixed. "
                "If the initializer used a literal, the provided script already contains the requested seed.\n")
        (WS / "goal.md").write_text(goal)
        return
    goal_file = GOAL_FILE.with_name("control-goal.md") if ARGS.control else GOAL_FILE
    goal = (goal_file.read_text().replace("{base}", "unscored" if base is None else f"{base:.6f}").replace("aws-trn2", NODE_NAME)
            .replace("the Trainium node", f"the {M['hardware']} node"))
    if ARGS.profile != "aws-baseline":   # other data: say where the knowledge comes from
        goal = goal.replace("aws-baseline profile", f"{ARGS.profile} profile")
        goal = goal.replace("profiles/aws-baseline/train.py", f"profiles/{ARGS.profile}/train.py")
        goal, n = re.subn(r"this same\s+task, data and hardware",
                          f"the same model and hardware, but on other data (ClimbMix web text);\n   this profile "
                          f"trains on {ARGS.data or 'different data'}", goal)
        assert n == 1 or ARGS.control, "one-shot-goal.md wording changed"
        goal = goal.replace("for this task and hardware", "for this model and hardware (learned on other data)")
    goal = goal.replace("af knowledge table neuron", f"af knowledge table {M['spec']['type']}")
    if NODE_NAME != "aws-trn2":   # the knowledge was learned on Trainium: say so on other hardware
        goal, n = re.subn(r"this same\s+task, data and hardware", "this same task and data, mostly on Trainium;\n   "
                          f"tables learned on this {M['hardware']}, if any, come first", goal)
        assert n == 1 or ARGS.profile != "aws-baseline" or ARGS.control, "one-shot-goal.md wording changed"
        goal = goal.replace("for this task and hardware", "for this task (learned on Trainium)")
    if ARGS.control:
        goal += "\nThis is a no-knowledge control: the generic AGENTS.md knowledge step does not apply. " \
                "Do not read knowledge tables, references, other workspaces, agent memories, or this study's results.\n"
    goal += "\nOnly use af, file reads and edits in this workspace. Use only the configured execution node. " \
            "No cloud changes, new resources, external data uploads, or access to other test workspaces. " \
            "Never change the data, tokenizer, evaluation, or run-budget environment variables. " \
            "Count failed launches in the budget of three agent runs.\n"
    (WS / "goal.md").write_text(goal + "\nThis session is headless: run af commands in the foreground. "
                                  "If a tool yields a running command session, resume it with waits of about "
                                  "60 seconds. Do not repeatedly launch af log/status commands to wait.\n")


def main() -> int:
    require_clean_start()
    require_installed_matches_repo()
    setup()
    check_clean_workspace()
    if ARGS.prepare_only:
        write_goal()
        log(f"manual workspace ready in {WS}; run baseline r001, then af research {ARGS.agent} --goal-file goal.md --node {NODE_NAME}")
        return 0
    version = af_version()
    log(f"full30 {NODE_NAME}: clean start in {WS}; af {version}")
    db = lambda: sqlite3.connect(WS / "af.db")  # noqa: E731
    state = db().execute("SELECT status FROM runs WHERE name='r001'").fetchone()
    if state and state[0] == "running":           # started earlier: wait for it, do not start another
        log("full30: waiting for the baseline r001")
        af(WS, "wait", "r001", "--every", "30", check=False)
    elif not state or state[0] != "done":
        if NODE_NAME == "aws-trn2":
            wait_idle()
        log(f"full30 {NODE_NAME}: baseline r001 (AWS train.py, 30 minutes)")
        af(WS, "run", "--node", NODE_NAME, "--name", "r001", "--every", "30",
           "-m", "AWS baseline: original train.py, 30 minutes", check=False)
    baseline = db().execute("SELECT status,metric,log_tail FROM runs WHERE name='r001'").fetchone()
    if baseline is None or baseline[0] != "done" or baseline[1] is None:
        reason = "missing baseline" if baseline is None else f"baseline {baseline[0]}, no usable score"
        log(f"full30 {NODE_NAME}: {reason}; fresh retry required")
        if baseline and baseline[2]:
            log(baseline[2])
        record_result(version, None, None, 0, reason)
        return 1
    base = baseline[1]
    log(f"full30 {NODE_NAME}: baseline {base:.6f}")
    if db().execute("SELECT COUNT(*) FROM sessions WHERE ended_at IS NOT NULL").fetchone()[0]:
        return
    if NODE_NAME == "aws-trn2":
        wait_idle()
    write_goal(base)
    env = session_env(AF_BIN)
    if ARGS.seed_from:
        env["AF_RUN_LIMIT"] = "1"
    cmd = ["af", "research", ARGS.agent, "--goal-file", "goal.md", "--node", NODE_NAME, "--",
           *agent_options(ARGS.agent)]
    log(f"full30 {NODE_NAME}: {ARGS.agent} session starts")
    proc = subprocess.Popen([sys.executable, str(REPO / "demo" / "record.py"), str(WS / "session"), "--agent",
                             "--cwd", str(WS), "--prompt", "$ ", "--", *cmd], env=env, start_new_session=True)
    stop = threading.Event()

    def watchdog():
        while not stop.wait(60):
            n = db().execute("SELECT COUNT(*) FROM runs WHERE session IS NOT NULL").fetchone()[0]
            if n > RUNS:
                log(f"full30 {NODE_NAME}: stopping the session ({n} runs)")
                os.killpg(proc.pid, signal.SIGTERM)
                return
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        code = proc.wait(timeout=90 * 60)
    except subprocess.TimeoutExpired:
        log(f"full30 {NODE_NAME}: agent timeout; collect any detached run with af wait")
        os.killpg(proc.pid, signal.SIGTERM)
        code = proc.wait()
    stop.set()
    rows, best = full_results(WS)
    seed_verified = verify_seed_run() if ARGS.seed_from else True
    for r in rows:
        log(f"full30 {NODE_NAME}: {r[0]} {r[1]} {r[2]} {(r[3] or '')[:80]}")
    scored = ("; source verified: only initialization SEED changed" if seed_verified else
              "; seed protocol not verified: do not count as a controlled replication") if ARGS.seed_from else "; one full run, no seed reruns"
    outcome = f"agent exit {code}" + ("; no scored full run" if best is None else scored)
    record_result(version, base, best, len(rows) - 1, outcome)
    return 0 if code == 0 and best is not None and seed_verified else 1


if __name__ == "__main__":
    sys.exit(main())
