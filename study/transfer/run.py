# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Does memory help on new data? Plain autoresearch vs AutonomousFrontier on Trainium.

For each dataset: one shared baseline, then agent sessions in fresh workspaces, in the order
A1, B1, A2, B2 (and C1, C2 with --arms C1,C2: af with memory and knowledge but no feedback). Arm A follows AWS's autoresearch program (program_plain.md) with no briefing, no
knowledge and no feedback, and can only run, restore and edit. Arm B follows af's AGENTS.md with
af's briefing, the Trainium Table of Knowledge and two human feedback entries. Same agent, same
script, same node, 8 runs of 180 s each. Resumable: finished steps are skipped.

    python study/transfer/run.py tinystories [wikitext code]
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STUDY = Path.home() / "af-study"
AF_BIN = Path(os.environ.get("AF_BIN_DIR") or Path.home() / "af-demo-env" / "bin")   # which installed af
HOST = os.environ.get("AF_TRN2_SSH", "ubuntu@<trn2-host>")  # your Trainium SSH target
NODE = {"type": "neuron", "subtype": "trn2", "ssh": HOST,
        "activate": "source /home/ubuntu/workspace/native_venv/bin/activate", "python": "python",
        "command": "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=4 {script}"}
DESCRIBE = {"tinystories": "TinyStories, simple English short stories",
            "wikitext": "WikiText-103, Wikipedia articles",
            "code": "Python source code"}
ORDER = ["A1", "B1", "A2", "B2"]
RUNS = 8
SESSION_HOURS = 2.5
FEEDBACK = ["Each run trains for only 180 seconds: prefer changes that help early training (learning rates, "
            "warmup, schedule) before architecture.",
            "Avoid changing tensor shapes (depth, width, batch, sequence length) unless the gain is worth it: "
            "on Trainium each new shape recompiles and uses up the budget."]
GOAL = """Lower public_val_bpb of the {profile} training profile on Trainium (node aws-trn2). The data is {desc}.
Budget: {runs} runs of 180 seconds each (TIME_BUDGET is set; keep it). The baseline r001 scored {base:.6f}.
Run each experiment in the foreground with a 30-minute command timeout; a run takes about 5 to 10 minutes.
Stop after {runs} runs and summarize what you tried and what worked."""
TOOLS = {"A": "Bash(af run:*),Bash(af checkout:*),Bash(af log:*),Read,Edit,Write,Glob,Grep",
         "B": "Bash(af:*),Read,Edit,Write,Glob,Grep",
         "C": "Bash(af:*),Read,Edit,Write,Glob,Grep"}   # C: af with memory and knowledge, no feedback


def af(ws: Path, *args, check=True) -> str:
    env = dict(os.environ, PATH=f"{AF_BIN}:{os.environ['PATH']}", AF_NO_MEMORY_LOG="1")
    r = subprocess.run([str(AF_BIN / "af"), *args], cwd=ws, env=env, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"af {' '.join(args)} failed in {ws}:\n{r.stdout}{r.stderr}")
    return r.stdout


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}", flush=True)


def configure(ws: Path, ds: str, name: str) -> None:
    cfg = json.loads((ws / "af.json").read_text())
    cfg.update(profile=f"docs-{ds}", default_node="aws-trn2", settings={"TIME_BUDGET": 180})
    cfg["controller"]["python"] = str(AF_BIN / "python")
    cfg["execution_nodes"] = {"aws-trn2": dict(NODE, path=f"/home/ubuntu/af-study/{ds}-{name}")}
    (ws / "af.json").write_text(json.dumps(cfg, indent=2) + "\n")


def node_idle() -> bool:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, "pgrep -f '[t]orchrun|[n]euronx-cc' >/dev/null && echo busy || echo idle"],
                       capture_output=True, text=True)
    return r.stdout.strip() == "idle"


def wait_idle() -> None:
    while not node_idle():
        log("aws-trn2 is busy (another run); waiting")
        time.sleep(60)


def baseline(ds: str) -> float:
    seed = STUDY / f"{ds}-seed"
    configure(seed, ds, "seed")
    db = sqlite3.connect(seed / "af.db")
    row = db.execute("SELECT metric FROM runs WHERE name='r001' AND status='done'").fetchone()
    if row:
        return row[0]
    wait_idle()
    log(f"{ds}: baseline r001")
    af(seed, "run", "--node", "aws-trn2", "--name", "r001", "--every", "15", "-m", "baseline: the profile as built")
    return sqlite3.connect(seed / "af.db").execute("SELECT metric FROM runs WHERE name='r001'").fetchone()[0]


def workspace(ds: str, arm: str) -> Path:
    ws = STUDY / ds / arm
    if (ws / "af.json").exists():
        return ws
    seed = STUDY / f"{ds}-seed"
    ws.parent.mkdir(parents=True, exist_ok=True)
    af(STUDY / ds, "init", arm, "--no-knowledge")   # each arm gets exactly the knowledge the design says
    configure(ws, ds, arm)
    shutil.copytree(seed / "profiles" / f"docs-{ds}", ws / "profiles" / f"docs-{ds}")
    shutil.copytree(seed / "dataprep" / ds / "dataset", ws / "dataprep" / ds / "dataset")
    shutil.copy(seed / "af.db", ws / "af.db")            # the shared baseline r001
    if arm.startswith("A"):
        (ws / "AGENTS.md").write_text((HERE / "program_plain.md").read_text())
        base = sqlite3.connect(ws / "af.db").execute("SELECT metric FROM runs WHERE name='r001'").fetchone()[0]
        (ws / "results.tsv").write_text(f"run\tval_bpb\tstatus\tdescription\nr001\t{base:.6f}\tkeep\tbaseline\n")
    else:
        af(ws, "knowledge", "import", "neuron-trn2")
        if arm.startswith("B"):
            for text in FEEDBACK:
                af(ws, "feedback", "add", text, "--by", "study")
    return ws


def watchdog(ws: Path, proc: subprocess.Popen, stop: threading.Event) -> None:
    """Stop a session that starts more than RUNS runs, or runs too long."""
    started = time.time()
    while not stop.wait(30):
        try:
            n = sqlite3.connect(ws / "af.db").execute(
                "SELECT COUNT(*) FROM runs WHERE session IS NOT NULL").fetchone()[0]
        except sqlite3.Error:
            continue
        if n > RUNS or time.time() - started > SESSION_HOURS * 3600:
            log(f"{ws}: stopping the session ({n} runs, {(time.time() - started) / 60:.0f} min)")
            os.killpg(proc.pid, signal.SIGTERM)
            for (name,) in sqlite3.connect(ws / "af.db").execute("SELECT name FROM runs WHERE status='running'"):
                af(ws, "stop", name, check=False)
            return


def session(ds: str, arm: str, base: float) -> None:
    ws = workspace(ds, arm)
    con = sqlite3.connect(ws / "af.db")
    if con.execute("SELECT COUNT(*) FROM sessions WHERE ended_at IS NOT NULL").fetchone()[0]:
        return
    wait_idle()
    goal = GOAL.format(profile=f"docs-{ds}", desc=DESCRIBE[ds], runs=RUNS, base=base)
    if arm.startswith("A"):
        goal += "\nFollow AGENTS.md (the autoresearch program)."
    (ws / "goal.md").write_text(goal + "\n")
    cmd = ["af", "research", "claude", "--goal-file", "goal.md", "--node", "aws-trn2"]
    if arm.startswith("A"):
        cmd.append("--no-briefing")
    cmd += ["--", "-p", "--allowedTools", TOOLS[arm[0]], "--output-format", "stream-json", "--verbose"]
    env = dict(os.environ, PATH=f"{AF_BIN}:{os.environ['PATH']}", BASH_DEFAULT_TIMEOUT_MS="1800000",
               BASH_MAX_TIMEOUT_MS="1800000")
    log(f"{ds} {arm}: session starts")
    proc = subprocess.Popen([sys.executable, str(REPO / "demo" / "record.py"), str(ws / "session"), "--agent",
                             "--cwd", str(ws), "--prompt", "$ ", "--", *cmd], env=env, start_new_session=True)
    stop = threading.Event()
    threading.Thread(target=watchdog, args=(ws, proc, stop), daemon=True).start()
    proc.wait()
    stop.set()
    n = sqlite3.connect(ws / "af.db").execute("SELECT COUNT(*), MIN(metric) FROM runs WHERE session IS NOT NULL").fetchone()
    log(f"{ds} {arm}: session ended, {n[0]} runs, best {n[1]}")


def noise(ds: str) -> None:
    """Two identical reruns of the baseline: how much the score moves by itself on this dataset."""
    seed = STUDY / f"{ds}-seed"
    for name in ("noise1", "noise2"):
        if sqlite3.connect(seed / "af.db").execute("SELECT 1 FROM runs WHERE name=? AND status='done'",
                                                   (name,)).fetchone():
            continue
        wait_idle()
        log(f"{ds}: {name} (rerun of the baseline)")
        af(seed, "checkout", "r001", check=False)
        af(seed, "run", "--node", "aws-trn2", "--name", name, "--parent", "r001", "--every", "15",
           "-m", "noise: identical rerun of the baseline", check=False)


def main() -> None:
    args = sys.argv[1:]
    global ORDER
    if args[:1] == ["--arms"]:
        ORDER, args = args[1].split(","), args[2:]
    for ds in args or ["tinystories"]:
        if not (STUDY / f"{ds}-seed" / "profiles" / f"docs-{ds}").exists():
            raise SystemExit(f"build the {ds} seed first (af dataset build {ds} in {STUDY / (ds + '-seed')})")
        base = baseline(ds)
        log(f"{ds}: baseline {base:.6f}")
        for arm in ORDER:
            session(ds, arm, base)
        noise(ds)
    log("study done")


if __name__ == "__main__":
    main()
