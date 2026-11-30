# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""CUDA to Trainium with a script af has never seen: nanoGPT on TinyStories.

    python study/migrate30/run.py gpu      # the script as written, 30 minutes on the GB10 (the GPU reference)
    python study/migrate30/run.py port     # a fresh agent ports a copy to Trainium (af migrate start), one 30-min run

Both use new workspaces with the nanogpt-cuda profile (nanoGPT's model.py unchanged; train.py wired to the
profile's data and scoring) copied from the TinyStories data workspace. Uses the af in AF_BIN_DIR.
"""
from __future__ import annotations

import json
import argparse
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VERSION = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
sys.path.insert(0, str(REPO))
from study.session import agent_options, full_results, require_fresh, require_installed, session_env
sys.path.insert(0, str(REPO / "study" / "transfer"))
from run import NODE, af, log, wait_idle  # noqa: E402

AF_BIN = Path(os.environ.get("AF_BIN_DIR") or Path.home() / "af-env" / "bin")
DATA = Path.home() / "af-data-tinystories"
PROFILE = "nanogpt-cuda"
GPU = {"dgx-gb10": {"type": "cuda", "subtype": "gb10", "ssh": "dlyog@dgx1", "path": "/home/dlyog/af-nanogpt",
                    "activate": "source /home/dlyog/autonomous-frontier/.venv/bin/activate", "python": "python",
                    "command": "torchrun --standalone --nproc_per_node=1 {script}"}}
RUNS = 3


def clone_training_batches(text: str) -> str:
    """nanoGPT prefetches before backward; af's reusable buffers need independent ownership."""
    old = "    return x, y\n"
    if text.count(old) != 1:
        raise ValueError("nanoGPT get_batch adapter changed; inspect it before applying the ownership fix")
    return text.replace(old, "    # nanoGPT fetches the next batch before backward; preserve saved tensors.\n"
                        "    return x.clone(), y.clone()\n")


def correct_evaluation_input(text: str) -> str:
    """Preserve trusted evaluation; only fix nanoGPT's discarded internal loss input dtype."""
    old = "logits, _ = self.gpt(idx, idx)"
    if text.count(old) != 1:
        raise ValueError("nanoGPT logits adapter changed; inspect it before correcting its dummy targets")
    return text.replace(old, "logits, _ = self.gpt(idx, idx.long())")


def workspace(ws: Path, nodes: dict, knowledge: bool, safe_loader: bool = False) -> None:
    require_fresh(ws)
    require_installed(REPO, AF_BIN)
    af(Path.home(), "init", str(ws), *([] if knowledge else ["--no-knowledge"]))
    shutil.copytree(DATA / "profiles" / PROFILE, ws / "profiles" / PROFILE)
    if safe_loader:
        script = ws / "profiles" / PROFILE / "train.py"
        script.write_text(correct_evaluation_input(clone_training_batches(script.read_text())))
    data = json.loads((ws / "profiles" / PROFILE / "profile.json").read_text())["data"]["path"]
    shutil.copytree(DATA / data, ws / data)
    cfg = json.loads((ws / "af.json").read_text())
    cfg.update(profile=PROFILE, default_node=next(iter(nodes)), settings={"TIME_BUDGET": 1800},
               execution_nodes=nodes)
    cfg["controller"]["python"] = str(AF_BIN / "python")
    (ws / "af.json").write_text(json.dumps(cfg, indent=2) + "\n")


def record_result(ws: Path, node: str, agent: str, base, best, outcome: str) -> None:
    fmt = lambda x: "-" if x is None else f"{x:.4f}"
    with open(REPO / "study/full30/iterations.md", "a") as f:
        f.write(f"| {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} | {node} | {ws.name} | {agent} | "
                f"af {VERSION}, nanoGPT migration | {fmt(base)} | {fmt(best)} | {outcome} |\n")


def gpu(args) -> int:
    ws = Path(args.ws).expanduser() if args.ws else Path.home() / "af-nanogpt-gpu"
    nodes = {name: dict(spec, path=f"/home/dlyog/{ws.name}") for name, spec in GPU.items()}
    workspace(ws, nodes, knowledge=False, safe_loader=args.safe_loader)
    label = "nanoGPT, batch ownership corrected and dummy target dtype fixed" if args.safe_loader else "nanoGPT as written"
    if args.check_first:
        log(f"migrate30: {label}, 3-minute adapter check before the full reference")
        af(ws, "run", "3min", "--node", "dgx-gb10", "--name", "r000", "--every", "30", "-m",
           f"check: {label}, model and loop unchanged", check=False)
        with sqlite3.connect(ws / "af.db") as con:
            check = con.execute("SELECT status,metric FROM runs WHERE name='r000'").fetchone()
        if not check or check[0] != "done" or check[1] is None:
            record_result(ws, "dgx-gb10", "none (GPU reference)", None, None,
                          "1 failed check; no full reference; fresh retry required")
            return 1
    log(f"migrate30: {label} on the GB10, 30 minutes")
    af(ws, "run", "--node", "dgx-gb10", "--name", "r001", "--every", "30", "-m",
       f"{label} (CUDA), 30 minutes on the GB10; model and loop unchanged", check=False)
    m = sqlite3.connect(ws / "af.db").execute("SELECT status, metric FROM runs WHERE name='r001'").fetchone()
    log(f"migrate30: nanoGPT on the GB10: {m}")
    score = m[1] if m and m[0] == "done" else None
    record_result(ws, "dgx-gb10", "none (GPU reference)", score, None,
                  f"{2 if args.check_first else 1} runs; {m[0] if m else 'missing'}; {label}; no seed reruns")
    return 0 if score is not None else 1


def port(args) -> int:
    ws = Path(args.ws).expanduser() if args.ws else Path.home() / "af-nanogpt-port"
    workspace(ws, {"aws-trn2": dict(NODE, path=f"/home/ubuntu/{ws.name}")},
              knowledge=not args.no_knowledge, safe_loader=args.safe_loader)
    g = Path(args.gpu_from).expanduser() / "af.db"
    gpu_row = sqlite3.connect(f"file:{g}?mode=ro", uri=True).execute(
        "SELECT metric FROM runs WHERE name='r001' AND status='done'").fetchone() if g.exists() else None
    gpu_score = gpu_row[0] if gpu_row else None
    note = ("Budget: up to two 3-minute check runs and ONE full 30-minute run on aws-trn2 (af run --node aws-trn2; "
            "TIME_BUDGET 1800 is set). Skip the parity step: the same script scored "
            f"{'%.4f' % gpu_score if gpu_score else 'unknown'} in 30 minutes on an NVIDIA GB10. Keep nanoGPT's model "
            "and training loop: port them and use the Table of Knowledge (af knowledge table neuron) for what Trainium "
            "needs (compile, recompiles, batch and memory, numerics); do not replace the script with a reference "
            "implementation. Run af commands in the foreground with a 60-minute timeout. Report the 30-minute score.")
    if args.no_knowledge:
        note = note.replace("and use the Table of Knowledge (af knowledge table neuron) for what Trainium "
                            "needs (compile, recompiles, batch and memory, numerics)",
                            "using your own knowledge of what Trainium needs")
        note += " This is a no-knowledge control: skip the generic knowledge step; do not read reference code or tables."
    note += " Only use af and file reads/edits in this workspace. Use the configured node only. " \
            "No new cloud resources, cloud changes, external data uploads, other test workspaces, or agent memories. " \
            "Keep data, tokenizer and evaluation unchanged. Do not change run-budget environment variables. " \
            "Failed launches count toward the three-run budget. If a tool yields a running command session, " \
            "resume it with waits of about 60 seconds rather than repeatedly launching af log/status."
    if args.safe_loader:
        note += " The GPU reference includes the adapter ownership fix: get_batch clones x/y because nanoGPT " \
                "prefetches before backward and af's loader reuses buffers. Its all-logits wrapper casts only " \
                "nanoGPT's discarded dummy loss targets to long; trusted prepare.py evaluation is unchanged. " \
                "Keep these correctness properties."
    wait_idle()
    env = session_env(AF_BIN)
    cmd = ["af", "migrate", "start", args.agent, "--node", "aws-trn2", "--note", note, "--",
           *agent_options(args.agent)]
    log(f"migrate30: {args.agent} ports nanoGPT to Trainium")
    proc = subprocess.Popen([sys.executable, str(REPO / "demo" / "record.py"), str(ws / "session"), "--agent",
                             "--cwd", str(ws), "--prompt", "$ ", "--", *cmd], env=env, start_new_session=True)
    stop = threading.Event()

    def watchdog():
        while not stop.wait(60):
            n = sqlite3.connect(ws / "af.db").execute("SELECT COUNT(*) FROM runs WHERE session IS NOT NULL").fetchone()[0]
            if n > RUNS:
                log(f"migrate30: stopping the session ({n} runs)")
                os.killpg(proc.pid, signal.SIGTERM)
                return
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        code = proc.wait(timeout=90 * 60)
    except subprocess.TimeoutExpired:
        log("migrate30: agent timeout; collect any detached run with af wait")
        os.killpg(proc.pid, signal.SIGTERM)
        code = proc.wait()
    stop.set()
    rows, best = full_results(ws)
    for r in rows:
        log(f"migrate30: {r[0]} {r[1]} {r[2]} {(r[3] or '')[:90]}")
    record_result(ws, "aws-trn2", args.agent, gpu_score, best,
                  f"{len(rows)} runs; agent exit {code}; "
                  + ("no scored full run" if best is None else "one full run, no seed reruns"))
    return 0 if code == 0 and best is not None else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("gpu", "port"))
    ap.add_argument("--agent", choices=("claude", "codex"), default="claude")
    ap.add_argument("--ws", help="new workspace (also gets a distinct path on the execution node)")
    ap.add_argument("--gpu-from", default=str(Path.home() / "af-nanogpt-gpu"), help="GPU reference workspace")
    ap.add_argument("--no-knowledge", action="store_true", help="optional migration control")
    ap.add_argument("--safe-adapters", "--safe-loader", dest="safe_loader", action="store_true",
                    help="fix batch ownership and dummy-loss target dtype; model, loop and trusted evaluation unchanged")
    ap.add_argument("--check-first", action="store_true", help="GPU reference: one 3-minute check before the full run")
    args = ap.parse_args()
    sys.exit({"gpu": gpu, "port": port}[args.mode](args))
