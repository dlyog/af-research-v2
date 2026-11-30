# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""`af`: run experiments on execution nodes and keep every result in one SQLite file."""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import os
import platform
import posixpath
import re
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from . import db, source
from . import service as control_center
from .nodes import Node

CONFIG = "af.json"
PKG = Path(__file__).resolve().parent         # the installed package: templates, knowledge, ui
TEMPLATES = PKG / "templates"
METRIC_LINE = re.compile(r"^\s*([A-Za-z_][\w./-]*)\s*[:=]\s*"
                         r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*$", re.M)


# -- project ---------------------------------------------------------------
class Project:
    def __init__(self, root: Path):
        self.root = root
        try:
            self.cfg = json.loads((root / CONFIG).read_text())
        except json.JSONDecodeError as e:
            sys.exit(f"af: {CONFIG} is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}")
        if not isinstance(self.cfg, dict):
            sys.exit(f"af: {CONFIG} must be a JSON object; see af.json.original")
        self.db_path = root / self.cfg.get("controller", {}).get("database", "af.db")
        # The training profile: --profile, then $AF_PROFILE, then af.json "profile", then aws-baseline.
        # A profile is a folder profiles/<name>/ with profile.json (data, tokenizer, evaluation,
        # metric, platforms, launch arguments), its baseline train.py, prepare.py and generate.py.
        name = (PROFILE_OVERRIDE or os.environ.get("AF_PROFILE") or self.cfg.get("profile")
                or ("aws-baseline" if (root / "profiles" / "aws-baseline").is_dir() else None))
        if name:
            self.profile, self.profile_dir = name, root / "profiles" / name
            if not (self.profile_dir / "profile.json").exists():
                have = sorted(d.name for d in (root / "profiles").glob("*") if (d / "profile.json").exists())
                sys.exit(f"af: no training profile {name!r}; profiles: {', '.join(have) or 'none'} "
                         f"(af profile list)")
            self.task_file = f"profiles/{name}/profile.json"
            self.script = f"profiles/{name}/train.py"
        else:  # a project without profiles/: task.json and the script named in af.json
            self.profile, self.profile_dir = self.cfg.get("profile_name", "default"), None
            self.task_file = "task.json"
            self.script = self.cfg.get("script", "train.py")
        task = root / self.task_file
        try:
            self.task = json.loads(task.read_text()) if task.exists() else {}
        except json.JSONDecodeError as e:
            sys.exit(f"af: {self.task_file} is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}")
        self.metric = self.task.get("metric") or self.cfg.get("metric", "val_bpb")
        goal = self.task.get("goal") or self.cfg.get("goal", "min")
        self.order = "DESC" if goal == "max" else "ASC"
        self.checkpoint = self.task.get("checkpoint", "final.pt")

    @classmethod
    def find(cls) -> "Project":
        here = Path.cwd().resolve()
        home = os.environ.get("AF_HOME")  # the folder af.sh lives in
        for d in [here, *here.parents, *([Path(home)] if home else [])]:
            if (d / CONFIG).exists():
                return cls(d)
        sys.exit(f"af: no {CONFIG} here or in a parent folder. Create a workspace first:\n"
                 f"  af init ~/af-work && cd ~/af-work")

    def con(self, readonly=False):
        return db.connect(self.db_path, readonly)

    def nodes(self) -> dict:
        nodes = self.cfg.get("execution_nodes")
        if not nodes or not isinstance(nodes, dict):
            sys.exit(f"af: no execution nodes in {CONFIG}. Define at least one under "
                     f"\"execution_nodes\" first; see configs/af.json.original and configs/af.json.example.*")
        if not getattr(self, "_hosts_checked", False):
            self._hosts_checked = True
            by_host: dict = {}
            for name, spec in nodes.items():
                by_host.setdefault(host_of(spec.get("ssh") if isinstance(spec, dict) else None), []).append(name)
            same = [names for names in by_host.values() if len(names) > 1]
            if same:
                sys.exit("af: one execution node per host. These entries in af.json are the same machine: "
                         + "; ".join(", ".join(n) for n in same))
        return nodes

    def node(self, name: str | None) -> Node:
        nodes = self.nodes()
        name = name or self.cfg.get("default_node") or next(iter(nodes))
        if name not in nodes:
            name = match_node(self, name) or name  # short names: dgx, trn2, gb10, neuron
        if name not in nodes:
            which = " (the default_node)" if name == self.cfg.get("default_node") else ""
            sys.exit(f"af: execution node {name!r}{which} is not defined in {CONFIG}. "
                     f"Define it under \"execution_nodes\" first. Defined: {', '.join(nodes)}.")
        unfilled = [k for k, v in nodes[name].items() if isinstance(v, str) and v.startswith("<")]
        if unfilled:
            sys.exit(f"af: fill in {', '.join(unfilled)} for node {name!r} in {CONFIG}")
        try:
            data = self.task.get("data", {})
            dataset = data.get("path") if data.get("source") == "local" else None
            spec = nodes[name]
            launch = self.task.get("launch") or {}
            return Node(name, spec, self.root,
                        dict(self.cfg, checkpoint=self.checkpoint, task_file=self.task_file, dataset=dataset,
                             profile_dir=str(self.profile_dir.relative_to(self.root)) if self.profile_dir else "",
                             profile_files=self.profile_files(),
                             args=launch.get(spec.get("type", ""), "")))
        except ValueError as e:
            sys.exit(f"af: {e}")

    def profile_files(self) -> list[str]:
        """Files a node needs for this profile (paths from the project root), besides the script."""
        if not self.profile_dir:
            return []
        own = [str(f.relative_to(self.root)) for f in sorted(self.profile_dir.rglob("*"))
               if f.is_file() and f.name not in ("profile.json", "train.py") and "baseline" not in f.parts
               and "__pycache__" not in f.parts and not f.name.startswith(".")]
        return own + [f for f in self.task.get("files", []) if (self.root / f).exists()]

    def best(self, con, n=1, node_type=None):
        """Best finished runs on the current metric; runs scored on another metric never compete."""
        extra, args = ("AND node_type=?", (node_type,)) if node_type else ("", ())
        return con.execute(f"SELECT * FROM runs WHERE status='done' AND metric IS NOT NULL "
                           f"AND metric_name=? AND profile=? {extra} ORDER BY metric {self.order} LIMIT ?",
                           (self.metric, self.profile, *args, n)).fetchall()


_LOCAL_NAMES = {"localhost", "127.0.0.1", "::1", platform.node().lower(),
                platform.node().lower().split(".")[0], socket.gethostname().lower()}


def host_of(ssh: str | None) -> str:
    """The machine an ssh target refers to; aliases are resolved with `ssh -G` (no connection made)."""
    if not ssh:
        return "this machine"
    target = ssh.split("@")[-1].lower()
    try:
        out = subprocess.run(["ssh", "-G", ssh], capture_output=True, text=True, timeout=5).stdout
        target = next((l.split()[1].lower() for l in out.splitlines() if l.startswith("hostname ")), target)
    except (OSError, subprocess.SubprocessError):
        pass
    return "this machine" if target in _LOCAL_NAMES or target.split(".")[0] in _LOCAL_NAMES else target


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def num(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def fmt(v):
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.6f}" if abs(v) < 1e4 else f"{v:.4g}"
    return "" if v is None else str(v)


ROWS_SHOWN = [0]   # rows printed by the current command, for the memory log


def table(rows, cols=None, width=70) -> None:
    show_table(rows, cols, width)


def show_table(rows, cols=None, width=70) -> None:
    rows = [dict(r) for r in rows]
    ROWS_SHOWN[0] += len(rows)
    if not rows:
        print("(no rows)")
        return
    cols = cols or list(rows[0])
    cells = [[fmt(r[c]).replace("\n", " ")[:width] for c in cols] for r in rows]
    w = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    print("  ".join("-" * x for x in w))
    for row in cells:
        print("  ".join(v.ljust(w[i]) for i, v in enumerate(row)))


# -- commands --------------------------------------------------------------
def cmd_init(a):
    """A folder with your own script: wrap it. Any other folder: a workspace with the bundled profiles."""
    import shutil
    root = Path(a.dir).expanduser().resolve() if a.dir else Path.cwd()
    root.mkdir(parents=True, exist_ok=True)
    own_script = (root / a.script).exists()
    if not own_script:
        copied = []
        for name in ("profiles", "tokenizers", "dataprep", "configs"):
            if not (root / name).exists():
                shutil.copytree(TEMPLATES / name, root / name,
                                ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
                copied.append(name + "/")
        if copied:
            print(f"wrote {' '.join(copied)}")
    if not (root / CONFIG).exists():
        if own_script:
            cfg = {"controller": {"name": platform.node(), "database": "af.db"},
                   "default_node": "local",
                   "execution_nodes": {"local": {"type": "cpu", "python": "python3"}},
                   "metric": a.metric, "goal": a.goal, "script": a.script,
                   # helper files the script imports, copied to the node before each run
                   "files": sorted(f.name for f in root.glob("*.py") if f.name != a.script),
                   "command": "{python} {script}"}
        else:
            mac = sys.platform == "darwin" and platform.machine() == "arm64"
            cfg = {"profile": "aws-baseline",
                   "controller": {"name": platform.node(), "database": "af.db", "python": sys.executable},
                   "default_node": "local",
                   "execution_nodes": {"local": {"type": "mps" if mac else "cpu", "subtype": platform.machine(),
                                                 "python": "python3", "command": "{python} {script}"}},
                   "settings": {"TIME_BUDGET": 300}}
        (root / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote {CONFIG}: runs on this machine until you add an execution node "
              f"(examples in {'configs/' if not own_script else TEMPLATES / 'configs'})")
    guide = (TEMPLATES / "AGENTS.md").read_text()
    claude = ("<!-- Copyright 2026 DLYog Lab Research Services LLC. "
              "SPDX-License-Identifier: Apache-2.0 -->\n@AGENTS.md\n")
    for name, text in (("AGENTS.md", guide), ("CLAUDE.md", claude)):
        if not (root / name).exists():
            (root / name).write_text(text)
            print(f"wrote {name}")
    Project(root).con().close()
    print(f"database ready: {Project(root).db_path.name}")
    if not own_script and not a.no_knowledge:   # a new workspace starts with the knowledge that ships with af
        p = Project(root)
        loaded = []
        for d in knowledge_sets(p):
            if (d / "table.json").exists():
                loaded.append(f"{d.name} ({load_table(p.con(), d.name, json.loads((d / 'table.json').read_text()))} rows)")
        if loaded:
            print(f"knowledge: {', '.join(loaded)}; see af knowledge table, or Knowledge in the Control Center")


# Hardware words a user may type, with their type and the example config to copy from.
HARDWARE = {
    "neuron": ("neuron", "trn2"), "trn2": ("neuron", "trn2"), "trn1": ("neuron", "trn2"),
    "trainium": ("neuron", "trn2"), "aws": ("neuron", "trn2"),
    "cuda": ("cuda", "gb10"), "gpu": ("cuda", "gb10"), "nvidia": ("cuda", "gb10"),
    "dgx": ("cuda", "gb10"), "gb10": ("cuda", "gb10"), "h100": ("cuda", "gb10"), "a100": ("cuda", "gb10"),
    "mps": ("mps", "mps"), "mac": ("mps", "mps"), "apple": ("mps", "mps"), "mlx": ("mps", "mps"),
    "cpu": ("cpu", "cpu"), "linux": ("cpu", "cpu"),
}

DURATION = re.compile(r"^(\d+(?:\.\d+)?)(s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)$")
FILLER = {"training", "train", "on", "for", "a", "run"}
ALIASES = {"mac": "mps", "apple": "mps", "gpu": "cuda", "nvidia": "cuda", "trainium": "neuron"}


def match_node(p: Project, word: str):
    """The node a word names (any part of its name, its type or subtype), or None."""
    w = word.lower()
    w = ALIASES.get(w, w)
    hits = [name for name, spec in p.nodes().items()
            if w == name.lower() or w in name.lower().split("-")
            or w == str(spec.get("type", "")).lower() or w == str(spec.get("subtype", "")).lower()]
    if len(hits) > 1:
        sys.exit(f"af: {word!r} matches several nodes: {', '.join(hits)}; use the full name")
    return hits[0] if hits else None


LOG_WORDS = FILLER | {"log", "logs", "view", "show", "the", "of", "latest", "last", "run"}
FOLLOW_WORDS = {"live", "follow", "tail"}


def pick_run(p: Project, con, words):
    """A run from plain words: a run name, or a node (its latest run). Default: latest run."""
    run_name, node, follow = None, None, False
    for word in words:
        w = word.lower()
        if w in LOG_WORDS:
            continue
        if w in FOLLOW_WORDS:
            follow = True
        elif con.execute("SELECT 1 FROM runs WHERE name=?", (word,)).fetchone():
            run_name = word
        elif match_node(p, word):
            node = match_node(p, word)
        else:
            sys.exit(f"af: don't understand {word!r}. Give a run name (see `af q recent`) "
                     f"or a node: {', '.join(p.nodes())}.")
    if run_name:
        return get_run(con, run_name), follow
    row = (con.execute("SELECT * FROM runs WHERE node=? ORDER BY started_at DESC LIMIT 1",
                       (node,)).fetchone() if node else
           con.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone())
    if row is None:
        sys.exit(f"af: no runs yet{' on ' + node if node else ''}")
    return row, follow


def read_words(p: Project, words):
    """Turn plain words into (node name, seconds): `5min dgx`, `trn2`, `training 30m on gb10`."""
    node, seconds = None, None
    for word in words:
        w = word.lower()
        m = DURATION.match(w)
        if m:
            unit = m.group(2)[0]
            seconds = round(float(m.group(1)) * {"s": 1, "m": 60, "h": 3600}[unit])
            continue
        if w in FILLER:
            continue
        hit = match_node(p, word)
        if hit:
            node = hit
        elif word.lower() in HARDWARE:
            kind, example = HARDWARE[word.lower()]
            sys.exit(f"af: no execution node for {word!r} ({kind}) in {CONFIG}. Define one under "
                     f"\"execution_nodes\" first; see af.json.example.{example}. "
                     f"Defined: {', '.join(p.nodes())}.")
        else:
            sys.exit(f"af: don't understand {word!r}. Use a time (90s, 5min, 1h) and/or a node: "
                     f"{', '.join(p.nodes())}. Name a run with --name.")
    return node, seconds


def cmd_run(a):
    p = Project.find()
    con = p.con()
    node_word, seconds = read_words(p, a.words)
    if a.node and node_word and a.node != node_word:
        sys.exit(f"af: --node {a.node} and {node_word!r} disagree")
    a.node = a.node or node_word
    script = Path(a.script or p.script)
    text = (p.root / script).read_text()
    # af.json "settings" are defaults for every profile whose script has them; the profile's own
    # "settings" come next; plain words and --set override both for this run
    known = source.settings(text)
    changes = {k: repr(v) for k, v in (p.cfg.get("settings") or {}).items() if k in known}
    changes.update({k: repr(v) for k, v in (p.task.get("settings") or {}).items()})
    if seconds is not None:
        changes["TIME_BUDGET"] = str(seconds)
    if a.include_compile_time:
        changes["SKIP_COMPILE_TIME"] = "False"
    changes.update(kv.split("=", 1) for kv in a.set or [])
    if changes:
        try:
            text = source.apply_settings(text, changes)
        except (KeyError, ValueError) as e:
            sys.exit(f"af: {e}")
    if a.parent == "none":
        parent = None
    elif a.parent:
        parent = a.parent
        if not con.execute("SELECT 1 FROM runs WHERE name=?", (parent,)).fetchone():
            sys.exit(f"af: no run named {parent!r}")
    else:  # default parent: the best run on the same kind of hardware
        best = p.best(con, node_type=p.node(a.node or node_word).type)
        parent = best[0]["name"] if best else None
    if a.name and con.execute("SELECT 1 FROM runs WHERE name=?", (a.name,)).fetchone():
        sys.exit(f"af: run {a.name!r} already exists")
    if parent:   # settings that differ from the parent although not set for this run (the working train.py)
        mine = source.settings(text)
        prev = {r["key"]: r["value"] for r in con.execute("SELECT key, value FROM params WHERE run=?", (parent,))}
        given = {kv.split("=", 1)[0] for kv in a.set or []} | ({"TIME_BUDGET"} if seconds is not None else set())
        drift = [f"{k} {prev[k]} -> {repr(v)}" for k, v in mine.items()
                 if k in prev and k not in given and prev[k] != repr(v)]
        if drift:
            print(f"note: compared with parent {parent}, this run also changes (from train.py, not --set): "
                  + "; ".join(drift[:6]) + ("; ..." if len(drift) > 6 else "")
                  + f"\n  To start from {parent} exactly: af checkout {parent}", file=sys.stderr)
    node = p.node(a.node)
    refresh(p, con, node.name)  # a run that has just finished frees the node
    busy = con.execute("SELECT name, started_at FROM runs WHERE node=? AND status='running'", (node.name,)).fetchone()
    if busy:  # one run at a time per node: a second one would find the accelerator in use
        sys.exit(f"af: {node.name} is busy with {busy['name']} (started {busy['started_at']} UTC). "
                 f"Wait for it (af wait {busy['name']}), stop it (af stop {busy['name']}), or use another node.")
    other = node.busy()   # another workspace, or something outside af, is training on this machine
    if other:
        sys.exit(f"af: {node.name} is already training (not a run of this workspace):\n  "
                 + other.replace("\n", "\n  ") + "\n  Wait until it ends, or use another node.")
    # Headless studies can impose a budget before launch, rather than killing a fourth run later.
    sid = session_id()
    if sid is not None:
        if os.environ.get("AF_RUN_DEADLINE") and time.time() >= float(os.environ["AF_RUN_DEADLINE"]):
            sys.exit("af: study launch deadline reached; collect existing runs and summarize")
        limit = os.environ.get("AF_RUN_LIMIT")
        if limit and con.execute("SELECT COUNT(*) FROM runs WHERE session=?", (sid,)).fetchone()[0] >= int(limit):
            sys.exit(f"af: session run budget ({limit}) exhausted; summarize")
        full_limit = os.environ.get("AF_FULL_RUN_LIMIT")
        if full_limit and float(source.settings(text).get("TIME_BUDGET", 0)) >= 1800:
            count = con.execute("SELECT COUNT(*) FROM runs r JOIN params p ON p.run=r.name "
                                "WHERE r.session=? AND p.key='TIME_BUDGET' AND p.num >= 1800", (sid,)).fetchone()[0]
            if count >= int(full_limit):
                sys.exit(f"af: session full-run budget ({full_limit}) exhausted; summarize")
    name = launch(p, con, p.node(a.node), text, script.name, a.name or next_name(con), parent,
                  a.why, a.by)
    if not a.detach:
        wait(p, [name], a.every)
        if con.execute("SELECT status FROM runs WHERE name=?", (name,)).fetchone()[0] != "done":
            sys.exit(1)


def next_name(con, stem=None) -> str:
    count = con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    k = 2
    while True:
        name = f"{stem}-{k}" if stem else f"r{count + 1:03d}"
        if not con.execute("SELECT 1 FROM runs WHERE name=?", (name,)).fetchone():
            return name
        count, k = count + 1, k + 1


def launch(p, con, node, text, script_name, name, parent, why, by) -> str:
    """Record a run and its settings and code changes, then start it on the node."""
    sha = source.sha(text)
    with con:
        con.execute("INSERT OR IGNORE INTO sources VALUES (?,?)", (sha, text))
        con.execute("INSERT INTO runs (name,parent,node,node_type,node_subtype,status,why,author,"
                    "source_sha,started_at,metric_name,profile,session) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (name, parent, node.name, node.type, node.subtype, "running", why,
                     by or os.environ.get("AF_AUTHOR") or getpass.getuser(), sha, now(), p.metric, p.profile,
                     session_id()))
        for k, v in source.settings(text).items():
            con.execute("INSERT INTO params VALUES (?,?,?,?)", (name, k, repr(v), num(v)))
        old = con.execute("SELECT s.text FROM runs r JOIN sources s ON s.sha=r.source_sha "
                          "WHERE r.name=?", (parent,)).fetchone() if parent else None
        base = p.profile_dir / "baseline" / "train.py" if p.profile_dir else None
        if parent and old is None and base and base.exists():
            old = (base.read_text(),)  # an imported parent keeps no source: compare with the profile's baseline
        if old:
            for block, kind, diff in source.code_changes(old[0], text):
                con.execute("INSERT INTO code_changes VALUES (?,?,?,?)", (name, block, kind, diff))
    try:
        node.launch(name, script_name, text)
    except Exception as e:
        with con:
            con.execute("UPDATE runs SET status='failed', finished_at=?, log_tail=? WHERE name=?",
                        (now(), f"launch failed: {e}", name))
        sys.exit(f"af: {e}")
    print(f"{name} started on {node.name} (parent: {parent or 'none'})")
    return name


# Known causes of a failed run: (pattern in the log, what it means and what to do)
FAILURE_HINTS = [
    (r"cores busy|Neuron Core\(s\) not available", "the accelerator was busy with another run; "
     "wait for it (af status) or stop it, then start again"),
    (r"CUDA out of memory|OutOfMemoryError|out of memory|Killed", "out of memory: lower the batch size "
     "(e.g. DEVICE_BATCH_SIZE) or the model size"),
    (r"No module named", "a Python package is missing in the node's environment (af.json \"activate\"); "
     "run af check NODE"),
    (r"FileNotFoundError|No such file", "a file is missing on the node; af prepare NODE copies the profile and data"),
    (r"CUDA error|NCCL error", "a GPU error; af check NODE, and look at the node's driver"),
]
NOISE = re.compile(r"Warning: Warning only once|Overriding a previously|operator: aten|registered at|dispatch key|"
                   r"previous kernel|new kernel|nrt_infodump|FutureWarning|return func")
ERROR_LINE = re.compile(r"Traceback|\bERROR\b|Error:|Error\b.*:|Exception|Killed|not available", re.I)


def failure_summary(log: str) -> tuple[str, str, str]:
    """(first error line, hint, an excerpt around it) from a failed run's log."""
    lines = [l for l in log.splitlines() if l.strip() and not NOISE.search(l)]
    first = next((i for i, l in enumerate(lines) if ERROR_LINE.search(l) and "torch/distributed" not in l), None)
    if first is None:
        return "", "", ""
    if lines[first].startswith("Traceback"):  # the cause of a traceback is its last line
        end = next((j for j in range(first + 1, len(lines)) if not lines[j].startswith((" ", "\t"))), first)
        cause, excerpt = lines[end], lines[first:end + 1][-14:]
    else:
        cause, excerpt = lines[first], lines[first:first + 6]
    hint = next((h for pat, h in FAILURE_HINTS if re.search(pat, log, re.I)), "")
    return cause.strip()[:300], hint, "\n".join(excerpt)


def collect(p: Project, con, run) -> bool:
    """Record a finished run. Returns False if it is still running."""
    node = p.node(run["node"])
    done = node.poll(run["name"])
    if done is None:
        return False
    rc, seconds = done
    log = node.log(run["name"])
    metrics = {k: float(v) for k, v in METRIC_LINE.findall(log)}
    metric = metrics.get(p.metric)
    status = "done" if rc == 0 and metric is not None else "failed"
    tail = "\n".join(log.splitlines()[-40:])
    cause = hint = ""
    if status == "failed":  # keep the real error, not only torchrun's summary at the end
        cause, hint, excerpt = failure_summary(log)
        if cause:
            tail = (f"CAUSE: {cause}\n" + (f"HINT: {hint}\n" if hint else "")
                    + f"--- first error ---\n{excerpt}\n--- end of log ---\n" + "\n".join(log.splitlines()[-25:]))
    with con:
        con.execute("UPDATE runs SET status=?, finished_at=?, seconds=?, metric=?, exit_code=?, "
                    "log_tail=? WHERE name=?",
                    (status, now(), seconds, metric, rc, tail, run["name"]))
        con.executemany("INSERT OR REPLACE INTO metrics VALUES (?,?,?)",
                        [(run["name"], k, v) for k, v in metrics.items()])
    row = con.execute("SELECT * FROM run_deltas WHERE name=?", (run["name"],)).fetchone()
    delta = f"  ({row['delta']:+.6f} vs {row['parent']})" if row["delta"] is not None else ""
    shown = f"{p.metric} {metric:.6f}{delta}" if metric is not None else f"exit {rc}, no {p.metric}"
    print(f"{run['name']} {status}: {shown}")
    if cause:
        print(f"  cause: {cause}" + (f"\n  hint:  {hint}" if hint else ""))
    saved = re.search(r"^checkpoint_path:\s*(\S+)", log, re.M)
    if saved and status == "done":
        where = f"{node.ssh}:" if node.ssh else ""
        print(f"  model: {where}{posixpath.join(node.dir, saved.group(1))}")   # the path may be absolute
    hook = p.cfg.get("on_done")
    if hook:
        subprocess.run(hook.format(run=run["name"], status=status, metric=fmt(metric)),
                       shell=True, cwd=p.root)
    return True


LOST_PATIENCE = 3600   # seconds without reaching a machine before af wait gives up (the run goes on)


def wait(p: Project, names, every: float) -> None:
    """Until the runs finish. A lost connection is waited out: runs live on their machine, not on af."""
    from .nodes import ConnectionLost
    con = p.con()
    pending = set(names)
    lost_since: dict = {}
    while pending:
        for name in sorted(pending):
            run = con.execute("SELECT * FROM runs WHERE name=?", (name,)).fetchone()
            try:
                if run is None or run["status"] != "running" or collect(p, con, run):
                    pending.discard(name)
                lost_since.pop(name, None)
            except ConnectionLost as e:
                if name not in lost_since:
                    lost_since[name] = time.time()
                    print(f"connection to {run['node']} lost ({e}); {name} keeps running there. Retrying...",
                          file=sys.stderr, flush=True)
                elif time.time() - lost_since[name] > LOST_PATIENCE:
                    sys.exit(f"af: {run['node']} unreachable for {LOST_PATIENCE // 60} min; {name} may still be "
                             f"running there. Collect it later: af wait {name}  (or af sync)")
        if pending:
            time.sleep(max(every, 15) if lost_since else every)


def refresh(p: Project, con, node: str | None = None) -> None:
    """Record runs that finished since we last looked, so results are never stale."""
    rows = con.execute("SELECT * FROM runs WHERE status='running'" + (" AND node=?" if node else ""),
                       (node,) if node else ()).fetchall()
    nodes = {}
    for run in rows:
        if run["node"] not in p.nodes():
            continue
        n = nodes.setdefault(run["node"], p.node(run["node"]))
        if n.reachable():
            try:
                collect(p, con, run)
            except RuntimeError:
                pass


def running(con):
    return [r["name"] for r in con.execute("SELECT name FROM runs WHERE status='running'")]


def cmd_wait(a):
    p = Project.find()
    names = a.runs or running(p.con())
    if not names:
        print("nothing is running")
    wait(p, names, a.every)


def cmd_sync(a):
    p = Project.find()
    con = p.con()
    left = [n for n in running(con)
            if not collect(p, con, con.execute("SELECT * FROM runs WHERE name=?", (n,)).fetchone())]
    print(f"still running: {', '.join(left)}" if left else "nothing is running")


def stop(p, con, run, reason="stopped") -> None:
    if run["node"] in p.nodes():
        node = p.node(run["node"])
        if node.reachable():
            node.cancel(run["name"])
        else:
            reason += " (node offline)"
    with con:
        con.execute("UPDATE runs SET status='failed', finished_at=?, log_tail=? WHERE name=?",
                    (now(), reason, run["name"]))
    print(f"{run['name']} {reason}")


def get_run(con, name, need_running=False):
    run = (con.execute("SELECT * FROM runs WHERE name=?", (name,)).fetchone() if name else
           con.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone())
    if run is None:
        sys.exit(f"af: no run named {name!r}" if name else "af: no runs yet")
    if need_running and run["status"] != "running":
        sys.exit(f"af: {run['name']} is not running")
    return run


def cmd_stop(a):
    p = Project.find()
    con = p.con()
    stop(p, con, get_run(con, a.run, need_running=True))


def cmd_restart(a):
    """Stop a run if it is still going, then start its exact script again as a new run."""
    p = Project.find()
    con = p.con()
    run = get_run(con, a.run)
    if run["status"] == "running":
        stop(p, con, run, "stopped for restart")
    text = con.execute("SELECT text FROM sources WHERE sha=?", (run["source_sha"],)).fetchone()[0]
    launch(p, con, p.node(a.node or run["node"]), text, Path(p.script).name,
           next_name(con, run["name"]), run["parent"], f"restart of {run['name']}: {run['why'] or ''}",
           a.by)


def show_status(p, con) -> None:
    rows = con.execute("SELECT * FROM runs WHERE status='running' ORDER BY started_at").fetchall()
    if not rows:
        print("nothing is running")
    nodes = {}
    w = max([len(r["name"]) for r in rows] + [10])
    nw = max([len(r["node"] or "") for r in rows] + [8])
    for run in rows:
        if run["node"] not in p.nodes():
            print(f"{run['name']:{w}} {run['node']:{nw}} node is no longer in {CONFIG}")
            continue
        node = nodes.setdefault(run["node"], p.node(run["node"]))
        if not node.reachable():
            print(f"{run['name']:{w}} {node.name:{nw}} waiting: node is offline")
            continue
        try:
            st = node.status(run["name"])
        except RuntimeError as e:
            print(f"{run['name']:{w}} {node.name:{nw}} could not read status ({e})")
            continue
        state = st.get("state")
        if state == "finished":
            collect(p, con, run)
        elif state == "alive":
            print(f"{run['name']:{w}} {node.name:{nw}} running {st.get('elapsed', ''):>9}  "
                  f"{st.get('last', '')}")
        elif state == "missing":
            mark_lost(con, run, "run folder is gone from the node (VM replaced?)")
        else:
            mark_lost(con, run, "process ended without finishing (node restarted?)")
    recent = con.execute("SELECT name, node, status, metric, why FROM runs WHERE status!='running' AND profile=? "
                         "ORDER BY finished_at DESC LIMIT 3", (p.profile,)).fetchall()
    if recent:
        print("\nlast finished:")
        table(recent)


def mark_lost(con, run, reason) -> None:
    with con:
        con.execute("UPDATE runs SET status='lost', finished_at=?, log_tail=? WHERE name=?",
                    (now(), reason, run["name"]))
    print(f"{run['name']} {run['node']} lost: {reason}")


def cmd_status(a):
    p = Project.find()
    show_status(p, p.con())


def cmd_watch(a):
    p = Project.find()
    con = p.con()
    if a.words:  # `watch log dgx`: follow that node's latest log
        run, _ = pick_run(p, con, a.words)
        return follow_log(p, run, 30)
    while True:
        print("\033[2J\033[H", end="")
        print(f"af watch  {now()} UTC  (every {a.every:.0f} s, Ctrl-C to quit)\n")
        show_status(p, con)
        time.sleep(a.every)


def follow_log(p, run, lines):
    node = p.node(run["node"])
    print(f"[{run['name']} on {node.name}, {run['status']}]", flush=True)
    if run["status"] == "running":
        node.follow(run["name"], lines)
    else:
        print("\n".join(node.log(run["name"]).splitlines()[-lines:]))


def cmd_log(a):
    p = Project.find()
    con = p.con()
    run, follow = pick_run(p, con, a.words)
    if a.follow or follow:
        follow_log(p, run, a.n)
    else:
        node = p.node(run["node"])
        print(f"[{run['name']} on {node.name}, {run['status']}]")
        print("\n".join(node.log(run["name"]).splitlines()[-a.n:]))


def cmd_check(a):
    """Readiness checklist for each execution node. Exits 1 if any node is not ready."""
    p = Project.find()
    names = [a.name] if a.name else list(p.nodes())
    all_ok = True
    for name in names:
        node = p.node(name)
        hw = f"{node.type}/{node.subtype}" if node.subtype else node.type
        print(f"{name} ({hw}) on {node.ssh or 'this machine'}")
        results = []
        t0 = time.time()
        try:
            if p.profile_dir and (p.root / p.script).exists():
                node.push()  # the profile's prepare.py must be on the node to report its data
            r = node.check()
        except (RuntimeError, subprocess.CalledProcessError) as e:
            results.append(("FAIL", "ssh", str(e)))
            r = {}
        else:
            results.append(("ok", "ssh" if node.ssh else "local",
                            f"{'connected and ' if node.ssh else ''}checked in {time.time() - t0:.1f} s"))
            results.append(("ok" if r.get("env") == "ok" else "FAIL", "environment",
                            node.env or "(none)"))
            if "exe" in r:
                results.append(("ok", "python", f"{r['python']}  {r['exe']}"))
                results.append(("ok" if r.get("torch") != "missing" else "warn", "torch",
                                r.get("torch", "")))
                kind = r.get("kind")
                results.append(("ok" if kind == node.type else "FAIL", "accelerator",
                                f"found {kind}, {r.get('device')}; declared {hw}"))
            else:
                results.append(("FAIL", "python", f"`{node.python}` did not run"))
            free = r.get("disk_free_gb")
            results.append(("ok" if r.get("path") == "writable" else "FAIL", "path",
                            f"{node.dir} {'writable' if r.get('path') == 'writable' else 'not writable'}"
                            + (f", {free} GB free" if free else "")))
            if free and int(free) < 10:
                results.append(("warn", "disk", f"only {free} GB free"))
            if r.get("data") == "unknown":
                results.append(("ok", "data", "this prepare.py does not report status; `af prepare` sets it up"))
            elif r.get("data", "missing") == "missing":
                results.append(("warn", "data", "not prepared yet: run `af prepare`"))
            else:
                results.append(("ok", "data", r["data"]))
            jobs = r.get("accel_jobs")
            if jobs is not None:
                util = f", utilization {r['accel_util']}%" if r.get("accel_util") else ""
                results.append(("ok" if jobs == "0" else "warn", "busy",
                                f"{jobs} other process(es) using the accelerator{util}"))
        wanted = p.profile_files() + [f for f in p.task.get("files", [])] if p.profile_dir else p.cfg.get("files", [])
        missing = sorted({f for f in wanted if not (p.root / f).exists()})
        script = p.script
        if not (p.root / script).exists():
            missing.insert(0, script)
        results.append(("FAIL" if missing else "ok", "files",
                        f"missing on controller: {', '.join(missing)}" if missing else
                        f"{script} and {len(set(wanted))} helper file(s) ready to copy"
                        + (f" (profile {p.profile})" if p.profile_dir else "")))
        for status, what, detail in results:
            print(f"  {status:5} {what:12} {detail}")
        ready = all(s != "FAIL" for s, _, _ in results)
        all_ok &= ready
        print(f"  => {'ready' if ready else 'NOT ready'}\n")
    if not all_ok:
        sys.exit(1)


def cmd_note(a):
    p = Project.find()
    con = p.con()
    with con:
        con.execute("INSERT INTO notes VALUES (?,?,?,?)",
                    (a.run, now(), a.by or os.environ.get("AF_AUTHOR") or getpass.getuser(),
                     " ".join(a.text)))


def cmd_checkout(a):
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    if a.run == "baseline":  # the profile's baseline, as it was when the profile was made
        base = p.profile_dir / "baseline" / "train.py" if p.profile_dir else None
        if not base or not base.exists():
            sys.exit("af: this profile has no baseline/train.py")
        row = (base.read_text(),)
        name = f"the {p.profile} baseline"
    else:
        name = p.best(con)[0]["name"] if a.run == "best" else a.run
        row = con.execute("SELECT s.text FROM runs r JOIN sources s ON s.sha=r.source_sha "
                          "WHERE r.name=?", (name,)).fetchone()
    if not row:
        sys.exit(f"af: no run named {name!r}")
    out = p.root / (a.output or p.script)
    if out.exists() and not a.force:
        current = source.sha(out.read_text())
        if not con.execute("SELECT 1 FROM sources WHERE sha=?", (current,)).fetchone():
            sys.exit(f"af: {out.name} has edits that were never run; use --force to overwrite")
    out.write_text(row[0])
    print(f"{out.name} is now the source of {name}")


def cmd_prepare(a):
    p = Project.find()
    node = p.node(a.node)
    data = p.task.get("data", {})
    what = (f"local dataset {data.get('path')}" if data.get("source") == "local" else
            f"{data['repo']}, shards {data.get('train_shards')} + {data.get('val_shard')}" if data.get("repo") else
            "prepare.py setup")
    print(f"preparing data on {node.name} ({node.ssh or 'this machine'}): {what}")
    sys.exit(node.prepare())


def best_name(p, con):
    best = p.best(con)
    if not best:
        sys.exit("af: no finished runs yet")
    return best[0]["name"]


MODEL_WORDS = {"model", "models", "location", "where", "is", "the", "of", "my", "trained"}


def model_run(p: Project, con, node: str | None, which: str | None):
    """The run whose model is meant: 'best' (default), 'latest', or a run name; on one node."""
    which = (which or "best").lower()
    where, args = ("AND node=?", (node,)) if node else ("", ())
    if which == "best":
        row = con.execute(f"SELECT * FROM runs WHERE status='done' AND metric_name=? AND profile=? {where} "
                          f"ORDER BY metric {p.order} LIMIT 1", (p.metric, p.profile, *args)).fetchone()
    elif which in ("latest", "last", "newest"):
        row = con.execute(f"SELECT * FROM runs WHERE status='done' AND metric_name=? AND profile=? {where} "
                          f"ORDER BY finished_at DESC LIMIT 1", (p.metric, p.profile, *args)).fetchone()
    else:
        row = con.execute("SELECT * FROM runs WHERE name=?", (which,)).fetchone()
        if row is None:
            sys.exit(f"af: no run named {which!r}. Use best, latest, or a run name (af q recent).")
    if row is None:
        sys.exit(f"af: no finished runs{' on ' + node if node else ''} yet")
    return row


def model_args(p, words):
    """(node, which) from words like `dgx`, `best`, `latest model location`, `r003`."""
    node, which = None, None
    for word in words:
        if word.lower() in MODEL_WORDS:
            continue
        hit = match_node(p, word) if word.lower() not in ("best", "latest", "last", "newest") else None
        if hit:
            node = hit
        else:
            which = word
    return node, which


def cmd_models(a):
    """Every saved model on a node, with its score, size and location."""
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    node = p.node(a.node)
    if not node.reachable():
        sys.exit(f"af: {node.name} is offline")
    files = {r: m for r, (_, m) in node.space()["runs"].items() if m}
    best = model_run(p, con, node.name, "best")["name"] if files else None
    rows = []
    for r in con.execute(f"SELECT name, metric, finished_at, why FROM runs WHERE node=? "
                         f"ORDER BY metric {p.order}", (node.name,)):
        if r["name"] in files:
            rows.append({"run": r["name"] + (" (best)" if r["name"] == best else ""),
                         p.metric: r["metric"], "size": mb(files[r["name"]]),
                         "finished": r["finished_at"], "message": r["why"] or ""})
    if not rows:
        print(f"no saved models on {node.name} yet")
        return
    print(f"models on {node.name}, in {node.dir}/runs/<run>/{p.checkpoint}\n")
    table(rows)


def prog() -> str:
    """How the user invoked af (af, ./af, or af), for hints they can paste."""
    return os.environ.get("AF_PROG") or "af"


def cmd_model(a):
    """Where one model is: best, latest, or a run name."""
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    node_name, which = model_args(p, a.words)
    word = which or "best"
    run = model_run(p, con, node_name, which)
    node = p.node(run["node"])
    where = f"{node.ssh}:" if node.ssh else ""
    print(f"run       {run['name']}  ({p.metric} {fmt(run['metric'])}, {run['why'] or 'no message'})")
    print(f"node      {node.name} ({node.type}/{node.subtype})")
    print(f"model     {where}{node.rundir(run['name'])}/{p.checkpoint}")
    print(f"script    {where}{node.rundir(run['name'])}/train.py")
    short = node.name.split("-")[0]
    print(f"\ntry it:   {prog()} {short} model {word} inference \"The history of\"")
    print(f"copy it:  {prog()} {short} model {word} get")


def cmd_get(a):
    """Copy a model and the script that defines it from the node to the controller."""
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    node_name, which = model_args(p, a.words)
    run = model_run(p, con, node_name, which)
    node = p.node(run["node"])
    if not node.reachable():
        sys.exit(f"af: {node.name} is offline")
    dest = p.root / "models" / run["name"]
    dest.mkdir(parents=True, exist_ok=True)
    src = node.rundir(run["name"])
    for f in (p.checkpoint, "train.py"):
        if node.ssh:
            r = subprocess.run(["rsync", "-a", *(["--progress"] if a.progress else []),
                                f"{node.ssh}:{src}/{f}", str(dest / f)])
            if r.returncode:
                sys.exit(f"af: could not copy {f} from {node.name}")
        else:
            import shutil
            shutil.copy2(Path(src) / f, dest / f)
    (dest / "run.json").write_text(json.dumps({
        "run": run["name"], "node": node.name, "hardware": f"{node.type}/{node.subtype}",
        p.metric: run["metric"], "message": run["why"],
        "settings": {r["key"]: r["value"] for r in con.execute(
            "SELECT key, value FROM params WHERE run=?", (run["name"],))}}, indent=2) + "\n")
    size = (dest / p.checkpoint).stat().st_size
    print(f"copied {run['name']} ({p.metric} {fmt(run['metric'])}) from {node.name}")
    print(f"  {dest.relative_to(p.root)}/{p.checkpoint}   {mb(size)}")
    print(f"  {dest.relative_to(p.root)}/train.py   the model definition")
    print(f"  {dest.relative_to(p.root)}/run.json   score and settings")


def cmd_generate(a):
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    run = model_run(p, con, p.node(a.node).name if a.node else None, a.run)
    node = p.node(run["node"])
    print(f"[{run['name']}, {p.metric} {fmt(run['metric'])}, on {node.name}]", flush=True)
    sys.exit(node.generate(run["name"], a.prompt, a.tokens, a.temperature))


def mb(n) -> str:
    return f"{n / 1e6:,.0f} MB" if n < 1e9 else f"{n / 1e9:,.1f} GB"


def cmd_space(a):
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    for name in [a.node] if a.node else list(p.nodes()):
        node = p.node(name)
        if not node.reachable():
            print(f"{name}: offline\n")
            continue
        info = node.space()
        runs = info["runs"]
        print(f"{name}  {node.dir}")
        print(f"  data          {info['data'] or 'not prepared (run af prepare)'}")
        print(f"  runs          {mb(sum(r[0] for r in runs.values()))} in {len(runs)} run folders, "
              f"{sum(1 for r in runs.values() if r[1])} with a model")
        rows = []
        for run, (total, model) in sorted(runs.items()):
            row = con.execute("SELECT status, metric FROM runs WHERE name=?", (run,)).fetchone()
            rows.append({"run": run, "status": row["status"] if row else "?",
                         p.metric: row["metric"] if row else None,
                         "model": mb(model) if model else "-", "folder": mb(total)})
        if rows:
            print()
            table(rows)
        print(f"\n  free disk     {mb(info['free'])}\n")


def cmd_clean(a):
    """Free disk on a node. The database keeps every run; only files on the node go."""
    p = Project.find()
    refresh(p, p.con())
    con = p.con()
    node = p.node(a.node)
    if not node.reachable():
        sys.exit(f"af: {node.name} is offline")
    runs = node.space()["runs"]
    keep = {r["name"] for r in con.execute(
        f"SELECT name FROM runs WHERE status='done' AND node=? AND metric_name=? AND profile=? "
        f"ORDER BY metric {p.order} LIMIT ?", (node.name, p.metric, p.profile, a.keep))}
    running = {r["name"] for r in con.execute("SELECT name FROM runs WHERE status='running'")}
    targets, freed = [], 0
    for run, (total, model) in sorted(runs.items()):
        if run in keep or run in running:
            continue
        if a.all_files:
            targets.append((f"runs/{run}", total))
        elif model:
            targets.append((f"runs/{run}/{p.checkpoint}", model))
    if a.data:
        print(f"prepared data lives in the cache folder set in profile.json (data.cache_dir) and may be "
              f"shared by other projects on {node.name}; delete it there by hand if you need the space.")
    if not targets:
        print(f"nothing to clean on {node.name} (keeping the best {a.keep} model(s))")
        return
    print(f"on {node.name}, keeping the best {a.keep}: {', '.join(sorted(keep)) or 'none'}")
    for path, size in targets:
        freed += size
        print(f"  delete {path:40} {mb(size)}")
    print(f"frees {mb(freed)}. Run history stays in the database.")
    if not a.yes and not sys.stdin.isatty():
        print("nothing deleted: add --yes to confirm")
        return
    if not a.yes and input("delete these? [y/N] ").strip().lower() != "y":
        print("nothing deleted")
        return
    node.remove([t for t, _ in targets])
    print("deleted")


def cmd_dataset(a):
    """Build a training dataset from documents (dataprep/<name>/raw -> curated -> dataset)."""
    p = Project.find()
    prep = p.root / "dataprep"
    if a.action == "list":
        for d in sorted(x for x in prep.iterdir() if (x / "raw").is_dir()):
            raw = [f for f in (d / "raw").rglob("*") if f.is_file() and not f.name.startswith(".")]
            cur = d / "curated" / "documents.jsonl"
            chunks = sum(1 for _ in open(cur)) if cur.exists() else 0
            info = d / "dataset" / "dataset_info.json"
            built = json.loads(info.read_text())["chunks"] if info.exists() else None
            state = (f"dataset: {built['train']} training + {built['validation']} validation pieces"
                     if built else "dataset: not built")
            task = f"  profile: docs-{d.name}" if (p.root / "profiles" / f"docs-{d.name}").is_dir() else ""
            print(f"{d.name:12} raw: {len(raw)} files  curated: {chunks} chunks  {state}{task}")
        return
    if not a.name:
        sys.exit("af: usage: af dataset build NAME   (a folder under dataprep/ with a raw/ folder)")
    python = os.path.expanduser(p.cfg.get("controller", {}).get("python", "python3"))
    cmd = [python, str(PKG / "dataprep.py"), a.name, *a.extra]
    sys.exit(subprocess.run(cmd, cwd=p.root).returncode)


PLATFORMS = {"neuron": "AWS Trainium", "cuda": "NVIDIA GPUs", "mps": "Apple silicon", "cpu": "CPU"}


def platform_of(p, word: str | None) -> str | None:
    """A platform from a word: neuron, cuda, mps, cpu, or any node name (trn2, dgx, mac)."""
    if not word:
        return None
    if word.lower() in PLATFORMS:
        return word.lower()
    node = match_node(p, word)
    if node:
        return p.nodes()[node].get("type")
    sys.exit(f"af: {word!r} is not a platform ({', '.join(PLATFORMS)}) or a node")


def knowledge_remote(a, p=None) -> None:
    """serve: Tables of Knowledge over HTTP (MCP and JSON); pull/share: get one from, or offer one to, a server."""
    import urllib.request
    from . import knowledge_server
    if a.action == "serve":
        root = Path(a.dir).expanduser() if a.dir else (Project.find().root / "knowledge")
        srv = knowledge_server.serve(root, a.host, a.port, a.token or os.environ.get("AF_KNOWLEDGE_TOKEN"))
        names = [t["name"] for t in knowledge_server.Library(root).summary()]
        print(f"serving {len(names)} table(s) from {root} at http://{a.host}:{a.port}/mcp (MCP) and /tables"
              f"\n  {', '.join(names) or 'no tables yet: af knowledge distill NAME'}"
              f"\n  contributions go to {root / '_submissions'} for review; Ctrl-C stops", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return
    if a.action == "share" and not a.url:
        a.url = a.to                       # af knowledge share NAME --to URL
    if not a.url or not a.name:
        sys.exit(f"af: usage: af knowledge {a.action} NAME --url http://HOST:PORT")
    url = a.url.rstrip("/")
    token = a.token or os.environ.get("AF_KNOWLEDGE_TOKEN")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    if a.action == "pull":
        with urllib.request.urlopen(urllib.request.Request(f"{url}/tables/{a.name}", headers=headers), timeout=60) as r:
            table = json.loads(r.read())
        out = p.root / "knowledge" / a.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "table.json").write_text(json.dumps(table, indent=1) + "\n")
        n = load_table(p.con(), a.name, table)
        print(f"pulled {a.name} from {url}: {n} rows in memory (af knowledge table)")
        return
    # share: this sends the table (statistics and lessons; no code, diffs, run names or notes) to the server
    path = p.root / "knowledge" / a.name / "table.json"
    if not path.exists():
        sys.exit(f"af: no knowledge/{a.name}/table.json; make one with af knowledge distill {a.name}")
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "submit_table", "arguments": {"name": a.name,
                                                                       "table": json.loads(path.read_text())}}})
    print(f"sending knowledge/{a.name}/table.json to {url} (statistics and lessons only)")
    with urllib.request.urlopen(urllib.request.Request(f"{url}/mcp", data=body.encode(), headers=headers),
                                timeout=60) as r:
        reply = json.loads(r.read())
    print(reply.get("result", {}).get("content", [{}])[0].get("text") or reply)


def cmd_knowledge(a):
    """What every run on a platform taught us: setting and code changes, with their effect."""
    if a.n is None:   # a Table of Knowledge is read whole: a recipe cut in half misleads
        a.n = 100000 if a.action == "table" else 25
    if a.action == "serve":
        return knowledge_remote(a)
    p = Project.find()
    con = p.con()
    if a.action == "import":
        return knowledge_import(p, con, a)
    if a.action == "distill":
        return knowledge_distill(p, con, a)
    if a.action in ("recipe", "code-of", "reference"):
        return knowledge_recipe(p, con, a)
    if a.action in ("pull", "share"):
        return knowledge_remote(a, p)
    if a.action == "table":
        return knowledge_table(p, con, a)
    if a.action != "setting" and a.name and not a.platform:  # `af knowledge settings neuron`
        a.platform = a.name
    plat = platform_of(p, a.platform)
    prof = None if a.all_profiles else p.profile
    conds, args = [], []
    if plat:
        conds.append("platform=?"); args.append(plat)
    if prof:
        conds.append("profile=?"); args.append(prof)
    where = " AND ".join(conds) or "1"
    ro = p.con(readonly=True)

    def table(rows, width=70):  # --json for scripts and the Control Center
        if a.json:
            rows = [dict(r) for r in rows]
            ROWS_SHOWN[0] += len(rows)
            print(json.dumps(rows))
        else:
            show_table(rows, width=width)
    if a.action == "summary":
        rows = ro.execute(f"""
            SELECT r.profile, r.node_type AS platform, COUNT(*) AS runs, COUNT(DISTINCT r.node_subtype) AS hardware,
                   (SELECT COUNT(DISTINCT key) FROM knowledge_settings k
                     WHERE k.platform=r.node_type AND k.profile IS r.profile) AS settings,
                   (SELECT COUNT(*) FROM knowledge_code k WHERE k.platform=r.node_type AND k.profile IS r.profile) AS code_changes,
                   (SELECT COUNT(*) FROM notes n JOIN runs x ON x.name=n.run
                     WHERE x.node_type=r.node_type AND x.profile IS r.profile) AS notes,
                   MIN(r.started_at) AS since, MAX(r.started_at) AS latest
            FROM runs r WHERE r.status='done' {'AND r.node_type=?' if plat else ''}
            GROUP BY r.profile, r.node_type ORDER BY r.profile, runs DESC""", [plat] if plat else []).fetchall()
        table(rows)
        sets = sorted(d.name for d in knowledge_sets(p))
        if a.json:
            return
        if sets:
            print(f"\nimportable: {', '.join(sets)} (af knowledge import NAME)")
        print(f"ask (profile {p.profile}): af knowledge settings neuron | af knowledge setting MATRIX_LR | "
              "af knowledge code --helped | af knowledge notes;  --all-profiles for the whole platform")
        return
    if a.action == "settings":
        table(ro.execute(f"""
            SELECT profile, platform, key, COUNT(*) AS changes, SUM(delta < 0) AS helped, SUM(delta > 0) AS hurt,
                   ROUND(MIN(delta), 6) AS best_effect, ROUND(AVG(delta), 6) AS mean_effect
            FROM knowledge_settings WHERE {where}
            GROUP BY profile, platform, key ORDER BY helped DESC, changes DESC LIMIT ?""", [*args, a.n]))
        if not a.json:
            print("effect = score change against the parent run; negative helped (lower is better)")
        return
    if a.action == "setting":
        if not a.name:
            sys.exit("af: usage: af knowledge setting KEY [--platform neuron]")
        table(ro.execute(f"""
            SELECT profile, platform, old_value AS 'from', new_value AS 'to', COUNT(*) AS times,
                   ROUND(MIN(delta), 6) AS best_effect, ROUND(AVG(delta), 6) AS mean_effect,
                   GROUP_CONCAT(run, ' ') AS runs
            FROM knowledge_settings WHERE key=? AND {where}
            GROUP BY profile, platform, old_value, new_value ORDER BY profile, platform, mean_effect""", [a.name, *args]))
        return
    if a.action == "code":
        extra = " AND delta < 0" if a.helped else ""
        table(ro.execute(f"""
            SELECT profile, platform, run, block, kind, ROUND(delta, 6) AS effect, substr(what, 1, 120) AS what
            FROM knowledge_code WHERE {where}{extra} ORDER BY delta LIMIT ?""", [*args, a.n]), width=120)
        return
    if a.action == "notes":
        table(ro.execute(f"""
            SELECT n.at, r.profile, r.node_type AS platform, n.run, substr(n.text, 1, 160) AS note
            FROM notes n JOIN runs r ON r.name=n.run
            WHERE {where.replace('platform', 'r.node_type').replace('profile', 'r.profile')}
            ORDER BY n.at DESC LIMIT ?""", [*args, a.n]), width=160)
        return


def knowledge_sets(p):
    """Importable knowledge: folders with a history (knowledge.db) or a Table of Knowledge (table.json)."""
    sets = {}
    for base in (PKG / "knowledge", p.root / "knowledge"):   # the workspace's own win on a name clash
        if base.is_dir():
            sets.update({d.name: d for d in sorted(base.iterdir())
                         if (d / "knowledge.db").exists() or (d / "table.json").exists()})
    return list(sets.values())


def load_table(con, name: str, table: dict) -> int:
    """Put a Table of Knowledge into the lessons table (replacing an earlier copy of it)."""
    s = table.get("source", {})
    hw = ",".join(s.get("hardware") or [])
    rows = [("context", None, table["context"], None, None, None, None, None, None, None, None, None)] \
        if table.get("context") else []
    recipe = table.get("recipe") or {}
    if recipe.get("summary"):
        rows.append(("recipe", "summary", recipe["summary"], None, None, None, None, None, None, None, None, None))
    rows += [("recipe", c["name"], c["what"] + (f" Evidence: {c['evidence']}." if c.get("evidence") else ""),
              None, None, None, c.get("effect"), None, None, c.get("confidence"), None, None)
             for c in recipe.get("components", [])]
    rows += [("path", s.get("step"), s["change"], None, None, None, s.get("effect"), None, None, None, None, None)
             for s in table.get("path", [])]
    rows += [("lesson", None, x["text"], None, None, None, None, None, None, x.get("confidence"),
              x.get("status", "draft"), x.get("platform")) for x in table.get("lessons", [])]
    for kind, key in (("setting", "settings"), ("code", "code")):
        for e in table.get(key, []):
            best = e.get("best_runs_values")
            rows.append((kind, e["subject"], e["finding"], e.get("n"), e.get("helped"), e.get("hurt"),
                         e.get("median_effect"), e.get("effect_per_doubling"),
                         json.dumps(best) if best else None, e.get("confidence"), None, None))
    recipe = table.get("recipe") or {}
    notes = recipe.get("setting_notes") or {}
    plat = s.get("platform")
    with con:
        con.execute("DELETE FROM recipe_settings WHERE source=?", (name,))
        con.execute("DELETE FROM recipe_code WHERE source=?", (name,))
        con.executemany("INSERT INTO recipe_settings VALUES (?,?,?,?,?)",
                        [(name, k, repr(v), notes.get(k), plat) for k, v in (recipe.get("settings") or {}).items()])
        con.executemany("INSERT INTO recipe_code VALUES (?,?,?,?,?,?)",
                        [(name, c["name"], i, c.get("platform"), c.get("what"), c.get("code"))
                         for i, c in enumerate(recipe.get("components", []), 1)])
    with con:
        con.execute("DELETE FROM lessons WHERE source=?", (name,))
        con.executemany("INSERT INTO lessons (source, platform, hardware, metric, kind, subject, finding, n, "
                        "helped, hurt, median_effect, effect_per_doubling, best_values, confidence, status) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        [(name, r[-1] or s.get("platform"), hw, s.get("metric"), *r[:-1]) for r in rows])
    return len(rows)


LOCAL = "local"   # the workspace's own Table of Knowledge: its lessons and its distilled runs


def local_table(p) -> tuple[Path, dict]:
    path = p.root / "knowledge" / LOCAL / "table.json"
    if path.exists():
        return path, json.loads(path.read_text())
    return path, {"format": "autonomousfrontier-table-of-knowledge/1", "title": "Learned in this workspace",
                  "context": f"runs and lessons recorded in this workspace (profile {p.profile})",
                  "source": {"runs": 0, "platform": None, "profile": p.profile, "hardware": [],
                             "metric": p.metric, "goal": "max" if p.order == "DESC" else "min", "period": [None, None]},
                  "method": {}, "settings": [], "code": [], "lessons": []}


def cmd_lesson(a):
    """Lessons: what any later experiment should know, kept in af (shared by every agent), not in one agent's memory."""
    p = Project.find()
    con = p.con()
    path, table = local_table(p)
    if a.action == "add":
        text = " ".join(a.text).strip()
        if not text:
            sys.exit('af: usage: af lesson add "what any later experiment should know" [--platform neuron]')
        plat = platform_of(p, a.platform) if a.platform else None
        lesson = {"text": text, "status": "observed", "confidence": a.confidence, "platform": plat,
                  "by": os.environ.get("AF_AUTHOR") or getpass.getuser(), "at": now()[:16],
                  "session": session_id(), "evidence": a.evidence}
        table["lessons"].append({k: v for k, v in lesson.items() if v is not None})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=1) + "\n")
        load_table(con, LOCAL, table)
        print(f"lesson {len(table['lessons'])} recorded in knowledge/{LOCAL} (every agent sees it in af knowledge table)")
        return
    for i, x in enumerate(table["lessons"], 1):
        print(f"{i:3}. [{x.get('platform') or 'any'}] {x['text']}  ({x.get('by', '?')}, {x.get('at', '')})")
    if not table["lessons"]:
        print('no lessons yet: af lesson add "what any later experiment should know"')


def knowledge_recipe(p, con, a) -> None:
    """recipe: components and settings; code-of COMPONENT: its code; reference NAME: the whole implementation."""
    if a.action == "reference":
        sets = {d.name: d for d in knowledge_sets(p)}
        if not a.name or a.name not in sets or not (sets[a.name] / "reference" / "train.py").exists():
            have = [n for n, d in sets.items() if (d / "reference" / "train.py").exists()]
            sys.exit(f"af: usage: af knowledge reference NAME [--to PATH]   (with a reference: {', '.join(have) or 'none'})")
        text = (sets[a.name] / "reference" / "train.py").read_text()
        if a.to:
            dest = (p.root / a.to) if not Path(a.to).is_absolute() else Path(a.to)
            dest.write_text(text)
            print(f"wrote {dest} ({len(text.splitlines())} lines): the reference implementation of {a.name}")
        else:
            sys.stdout.write(text)
        return
    if a.action == "code-of":
        if not a.name:
            sys.exit("af: usage: af knowledge code-of COMPONENT   (af knowledge recipe lists them)")
        rows = con.execute("SELECT source, component, platform, code FROM recipe_code WHERE component LIKE ? "
                           "ORDER BY source", (f"%{a.name}%",)).fetchall()
        if not rows:
            sys.exit(f"af: no component like {a.name!r}; af knowledge recipe lists them")
        for r in rows:
            print(f"# {r['component']} ({r['source']}{', ' + r['platform'] + ' only' if r['platform'] else ''})\n{r['code']}\n")
        return
    sources = [a.name] if a.name else [r[0] for r in con.execute("SELECT DISTINCT source FROM recipe_settings")]
    for src in sources:
        comps = con.execute("SELECT position, component, platform, code IS NOT NULL AS has_code FROM recipe_code "
                            "WHERE source=? ORDER BY position", (src,)).fetchall()
        print(f"Recipe of {src}: components in the order to implement them (code: af knowledge code-of NAME)")
        for c in comps:
            print(f"  {c['position']:2}. {c['component']}" + (f"  [{c['platform']} only]" if c["platform"] else ""))
        print(f"\nSettings of {src} (value, what it does):")
        for r in con.execute("SELECT key, value, description FROM recipe_settings WHERE source=? ORDER BY key", (src,)):
            print(f"  {r['key']} = {r['value']}" + (f"   # {r['description'][:110]}" if r["description"] else ""))
        ref = next((d for d in knowledge_sets(p) if d.name == src and (d / "reference" / "train.py").exists()), None)
        if ref:
            print(f"\nWhole implementation: af knowledge reference {src} --to profiles/<profile>/train.py")
        print()


def knowledge_distill(p, con, a) -> None:
    """Distill a history into a Table of Knowledge: knowledge/<name>/table.json and TABLE.md."""
    from . import distill
    if not a.name:
        sys.exit("af: usage: af knowledge distill NAME [--platform neuron] [--from DB] [--noise 0.0005]")
    plat = platform_of(p, a.platform)
    src = Path(a.source).expanduser() if a.source else p.db_path
    table = distill.distill(src, platform=plat, profile=None if (a.all_profiles or a.source) else p.profile,
                            noise=a.noise, goal="max" if p.order == "DESC" else "min",
                            rerun_offset=a.rerun_offset)
    if not table["source"]["runs"]:
        sys.exit("af: no finished runs to distill (check --platform and the profile)")
    title = a.title or f"Table of Knowledge: {table['source']['metric']} on {plat or 'all platforms'}"
    out = p.root / "knowledge" / a.name
    old = out / "table.json"
    if old.exists():  # lessons (and the description) are written by people: keep them when statistics are rebuilt
        before = json.loads(old.read_text())
        table["lessons"] = before.get("lessons", [])
        for key in ("context", "recipe", "path"):   # written by people, not computed from runs
            if before.get(key):
                table[key] = before[key]
    distill.write(table, out, title)
    n = load_table(con, a.name, json.loads((out / "table.json").read_text()))
    print(f"wrote knowledge/{a.name}/table.json and TABLE.md: {len(table['settings'])} settings, "
          f"{len(table['code'])} code areas, {len(table['lessons'])} lessons from {table['source']['runs']} runs "
          f"(rerun offset {table['rerun_offset']:+.4f})")
    print(f"  {n} rows in memory; see them with: af knowledge table {plat or ''}".rstrip())


def knowledge_table(p, con, a) -> None:
    """A Table of Knowledge: lessons first, then settings and code areas, most certain first."""
    plat = platform_of(p, a.platform or a.name)
    conds, args = ["1"], []
    if not a.all:
        conds.append("(kind IN ('context','recipe','path','lesson') OR confidence IN ('high','medium'))")
    rows = con.execute(
        f"SELECT source, platform, kind, subject, n, confidence, status, median_effect, finding FROM lessons WHERE {' AND '.join(conds)} "
        "ORDER BY (SELECT MAX(r.platform = ?) FROM lessons r WHERE r.source = lessons.source AND r.kind = 'context') DESC, "
        "(SELECT COUNT(*) FROM lessons r WHERE r.source = lessons.source AND r.kind = 'recipe') DESC, "
        "(SELECT COUNT(*) FROM lessons r WHERE r.source = lessons.source) DESC, "
        "source, CASE kind WHEN 'context' THEN -3 WHEN 'recipe' THEN -2 WHEN 'path' THEN -1 "
        "WHEN 'lesson' THEN 0 WHEN 'setting' THEN 1 ELSE 2 END, rowid, "
        "CASE confidence WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, n DESC LIMIT ?",
        (*args, plat or "", a.n)).fetchall()
    if a.json:
        print(json.dumps([dict(r) for r in rows], indent=1))
        return
    if not rows:
        have = [d.name for d in knowledge_sets(p)]
        sys.exit("af: no Table of Knowledge in memory" + (f"; import one: af knowledge import {have[0]}" if have
                                                          else "; build one: af knowledge distill NAME"))
    ROWS_SHOWN[0] = len(rows)
    shown = None
    for r in rows:
        if r["kind"] == "context":
            print(f"Learned from: {r['finding']}\n  Lessons are evidence from that workload: test them on yours.\n")
            continue
        if r["kind"] in ("recipe", "path") and r["kind"] != shown:
            print("\nRECIPE: the best known configuration for this workload (start here)" if r["kind"] == "recipe"
                  else "\nPATH: measured steps from the baseline to the best, with their effect")
        if r["kind"] != shown and r["kind"] == "lesson":
            print("\nLESSONS")
        shown = r["kind"]
        if r["kind"] == "recipe":
            print(f"- {r['subject']}: {r['finding']}")
            continue
        if r["kind"] == "path":
            eff = f" ({r['median_effect']:+.4f})" if r["median_effect"] is not None else ""
            print(f"- {r['finding']}{eff}")
            continue
        head = (f"lesson ({r['status']})" if r["status"] and r["status"] != "reviewed" else "lesson") \
            if r["kind"] == "lesson" else f"{r['kind']} {r['subject']}"
        evidence = f" [{r['confidence']}, {r['n']} isolated]" if r["kind"] != "lesson" else ""
        print(f"- {head}{evidence}: {r['finding']}")
    if con.execute("SELECT 1 FROM recipe_code LIMIT 1").fetchone():
        print("\nSettings with values: af knowledge recipe | code of a component: af knowledge code-of NAME"
              " | whole implementation: af knowledge reference NAME --to profiles/<profile>/train.py")
    if not a.all:
        print("\n(low-confidence rows hidden: --all)")


def knowledge_import(p, con, a) -> None:
    """Bring knowledge into memory: a history (knowledge.db) and/or a Table of Knowledge (table.json)."""
    sets = {d.name: d for d in knowledge_sets(p)}
    if not a.name or a.name not in sets:
        sys.exit(f"af: usage: af knowledge import NAME   (available: {', '.join(sets) or 'none'})")
    d = sets[a.name]
    if (d / "table.json").exists():
        n = load_table(con, a.name, json.loads((d / "table.json").read_text()))
        print(f"imported the Table of Knowledge {a.name}: {n} rows (af knowledge table)")
    if not (d / "knowledge.db").exists():
        return
    about = json.loads((d / "about.json").read_text()) if (d / "about.json").exists() else {}
    task = about.get("profile") or d.name
    con.execute("ATTACH DATABASE ? AS src", (f"file:{d / 'knowledge.db'}?mode=ro",))
    with con:  # importing again replaces this set's rows; runs recorded by af are never touched
        names = "(SELECT name FROM src.runs)"
        for t in ("params", "metrics", "code_changes", "notes"):
            con.execute(f"DELETE FROM main.{t} WHERE run IN {names}")
        con.execute(f"DELETE FROM main.runs WHERE name IN {names} AND source_sha IS NULL")
        con.execute("DELETE FROM main.notes WHERE run IS NULL AND (at, text) IN "
                    "(SELECT at, text FROM src.notes WHERE run IS NULL)")
        clash = con.execute("SELECT COUNT(*) FROM src.runs s JOIN main.runs m ON m.name=s.name").fetchone()[0]
        if clash:
            sys.exit(f"af: {clash} imported run names are already used by your runs; nothing imported")
        for t in ("runs", "params", "metrics", "code_changes", "notes"):
            cols = [r[1] for r in con.execute(f"PRAGMA src.table_info({t})")]
            sel = ", ".join("? AS profile" if (t == "runs" and c in ("task", "profile")) else c for c in cols)
            cols = ["profile" if c == "task" else c for c in cols]
            con.execute(f"INSERT INTO main.{t} ({', '.join(cols)}) SELECT {sel} FROM src.{t}",
                        (task,) if t == "runs" else ())
    con.execute("DETACH DATABASE src")
    n = con.execute("SELECT COUNT(*) FROM runs WHERE profile=?", (task,)).fetchone()[0]
    print(f"imported {n} runs into profile {task} ({about.get('platform', '?')}) from knowledge/{d.name}")
    print("  ask: af knowledge | af knowledge settings neuron | af knowledge setting MATRIX_LR | af knowledge code")



def profile_rows(p) -> list[dict]:
    con = p.con(readonly=True) if p.db_path.exists() else None
    out = []
    for d in sorted((p.root / "profiles").glob("*")):
        f = d / "profile.json"
        if not f.exists():
            continue
        spec = json.loads(f.read_text())
        best = con.execute(
            f"SELECT name, metric, node_subtype FROM runs WHERE profile=? AND status='done' AND metric IS NOT NULL "
            f"ORDER BY metric {'DESC' if spec.get('goal') == 'max' else 'ASC'} LIMIT 1", (d.name,)).fetchone() if con else None
        runs = con.execute("SELECT COUNT(*) FROM runs WHERE profile=?", (d.name,)).fetchone()[0] if con else 0
        out.append({"profile": d.name, "current": d.name == p.profile, "platforms": spec.get("platforms", []),
                    "metric": spec.get("metric"), "runs": runs,
                    "best": best["metric"] if best else None, "best_run": best["name"] if best else None,
                    "best_on": best["node_subtype"] if best else None,
                    "description": spec.get("description", ""), "imported": spec.get("imported", False)})
    return out


def cmd_profile(a):
    """Training profiles: a baseline train.py with its prepare.py, generate.py and profile.json."""
    p = Project.find()
    if a.action == "list":
        rows = profile_rows(p)
        if a.json:
            print(json.dumps(rows))
            return
        if not rows:
            print("no profiles yet; make one: af profile new NAME --from aws-baseline")
        for r in rows:
            best = f"best {r['best']:.6f} ({r['best_run']}, {r['best_on']})" if r["best"] is not None else "no runs yet"
            print(f"{'*' if r['current'] else ' '} {r['profile']:16} {','.join(r['platforms']) or 'any':18} "
                  f"{r['runs']:>4} runs  {best}")
        print("\n* current profile. Switch: af profile use NAME   (or --profile NAME on any command)")
        return
    if a.action == "use":
        if not a.name or not (p.root / "profiles" / a.name / "profile.json").exists():
            sys.exit(f"af: usage: af profile use NAME   (see af profile list)")
        cfg = json.loads((p.root / CONFIG).read_text())
        cfg["profile"] = a.name
        (p.root / CONFIG).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"current profile: {a.name}")
        return
    if a.action == "show":
        name = a.name or p.profile
        d = p.root / "profiles" / name
        if not (d / "profile.json").exists():
            sys.exit(f"af: no profile {name!r}; see af profile list")
        print(f"profile {name}  ({d.relative_to(p.root)})")
        print((d / "profile.json").read_text())
        files = sorted(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        print("files: " + ", ".join(files))
        return
    # new
    if not a.name or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", a.name):
        sys.exit("af: usage: af profile new NAME (lower-case letters, digits, - . _) "
                 "--from PROFILE | --from-dir DIR [--platforms neuron,cuda] [--file NAME=PATH] [--launch TYPE=ARGS]")
    d = p.root / "profiles" / a.name
    if d.exists():
        sys.exit(f"af: profiles/{a.name} already exists")
    import shutil
    if a.from_profile:
        src = p.root / "profiles" / a.from_profile
        if not (src / "profile.json").exists():
            sys.exit(f"af: no profile {a.from_profile!r}")
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("baseline", "__pycache__"))
        spec = json.loads((d / "profile.json").read_text())
        origin = f"profile {a.from_profile}"
    elif a.from_dir:
        src = Path(os.path.expanduser(a.from_dir))
        if not (src / "train.py").exists():
            sys.exit(f"af: {src}/train.py not found")
        d.mkdir(parents=True)
        for f in ("train.py", "prepare.py", "generate.py"):
            if (src / f).exists():
                shutil.copy2(src / f, d / f)
        found = next((src / f for f in ("profile.json", "task.json") if (src / f).exists()), None)
        spec = json.loads(found.read_text()) if found else {"metric": a.metric or "val_bpb", "goal": "min"}
        origin = str(src)
    else:
        sys.exit("af: give --from PROFILE or --from-dir DIR")
    for item in a.file or []:
        dest, path = item.split("=", 1)
        (d / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(os.path.expanduser(path), d / dest)
    if a.platforms:
        spec["platforms"] = [x.strip() for x in a.platforms.split(",") if x.strip()]
    for item in a.launch or []:
        kind, args = item.split("=", 1)
        spec.setdefault("launch", {})[kind] = args
    if a.metric:
        spec["metric"] = a.metric
    if a.description:
        spec["description"] = a.description
    (d / "baseline").mkdir()
    shutil.copy2(d / "train.py", d / "baseline" / "train.py")
    spec["baseline"] = {"from": origin, "train.py": source.sha((d / "train.py").read_text())}
    (d / "profile.json").write_text(json.dumps(spec, indent=2) + "\n")
    print(f"profile {a.name}: {', '.join(sorted(x.name for x in d.iterdir()))}")
    print(f"  use it: af profile use {a.name}   or   af --profile {a.name} <command>")


def cmd_trace(a):
    """What the harness did, in order: memory reads, feedback, and the runs they led to."""
    p = Project.find()
    con = p.con(readonly=True)
    since = a.since or "0000"
    events = []
    for r in con.execute("SELECT at, who, command, rows, ms FROM memory_log WHERE at>=? AND command NOT LIKE 'trace%'",
                         (since,)):
        events.append((r["at"], "read", r["who"], r["command"], f"{r['rows']} rows, {r['ms']:.0f} ms"))
    for r in con.execute("SELECT at, author, node, text, active FROM feedback WHERE at>=?", (since,)):
        events.append((r["at"], "feedback", r["author"], r["text"],
                       ("active" if r["active"] else "inactive") + (f", {r['node']}" if r["node"] else "")))
    for r in con.execute("SELECT name, started_at, finished_at, status, metric, why, author, node FROM runs "
                         "WHERE profile=? AND started_at>=?", (p.profile, since)):
        events.append((r["started_at"], "start", r["author"], f"{r['name']} on {r['node']}: {r['why'] or ''}", ""))
        if r["finished_at"]:
            score = f"{p.metric} {r['metric']:.6f}" if r["metric"] is not None else "no score"
            events.append((r["finished_at"], "result", "", f"{r['name']} {r['status']}", score))
    events.sort(key=lambda e: e[0] or "")
    events = events[-a.n:]
    ROWS_SHOWN[0] += len(events)
    if a.json:
        print(json.dumps([dict(zip(["at", "kind", "who", "what", "detail"], e)) for e in events]))
        return
    if not events:
        print("nothing yet: memory reads (af q, af sql, af feedback), feedback and runs appear here")
    for at, kind, who, what, detail in events:
        print(f"{(at or '')[5:16]}  {kind:8} {(who or '')[:12]:12} {what[:110]}{'  (' + detail + ')' if detail else ''}")


def cmd_feedback(a):
    """Human feedback for whoever runs experiments (people or coding agents): follow the active entries."""
    p = Project.find()
    con = p.con()
    if a.action == "add":
        text = " ".join(a.words).strip()
        if not text:
            sys.exit("af: usage: af feedback add \"what experiments should do or avoid\" [--node NODE]")
        node = p.node(a.node).name if a.node else None
        with con:
            cur = con.execute("INSERT INTO feedback (at, author, node, text, active) VALUES (?,?,?,?,1)",
                              (now(), a.by or os.environ.get("AF_AUTHOR") or getpass.getuser(), node, text))
        print(f"feedback #{cur.lastrowid} added and active{' for ' + node if node else ' for every node'}")
        return
    if a.action in ("on", "off"):
        ids = [int(w) for w in a.words if w.isdigit()]
        if not ids:
            sys.exit(f"af: usage: af feedback {a.action} ID [ID ...]   (see af feedback)")
        with con:
            for i in ids:
                if not con.execute("UPDATE feedback SET active=? WHERE id=?", (int(a.action == "on"), i)).rowcount:
                    sys.exit(f"af: no feedback #{i}")
        print(f"feedback {', '.join('#' + str(i) for i in ids)} {'active' if a.action == 'on' else 'inactive'}")
        return
    rows = con.execute("SELECT * FROM feedback " + ("WHERE active=1 " if a.action == "active" else "")
                       + "ORDER BY active DESC, id DESC").fetchall()
    ROWS_SHOWN[0] += len(rows)
    if a.json:
        print(json.dumps([dict(r) for r in rows]))
        return
    if not rows:
        print("no feedback yet; add some with: af feedback add \"...\"")
    for r in rows:
        print(f"#{r['id']:<4} {'ACTIVE  ' if r['active'] else 'inactive'} {r['at'][:16]}  {r['node'] or 'all nodes':10} "
              f"{r['author'] or '':10} {r['text']}")


# -- the controller service (ui/): agents and live metrics ------------------------------
def service(p: Project, path: str, method: str = "GET", started: bool = False, body: dict | None = None):
    """Call the controller service's API; start it (af ui start) if it is not running."""
    import urllib.error
    import urllib.request
    port = os.environ.get("AF_UI_PORT", "8770")
    other = control_center.taken_by_other(p.root)   # never act through another workspace's service
    if other:
        sys.exit(f"af: {other}")
    data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            message = json.loads(e.read()).get("error", str(e))
        except ValueError:
            message = str(e)
        sys.exit(f"af: {message}")
    except (TimeoutError, socket.timeout):
        sys.exit(f"af: the service on 127.0.0.1:{port} did not answer within 180 s.\n"
                 f"  It may still be working (installs over SSH can be slow). Check: af agent status\n"
                 f"  Service log: af ui log")
    except urllib.error.URLError:
        if started:
            sys.exit(f"af: the service did not answer on 127.0.0.1:{port}; see: af ui log")
        print("starting the Control Center (af ui start)...", file=sys.stderr)
        ok, message = control_center.start(p.root)
        if not ok:
            sys.exit(f"af: could not start the service: {message}")
        return service(p, path, method, started=True, body=body)


def cmd_shell(a):
    from . import shell
    shell.run(Project.find(), COMMANDS)


def cmd_research(a):
    """Start Claude Code or Codex on a goal, guided by memory and human feedback, as a recorded session."""
    from . import research
    p = Project.find()
    research.ready(p, a.agent, a.node)
    if a.goal_file:
        goal = Path(a.goal_file).expanduser().read_text().strip()
    elif a.goal:
        goal = a.goal
    else:
        goal = research.read_goal()
    sys.exit(research.start(p, a.agent, goal, a.node, list(AGENT_OPTIONS), brief=not a.no_briefing))


def cmd_sessions(a):
    """Agent sessions: what each was asked, which agent and version, and what its runs achieved."""
    from . import research
    p = Project.find()
    con = p.con()
    if a.id:
        research.summary(p, con, a.id)
        return
    show_table(con.execute(
        "SELECT s.id, s.agent, s.agent_version AS version, substr(s.started_at, 1, 16) AS started, "
        "s.node, (SELECT COUNT(*) FROM runs r WHERE r.session=s.id) AS runs, "
        f"(SELECT {'MAX' if p.order == 'DESC' else 'MIN'}(metric) FROM runs r WHERE r.session=s.id "
        "AND r.status='done') AS best, (SELECT COUNT(*) FROM memory_log m WHERE m.session=s.id) AS reads, "
        "substr(replace(s.goal, char(10), ' '), 1, 50) AS goal FROM sessions s ORDER BY s.id DESC LIMIT ?",
        (a.limit,)).fetchall())


def scan_targets(p) -> list[Path]:
    """The training script and the Python modules beside it (not the profile's prepare.py or generate.py)."""
    script = p.root / p.script
    folder = script.parent
    others = sorted(f for f in folder.glob("*.py") if f.name not in (script.name, "prepare.py", "generate.py"))
    return [script, *others]


def cmd_migrate(a):
    """CUDA -> Neuron: scan a script, hand the port to an agent, or run it on both kinds of hardware."""
    from . import migrate, research
    p = Project.find()
    af = [sys.executable, "-m", "autonomousfrontier"]
    if a.action == "scan":
        paths = [Path(x) for x in a.args] if a.args else scan_targets(p)
        for path in paths:
            if not path.exists():
                sys.exit(f"af: no file {path}")
            print(migrate.report(migrate.scan(path.read_text()), str(path.relative_to(p.root)
                                                                       if path.is_relative_to(p.root) else path)))
            print()
    elif a.action == "start":
        if not a.args or a.args[0] not in research.AGENTS:
            sys.exit("af: usage: af migrate start claude|codex [--node NEURON_NODE] [--note TEXT] [-- AGENT_OPTIONS]")
        agent, extra = a.args[0], list(AGENT_OPTIONS)
        node = p.node(a.node) if a.node else next((p.node(n) for n, s in p.nodes().items()
                                                   if s.get("type") == "neuron"), None)
        if not node or node.type != "neuron":
            sys.exit("af: no Neuron node: add one to af.json (configs/af.json.example.trn2) or pass --node")
        research.ready(p, agent, node.name)
        target = p.profile if p.profile.endswith("-neuron") else f"{p.profile}-neuron"
        if not (p.root / "profiles" / target / "profile.json").exists():
            r = subprocess.run([*af, "profile", "new", target, "--from", p.profile], cwd=p.root)
            if r.returncode:
                sys.exit(r.returncode)
        os.environ["AF_PROFILE"] = target            # the agent and its runs work on the copy
        q = Project(p.root)
        scan = "\n\n".join(migrate.report(migrate.scan(f.read_text()), str(f.relative_to(q.root)))
                           for f in scan_targets(q))
        print(f"porting profile {target} (copy of {p.profile}; the original is unchanged)\n")
        goal = migrate.goal(target, p.profile, scan, node.name)
        if a.note:
            goal += f"\n\nAlso: {a.note}"
        sys.exit(research.start(q, agent, goal, node.name, extra))
    elif a.action == "parity":
        if len(a.args) < 2:
            sys.exit("af: usage: af migrate parity NODE NODE [TIME]   e.g. af migrate parity dgx trn2 10min")
        nodes = [p.node(w) for w in a.args[:2]]
        if nodes[0].name == nodes[1].name:
            sys.exit("af: parity needs two different nodes")
        con = p.con()
        stem = f"parity{con.execute('SELECT COUNT(*) FROM runs').fetchone()[0] + 1}"
        names = []
        for n in nodes:   # the same script and settings on each node, started together
            name = f"{stem}-{n.subtype or n.type}"
            cmd = [*af, "run", *a.args[2:3], "--node", n.name, "--name", name, "--parent", "none", "--detach",
                   "-m", f"parity {nodes[0].name} vs {nodes[1].name}: same script and settings"]
            if subprocess.run(cmd, cwd=p.root).returncode:
                sys.exit(f"af: could not start {name}; {', '.join(names) or 'nothing'} started")
            names.append(name)
        subprocess.run([*af, "wait", *names], cwd=p.root)
        compare(p, con, names)
    else:
        sys.exit("af: usage: af migrate scan [FILE] | start claude|codex [--node N] | parity NODE NODE [TIME]")


def compare(p, con, names: list[str]) -> None:
    """Every metric of a few runs side by side, with the hardware each ran on."""
    runs = [con.execute("SELECT * FROM runs WHERE name=?", (n,)).fetchone() for n in names]
    missing = [n for n, r in zip(names, runs) if r is None]
    if missing:
        sys.exit(f"af: no run named {', '.join(missing)}")
    metrics = {n: dict(con.execute("SELECT key, value FROM metrics WHERE run=?", (n,)).fetchall()) for n in names}
    keys = sorted({k for m in metrics.values() for k in m})
    rows = [["hardware", *[f"{r['node_type']}/{r['node_subtype'] or ''}" for r in runs]],
            ["status", *[r["status"] for r in runs]],
            [p.metric + " *", *[fmt(r["metric"]) for r in runs]],
            ["wall seconds", *[fmt(round(r["seconds"])) if r["seconds"] else "-" for r in runs]]]
    rows += [[k, *[fmt(metrics[n].get(k)) if k in metrics[n] else "-" for n in names]] for k in keys]
    w = [max(len(str(row[i])) for row in rows + [["", *names]]) for i in range(len(names) + 1)]
    print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(["", *names])))
    for row in rows:
        print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(row)))
    print(f"\n* the score; {'higher' if p.order == 'DESC' else 'lower'} is better")


def cmd_compare(a):
    p = Project.find()
    compare(p, p.con(), a.runs)


def cmd_mcp(a):
    """Serve this workspace to MCP clients (Claude Desktop, the Codex app) over stdio."""
    from . import mcp
    root = Path(a.workspace).expanduser().resolve() if a.workspace else Project.find().root
    if not (root / CONFIG).exists():
        sys.exit(f"af: no {CONFIG} in {root}; create a workspace with af init")
    mcp.run(root)


def cmd_ui(a):
    """The Control Center for this workspace: dashboards, runs, memory and knowledge (observability)."""
    p = Project.find()
    if a.action == "start":
        ok, message = control_center.start(p.root)
        print(message)
        sys.exit(0 if ok else 1)
    elif a.action == "stop":
        print(control_center.stop(p.root))
    elif a.action == "restart":
        control_center.stop(p.root)
        time.sleep(1)
        ok, message = control_center.start(p.root)
        print(message)
        sys.exit(0 if ok else 1)
    elif a.action == "status":
        print(control_center.status(p.root))
    elif a.action == "log":
        log = p.root / "logs" / "ui.log"
        if not log.exists():
            sys.exit("af: no Control Center log yet (af ui start)")
        os.execvp("tail", ["tail", "-n", str(a.lines), "-f", str(log)])
    elif a.action == "check":
        env = dict(os.environ, AF_WORKSPACE=str(p.root))
        sys.exit(subprocess.run([sys.executable, "-m", "autonomousfrontier.ui.preflight"], env=env).returncode)
    elif a.action == "open":
        if not control_center.pid(p.root):
            ok, message = control_center.start(p.root)
            print(message)
            if not ok:
                sys.exit(1)
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", control_center.url()])


def resolve(p: Project, word: str | None) -> list[str]:
    if not word:
        return list(p.nodes())
    return [p.node(word).name]


def cmd_agent(a):
    p = Project.find()
    for name in resolve(p, a.node):
        if a.action == "status":
            r = service(p, f"/api/nodes/{name}/agent")
            extra = f"  {r.get('kind', '')} agent {r.get('version', '')}, up {r.get('uptime_s', 0)} s" \
                if r["agent"] == "running" else ""
            print(f"{name:10} {r['agent']}{extra}")
        elif a.action == "check":
            r = service(p, f"/api/nodes/{name}/agent/check", "POST")
            print(f"{name}")
            for c in r["checks"]:
                print(f"  {c['status']:5} {c['item']:14} {c['detail']}")
            print(f"  => {'ready for an agent' if r['ready'] else 'NOT ready'}\n")
        else:
            r = service(p, f"/api/nodes/{name}/agent/{a.action}", "POST")
            print(f"{name}: agent {r['agent']}" + (f" ({r.get('kind')} {r.get('version')} on {r.get('host')})"
                                                   if r["agent"] == "running" else ""))
            for item, state, detail in r.get("changes", []):
                print(f"  {state:8} {item:16} {detail}")
            for m in (r.get("capabilities") or {}).get("metrics", []):
                print(f"  - {m}")


def cmd_cleanup(a):
    """Remove everything af put on a node: agent service, execution path, optionally the data cache."""
    p = Project.find()
    name = p.node(a.node).name
    plan = service(p, f"/api/nodes/{name}/cleanup" + ("?data=1" if a.include_data else ""))
    if not plan["items"]:
        print(f"nothing of af's on {name}")
        return
    print(f"on {name}, this deletes:")
    for item in plan["items"]:
        print(f"  {item['path']:50} {item['mb']:>7,} MB   {item['what']}")
    print("and stops and removes the agent service. Run history stays in the database on this computer.")
    for w in plan.get("warnings", []):
        print(f"WARNING: {w}")
    if not a.yes:
        if not sys.stdin.isatty():
            print(f"nothing deleted: add --yes to confirm (af {name} cleanup --yes)")
            return
        if input(f"type the node name ({name}) to confirm: ").strip() != name:
            print("nothing deleted")
            return
    r = service(p, f"/api/nodes/{name}/cleanup", "POST", body={"confirm": name, "data": a.include_data})
    print(f"{name}: cleaned up ({sum(i['mb'] for i in r['items']):,} MB freed)")


def show_metrics(n: dict) -> None:
    m = n.get("metrics") or {}
    acc, host = m.get("accel") or {}, m.get("host") or {}
    util = [v for v in (acc.get("util") or {}).values() if v is not None]
    print(f"{n['name']:10} {n.get('state', '?'):9} {n.get('type', '')}/{n.get('subtype', '')}")
    for run in m.get("runs") or []:
        tps = f"{run['tokens_per_s']:,} tok/s" if run.get("tokens_per_s") else run.get("phase", "")
        print(f"{'':10} run {run['run']}: step {run.get('step', '-')}, loss {run.get('loss', '-')}, {tps}, "
              f"{run.get('elapsed_s', 0)} s")
    if m:
        def f(v, d=0, u=""):
            return "-" if v is None else f"{v:.{d}f}{u}"
        line = (f"accelerator {f(sum(util) / len(util) if util else None, 0, '%')} "
                f"({len(util)} unit{'s' if len(util) != 1 else ''}), memory {f(acc.get('mem_used_gb'), 1, ' GB')}"
                f" | host CPU {f(host.get('cpu_pct'), 0, '%')}, memory {f(host.get('mem_used_gb'), 0)}"
                f"/{f(host.get('mem_total_gb'), 0, ' GB')}")
        if acc.get("power_w") is not None:
            line += f" | {f(acc['power_w'], 0, ' W')}"
        if acc.get("temp_c") is not None:
            line += f", {f(acc['temp_c'], 0, ' C')}"
        print(f"{'':10} {line}")
    elif n.get("agent") not in (None, "running"):
        print(f"{'':10} agent {n.get('agent')}" + (": install it with af <node> agent install"
                                                    if n.get("agent") == "not installed" else ""))


def cmd_metrics(a):
    p = Project.find()
    while True:
        rows = [service(p, f"/api/nodes/{name}") for name in resolve(p, a.node)] if a.node \
            else service(p, "/api/nodes")
        if a.json:
            print(json.dumps(rows, indent=2))
        else:
            if a.watch:
                print("\033[2J\033[H", end="")
                print(f"af metrics  {now()} UTC  (Ctrl-C to quit)\n")
            for n in rows:
                show_metrics(n)
        if not a.watch:
            return
        time.sleep(3)


def cmd_nodes(a):
    p = Project.find()
    nodes = p.nodes()
    ctl = p.cfg.get("controller", {})
    print(f"controller  {ctl.get('name', platform.node())}  database {p.db_path}")
    for name in nodes:
        node = p.node(name)
        hw = f"{node.type}/{node.subtype}" if node.subtype else node.type
        print(f"node {name:8} {hw:12} {node.ssh or 'this machine':22} path {node._dir or '(default)'}")


def cmd_sql(a):
    p = Project.find()
    if not a.database:
        refresh(p, p.con())
    query = " ".join(a.query) if a.query else sys.stdin.read()
    try:
        # Historical databases keep their original schema and bytes. Never migrate them.
        path = (p.root / a.database).resolve() if a.database else p.db_path
        con = db.connect(path, readonly=True)
        # Also prohibit writes to databases a query might attach.
        con.execute("PRAGMA query_only=ON")
        rows = con.execute(query).fetchall()
    except sqlite3.Error as e:
        hint = ("the database is read-only here; af records runs itself"
                if "readonly" in str(e) else "see the tables with: af q schema")
        sys.exit(f"af: SQL error: {e}\n  {hint}")
    table(rows, width=a.width)


def cmd_history(a):
    if a.action == 'build':
        from .history import build
        result = build(Path(a.source), Path(a.output), Path(a.code_root) if a.code_root else None)
        print(json.dumps(result, indent=2))
    elif a.action == 'sql':
        from .history import readonly
        from contextlib import closing
        query = ' '.join(a.query) if a.query else sys.stdin.read()
        with closing(readonly(Path(a.database))) as con:
            table(con.execute(query).fetchall(), width=a.width)
    else:
        from .ui.history import serve
        serve(Path(a.database), a.port)


# -- named questions -------------------------------------------------------
def cmd_q(a):
    p = Project.find()
    refresh(p, p.con())
    con = p.con(readonly=True)
    agg = "MIN" if p.order == "ASC" else "MAX"
    q = a.question
    if q == "best":
        table(con.execute(f"SELECT name, node_subtype, metric, parent, seconds, why FROM runs "
                          f"WHERE status='done' AND metric_name=? AND profile=? ORDER BY metric {p.order} "
                          f"LIMIT ?", (p.metric, p.profile, a.n)))
    elif q == "recent":
        table(con.execute("SELECT d.name, d.status, d.metric, d.delta, d.parent, d.why FROM run_deltas d "
                          "JOIN runs r ON r.name=d.name WHERE r.profile=? ORDER BY d.started_at DESC LIMIT ?",
                          (p.profile, a.n)))
    elif q == "tried":
        if not a.arg:
            sys.exit("af: usage: af q tried SETTING")
        rows = con.execute(f"""
            SELECT p.value, COUNT(*) AS runs, {agg}(r.metric) AS best, AVG(r.metric) AS mean,
                   GROUP_CONCAT(r.name, ' ') AS run_names
            FROM params p JOIN runs r ON r.name=p.run AND r.status='done' AND r.metric_name=? AND r.profile=?
            WHERE p.key=? GROUP BY p.value ORDER BY MIN(p.num), p.value""",
            (p.metric, p.profile, a.arg)).fetchall()
        table(rows)
        if not rows:
            known = [r[0] for r in con.execute("SELECT DISTINCT key FROM params WHERE key LIKE ?",
                                                (f"%{a.arg}%",))]
            print("settings with a similar name: " + (", ".join(known) or "none"))
    elif q == "untried":
        best = p.best(con)
        if not best:
            sys.exit("af: no finished runs yet")
        table(con.execute("""
            SELECT b.key, b.value AS current,
                   (SELECT COUNT(DISTINCT q.value) FROM params q JOIN runs r
                      ON r.name=q.run AND r.status='done' AND r.metric_name=? AND r.profile=?
                      WHERE q.key=b.key) AS values_tried
            FROM params b WHERE b.run=? ORDER BY values_tried, b.key""",
            (p.metric, p.profile, best[0]["name"])))
    elif q == "changes":
        name = a.arg or p.best(con)[0]["name"]
        print(f"settings changed in {name}:")
        table(con.execute("SELECT key, old_value, new_value FROM param_changes WHERE run=?", (name,)))
        print(f"\ncode changed in {name}:")
        for row in con.execute("SELECT block, kind, diff FROM code_changes WHERE run=?", (name,)):
            print(f"--- {row['block']} ({row['kind']})")
            if a.diff:
                print(row["diff"])
    elif q == "block":
        if not a.arg:
            sys.exit("af: usage: af q block NAME   (function, Class.method, or <module>)")
        table(con.execute("""
            SELECT c.run, c.block, c.kind, d.metric, d.parent_metric, d.delta, d.why
            FROM code_changes c JOIN run_deltas d ON d.name=c.run JOIN runs r ON r.name=c.run
            WHERE c.block LIKE ? AND r.profile=? ORDER BY d.started_at""", (f"%{a.arg}%", p.profile)))
    elif q == "failed":
        for r in con.execute("SELECT name, why, exit_code, log_tail FROM runs WHERE status='failed' AND profile=? "
                             "ORDER BY started_at DESC LIMIT ?", (p.profile, a.n)):
            tail = "\n    ".join((r["log_tail"] or "").splitlines()[-6:])
            print(f"{r['name']} (exit {r['exit_code']}): {r['why'] or ''}\n    {tail}\n")
    elif q == "show":
        name = a.arg or p.best(con)[0]["name"]
        run = con.execute("SELECT * FROM run_deltas WHERE name=?", (name,)).fetchone()
        if not run:
            sys.exit(f"af: no run named {name!r}")
        table([run])
        print("\nmetrics:")
        table(con.execute("SELECT key, value FROM metrics WHERE run=? ORDER BY key", (name,)))
        print("\nsettings changed vs parent:")
        table(con.execute("SELECT key, old_value, new_value FROM param_changes WHERE run=?", (name,)))
        print("\ncode blocks changed vs parent:")
        table(con.execute("SELECT block, kind FROM code_changes WHERE run=?", (name,)))
        notes = con.execute("SELECT at, author, text FROM notes WHERE run=?", (name,)).fetchall()
        if notes:
            print("\nnotes:")
            table(notes, width=200)
    elif q == "schema":
        for (sql,) in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL"):
            print(sql.strip() + ";\n")


# `af <node> <action> ...`  ->  the matching command, scoped to that node.
NODE_ACTIONS = {
    "train": "start", "start": "start", "run": "run",
    "log": "log", "logs": "log", "view": "log", "show": "log",
    "tail": "tail", "follow": "tail", "watch": "tail", "live": "tail",
    "models": "models", "list": "models",
    "model": "model", "where": "model",
    "generate": "generate", "infer": "generate", "inference": "generate", "ask": "generate",
    "get": "get", "copy": "get", "download": "get", "pull": "get", "fetch": "get",
    "clean": "clean", "clear": "clean",
    "check": "check", "prepare": "prepare", "data": "prepare", "space": "space", "disk": "space",
    "status": "status", "stop": "stop", "restart": "restart",
    "agent": "agent", "metrics": "metrics", "monitor": "metrics", "cleanup": "cleanup",
}


def node_first(argv):
    """Rewrite `af dgx train 5min` as `af start 5min --node dgx-gb10`; other argv unchanged."""
    if not argv or argv[0].startswith("-") or argv[0] in COMMANDS:
        return argv
    try:
        p = Project.find()
        node = match_node(p, argv[0])
    except SystemExit:
        return argv
    if not node:
        return argv
    action, rest = (argv[1].lower() if len(argv) > 1 else ""), argv[2:]
    if action not in NODE_ACTIONS:
        sys.exit(f"af: {node}: unknown action {action!r}. Try: af {argv[0]} "
                 + " | ".join(["train 5min", "tail", "log", "models", "model best", "generate \"text\"",
                               "get model best", "clean models", "check", "prepare", "space"]))
    cmd = NODE_ACTIONS[action]
    if cmd == "agent":  # `af dgx agent install` -> `af agent install dgx-gb10`
        return ["agent", rest[0] if rest else "status", node, *rest[1:]]
    if cmd in ("metrics", "cleanup"):
        return [cmd, node, *rest]
    which_words = {"best", "latest", "last", "newest"}

    def is_model_word(w):
        if w.lower() in which_words:
            return True
        con = db.connect(p.db_path, readonly=True) if p.db_path.exists() else None
        return bool(con and con.execute("SELECT 1 FROM runs WHERE name=?", (w,)).fetchone())

    if cmd == "model":  # `model latest inference "text"` / `model latest get`
        for i, w in enumerate(rest):
            follow = NODE_ACTIONS.get(w.lower())
            if follow in ("generate", "get"):
                which = [x for x in rest[:i] if x.lower() not in MODEL_WORDS]
                after = rest[i + 1:]
                if follow == "get":
                    return ["get", node, *which, *after]
                return ["generate", *after, "--node", node, *(["--run", which[0]] if which else [])]
    if cmd == "generate" and len(rest) > 1 and is_model_word(rest[0]):
        return ["generate", *rest[1:], "--node", node, "--run", rest[0]]
    if cmd in ("start", "run", "generate"):
        return [cmd, *rest, "--node", node]
    if cmd == "models" and rest[:1] and rest[0].lower() not in MODEL_WORDS:
        return ["model", node, *rest]          # `af dgx list best` reads naturally too
    if cmd in ("log", "tail", "model", "get"):
        return [cmd, node, *rest]
    if cmd == "clean":
        flags = ["--data"] if "data" in [w.lower() for w in rest] else []
        return ["clean", node, *flags, *[w for w in rest if w.lower() not in
                                          ("models", "model", "space", "data", "disk")]]
    if cmd in ("check", "prepare", "space", "models"):
        return [cmd, node, *rest]
    return [cmd, *rest]                        # status, stop, restart


COMMANDS = set()
PROFILE_OVERRIDE = None  # --profile for the current command only
AGENT_OPTIONS: list = []  # research/migrate: everything after `--`, passed to the agent unchanged


def build_parser():
    ap = argparse.ArgumentParser(prog="af", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a workspace (af.json, profiles, database, agent instructions); "
                                    "in a folder with your own train.py, wrap that script")
    s.add_argument("dir", nargs="?", help="folder to create it in (default: here)")
    s.add_argument("--no-knowledge", action="store_true", help="start without the Tables of Knowledge that ship with af")
    s.add_argument("--metric", default="val_bpb")
    s.add_argument("--goal", choices=["min", "max"], default="min")
    s.add_argument("--script", default="train.py")
    s.set_defaults(fn=cmd_init)

    def run_args(s):
        s.add_argument("words", nargs="*", metavar="TIME/NODE",
                       help="plain words: a training time (90s, 5min, 1h) and/or a node (dgx, trn2, mac)")
        s.add_argument("--name", help="run name (default r001, r002, ...)")
        s.add_argument("--node", help="execution node from af.json (default: default_node)")
        s.add_argument("--set", action="append", metavar="KEY=VALUE",
                       help="change a setting for this run")
        s.add_argument("--parent", help="run this one builds on (default: current best; 'none' for a root)")
        s.add_argument("-m", "--message", dest="why", metavar="MESSAGE",
                       help="what this run tests, like a commit message (optional)")
        s.add_argument("--by", help="who proposed it (default $AF_AUTHOR or your user name)")
        s.add_argument("--script", help="script to run (default from af.json)")
        s.add_argument("--every", type=float, default=10, help="seconds between completion checks")
        s.add_argument("--include-compile-time", action="store_true",
                       help="count compilation and warm-up in the training time (default: excluded)")

    s = sub.add_parser("check", help="readiness checklist for execution nodes (run this first)")
    s.add_argument("name", nargs="?", help="only this node")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("prepare", help="download and build the data on a node (no training)")
    s.add_argument("node", nargs="?", help="execution node (default: default_node)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("run", help="run the script on a node, wait, and record the result")
    run_args(s)
    s.add_argument("--detach", action="store_true", help="return right away (same as af start)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("start", help="start a run and return right away")
    run_args(s)
    s.set_defaults(fn=cmd_run, detach=True)

    s = sub.add_parser("status", help="what is running on the nodes now; records finished runs")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("watch", help="refresh status every few seconds; `watch log dgx` follows a log")
    s.add_argument("words", nargs="*", metavar="LOG/RUN/NODE")
    s.add_argument("--every", type=float, default=10)
    s.set_defaults(fn=cmd_watch)

    s = sub.add_parser("log", aliases=["view", "logs"],
                       help="show a run's log: `log`, `log r003`, `log dgx` (latest run there)")
    s.add_argument("words", nargs="*", metavar="RUN/NODE")
    s.add_argument("-f", "--follow", action="store_true", help="keep printing as it grows")
    s.add_argument("-n", type=int, default=30, help="lines to show")
    s.set_defaults(fn=cmd_log)

    s = sub.add_parser("tail", help="follow a run's log live: `tail`, `tail dgx`, `tail r003`")
    s.add_argument("words", nargs="*", metavar="RUN/NODE")
    s.add_argument("-n", type=int, default=30, help="lines to show first")
    s.set_defaults(fn=cmd_log, follow=True)

    s = sub.add_parser("stop", help="stop a running run")
    s.add_argument("run")
    s.set_defaults(fn=cmd_stop)

    s = sub.add_parser("restart", help="stop a run if needed and start its exact script again")
    s.add_argument("run")
    s.add_argument("--node", help="run it on another node")
    s.add_argument("--by")
    s.set_defaults(fn=cmd_restart)

    s = sub.add_parser("wait", help="block until runs finish, then record them")
    s.add_argument("runs", nargs="*")
    s.add_argument("--every", type=float, default=10)
    s.set_defaults(fn=cmd_wait)

    s = sub.add_parser("sync", help="record any runs that have finished, without waiting")
    s.set_defaults(fn=cmd_sync)

    s = sub.add_parser("q", help="ask a common question of the database")
    s.add_argument("question", choices=["best", "recent", "tried", "untried", "changes", "block",
                                        "failed", "show", "schema"])
    s.add_argument("arg", nargs="?", help="setting, run, or block name")
    s.add_argument("-n", type=int, default=10, help="rows to show")
    s.add_argument("--diff", action="store_true", help="print code diffs")
    s.set_defaults(fn=cmd_q)

    s = sub.add_parser("sql", help="run read-only SQL against the database")
    s.add_argument("query", nargs="*")
    s.add_argument("--database", help="query a historical SQLite file read-only, without migrating it")
    s.add_argument("--width", type=int, default=70)
    s.set_defaults(fn=cmd_sql)

    s = sub.add_parser('history', help='build or explore preserved experiment history across chips')
    history_sub = s.add_subparsers(dest='action', required=True)
    h = history_sub.add_parser('build', help='preserve original SQLite history and add DGX/MLX hypotheses')
    h.add_argument('--source', required=True)
    h.add_argument('--output', required=True)
    h.add_argument('--code-root', help='original repository containing experiments/ and submissions/ (read-only)')
    h.set_defaults(fn=cmd_history)
    h = history_sub.add_parser('sql', help='query curated history read-only; no workspace configuration needed')
    h.add_argument('--database', default='knowledge/chip-history/knowledge.db')
    h.add_argument('--width', type=int, default=100)
    h.add_argument('query', nargs='*')
    h.set_defaults(fn=cmd_history)
    h = history_sub.add_parser('serve', help='open the local read-only database explorer')
    h.add_argument('--database', default='knowledge/chip-history/knowledge.db')
    h.add_argument('--port', type=int, default=8781)
    h.set_defaults(fn=cmd_history)

    s = sub.add_parser("note", help="attach a note to a run")
    s.add_argument("run")
    s.add_argument("text", nargs="+")
    s.add_argument("--by")
    s.set_defaults(fn=cmd_note)

    s = sub.add_parser("checkout", help="write a run's exact script back to disk")
    s.add_argument("run", help="run name, 'best', or 'baseline' (the profile's own)")
    s.add_argument("-o", "--output")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_checkout)

    s = sub.add_parser("generate", help="try a model: continue a prompt (default: best run)")
    s.add_argument("prompt", nargs="?", default="")
    s.add_argument("--run", help="best (default), latest, or a run name")
    s.add_argument("--node", help="use the models on this node")
    s.add_argument("--tokens", type=int, default=300, help="bytes to generate")
    s.add_argument("--temperature", type=float, default=0.8)
    s.set_defaults(fn=cmd_generate)

    s = sub.add_parser("models", help="list saved models on a node: score, size, location")
    s.add_argument("node", nargs="?")
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("model", help="where a model is: `model best`, `model latest`, `model r003`")
    s.add_argument("words", nargs="*", metavar="best/latest/RUN")
    s.set_defaults(fn=cmd_model)

    s = sub.add_parser("get", help="copy a model to the controller: `get model best`")
    s.add_argument("words", nargs="*", metavar="best/latest/RUN")
    s.add_argument("--progress", action="store_true")
    s.set_defaults(fn=cmd_get)

    s = sub.add_parser("space", help="disk use on each node: data, runs, models, free space")
    s.add_argument("node", nargs="?")
    s.set_defaults(fn=cmd_space)

    s = sub.add_parser("clean", help="free disk on a node: delete models except the best few")
    s.add_argument("node", nargs="?", help="execution node (default: default_node)")
    s.add_argument("--keep", type=int, default=3, help="best models to keep (default 3)")
    s.add_argument("--all-files", action="store_true",
                   help="delete whole run folders (logs too), not just models")
    s.add_argument("--data", action="store_true", help="also delete prepared data")
    s.add_argument("--yes", action="store_true", help="do not ask")
    s.set_defaults(fn=cmd_clean)

    s = sub.add_parser("dataset", help="build a training dataset from your documents: `dataset build NAME`")
    s.add_argument("action", choices=["build", "list"])
    s.add_argument("name", nargs="?", help="folder under dataprep/, e.g. example or custom")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="passed to build_dataset.py")
    s.set_defaults(fn=cmd_dataset)

    s = sub.add_parser("profile", help="training profiles: `profile list|show|use NAME|new NAME --from aws-baseline`")
    s.add_argument("action", nargs="?", default="list", choices=["list", "show", "use", "new"])
    s.add_argument("name", nargs="?", help="profile name")
    s.add_argument("--from", dest="from_profile", metavar="PROFILE", help="new: copy this profile")
    s.add_argument("--from-dir", metavar="DIR", help="new: take train.py, prepare.py, generate.py from this folder")
    s.add_argument("--file", action="append", metavar="NAME=PATH", help="new: also copy this file into the profile")
    s.add_argument("--platforms", help="new: where it runs, e.g. neuron,cuda,mps")
    s.add_argument("--launch", action="append", metavar="TYPE=ARGS", help="new: launch arguments, e.g. neuron=\"--compile\"")
    s.add_argument("--metric", help="new: the metric line the script prints")
    s.add_argument("--description", help="new: one sentence")
    s.add_argument("--json", action="store_true", help="list as JSON")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("trace", help="what the harness did: memory reads, feedback, runs, in order")
    s.add_argument("-n", type=int, default=60, help="events to show (latest)")
    s.add_argument("--since", help="only events at or after this UTC time, e.g. 2026-10-03 18:00")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(fn=cmd_trace)

    s = sub.add_parser("feedback", help="human feedback to follow: `feedback add TEXT`, `feedback off ID`, `feedback active`")
    s.add_argument("action", nargs="?", default="list", choices=["list", "active", "add", "on", "off"])
    s.add_argument("words", nargs="*", help="add: the feedback text; on/off: feedback ids")
    s.add_argument("--node", help="add: only for this node (default: every node)")
    s.add_argument("--by", help="add: who gives it (default $AF_AUTHOR or your user name)")
    s.add_argument("--json", action="store_true", help="list as JSON")
    s.set_defaults(fn=cmd_feedback)

    s = sub.add_parser("knowledge", help="what runs taught us, per platform: `knowledge`, `knowledge settings neuron`")
    s.add_argument("action", nargs="?", default="summary",
                   choices=["summary", "settings", "setting", "code", "notes", "import", "distill", "table",
                            "recipe", "code-of", "reference", "serve", "pull", "share"])
    s.add_argument("name", nargs="?", help="setting: the setting; import/distill: the folder under knowledge/; "
                                           "table: a platform")
    s.add_argument("--platform", help="neuron, cuda, mps, or a node (trn2, dgx, mac); default: all")
    s.add_argument("--helped", action="store_true", help="code: only changes that helped")
    s.add_argument("--all-profiles", action="store_true", help="every profile: lessons for the whole platform")
    s.add_argument("-n", type=int, default=None, help="rows to show (default 25; table: all)")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.add_argument("--all", action="store_true", help="table: low-confidence rows too")
    s.add_argument("--from", dest="source", help="distill: another database (default: this workspace's af.db)")
    s.add_argument("--noise", type=float, default=0.0005, help="distill: run-to-run noise of the metric")
    s.add_argument("--rerun-offset", type=float, help="distill: how much worse a rerun of the best run scores "
                                                      "(default: measured from seed-only reruns, else 0)")
    s.add_argument("--title", help="distill: the table's title")
    s.add_argument("--url", help="pull/share: the knowledge server, e.g. http://host:8787")
    s.add_argument("--to", help="reference: write the implementation here; share: the knowledge server")
    s.add_argument("--dir", help="serve: folder of tables (default: this workspace's knowledge/)")
    s.add_argument("--host", default="127.0.0.1", help="serve: address to listen on (0.0.0.0 for a network)")
    s.add_argument("--port", type=int, default=8787, help="serve: port (default 8787)")
    s.add_argument("--token", help="serve/pull/share: bearer token (or AF_KNOWLEDGE_TOKEN)")
    s.set_defaults(fn=cmd_knowledge)

    s = sub.add_parser("agent", help="node agents: `agent check|install|start|stop|status [node]`")
    s.add_argument("action", choices=["check", "install", "uninstall", "apply", "start", "stop", "status"])
    s.add_argument("node", nargs="?", help="execution node (default: all nodes)")
    s.set_defaults(fn=cmd_agent)

    s = sub.add_parser("shell", help="an af prompt: af commands without the prefix; `claude` and `codex` "
                                     "start an agent on a goal you paste (also: af with no arguments)")
    s.set_defaults(fn=cmd_shell)

    s = sub.add_parser("research", help="start Claude Code or Codex on a goal, guided by memory and human "
                                        "feedback: `research claude|codex [--goal TEXT] [--node N] [-- AGENT_OPTIONS]`")
    s.add_argument("agent", choices=["claude", "codex"])
    s.add_argument("--goal", help="the goal (default: paste it at the prompt)")
    s.add_argument("--goal-file", help="read the goal from a file")
    s.add_argument("--node", help="the node to name in the briefing (default: default_node)")
    s.add_argument("--no-briefing", action="store_true",
                   help="give the agent exactly the goal, without af's briefing (for comparisons; still recorded)")
    s.set_defaults(fn=cmd_research)

    s = sub.add_parser("sessions", help="agent sessions: goal, agent and version, runs and best score")
    s.add_argument("id", nargs="?", type=int, help="one session in detail")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_sessions)

    s = sub.add_parser("migrate", help="CUDA -> Neuron: `migrate scan [FILE]`, `migrate start claude|codex`, "
                                       "`migrate parity CUDA_NODE NEURON_NODE [TIME]`")
    s.add_argument("action", choices=["scan", "start", "parity"])
    s.add_argument("args", nargs="*", help="scan: a file; start: claude or codex; parity: two nodes and a time")
    s.add_argument("--node", help="start: the Neuron node to port to (default: the first in af.json)")
    s.add_argument("--note", help="start: added to the migration goal, e.g. a run budget")
    s.set_defaults(fn=cmd_migrate)

    s = sub.add_parser("compare", help="runs side by side: score, hardware, time and every metric they printed")
    s.add_argument("runs", nargs="+")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("mcp", help="serve this workspace to MCP clients (Claude Desktop, Codex app) over stdio")
    s.add_argument("--workspace", help="the workspace folder (default: the one af finds from here)")
    s.set_defaults(fn=cmd_mcp)

    s = sub.add_parser("lesson", help='lessons any later experiment should know: `lesson add "..."`, `lesson`')
    s.add_argument("action", nargs="?", default="list", choices=["list", "add"])
    s.add_argument("text", nargs="*")
    s.add_argument("--platform", help="the platform it applies to (neuron, cuda, mps, cpu, or a node); default: any")
    s.add_argument("--confidence", choices=["high", "medium", "low"])
    s.add_argument("--evidence", help="what it rests on, e.g. 'r012 vs r011' or 'three sessions'")
    s.set_defaults(fn=cmd_lesson)

    s = sub.add_parser("ui", help="the Control Center (observability): `ui start|stop|restart|status|log|check|open`")
    s.add_argument("action", nargs="?", default="status",
                   choices=["start", "stop", "restart", "status", "log", "check", "open"])
    s.add_argument("--lines", type=int, default=60, help="log lines to show before following")
    s.set_defaults(fn=cmd_ui)

    s = sub.add_parser("cleanup", help="remove everything af put on a node (asks first)")
    s.add_argument("node")
    s.add_argument("--include-data", action="store_true", help="also delete the downloaded data cache")
    s.add_argument("--yes", action="store_true", help="do not ask")
    s.set_defaults(fn=cmd_cleanup)

    s = sub.add_parser("metrics", help="live node metrics and TRAINING/IDLE state, from the node agents")
    s.add_argument("node", nargs="?", help="execution node (default: all)")
    s.add_argument("--watch", action="store_true", help="refresh every 3 seconds")
    s.add_argument("--json", action="store_true", help="raw JSON, for scripts and agents")
    s.set_defaults(fn=cmd_metrics)

    s = sub.add_parser("nodes", help="list the controller and execution nodes")
    s.set_defaults(fn=cmd_nodes)

    COMMANDS.update(sub.choices)
    return ap


def read_command_line(argv):
    """(argv as af parses it, profile or None): --profile taken out, `af <node> <action>` rewritten."""
    argv, profile = list(argv), None
    if "--profile" in argv:  # any command: which training profile to use
        i = argv.index("--profile")
        if i + 1 >= len(argv):
            sys.exit("af: --profile needs a name, e.g. --profile docs-example (see af profile list)")
        profile = argv[i + 1]
        del argv[i:i + 2]
    if not COMMANDS:
        build_parser()
    if argv[:1] in (["claude"], ["codex"]):  # `af claude` is `af research claude`
        argv = ["research", *argv]
    AGENT_OPTIONS.clear()
    if argv[:1] in (["research"], ["migrate"]) and "--" in argv:
        i = argv.index("--")
        AGENT_OPTIONS.extend(argv[i + 1:])
        argv = argv[:i]
    return node_first(argv), profile


def main(argv=None):
    ap = build_parser()
    global PROFILE_OVERRIDE
    PROFILE_OVERRIDE = None
    argv, PROFILE_OVERRIDE = read_command_line(sys.argv[1:] if argv is None else argv)
    if not argv:  # `af` alone: the shell at a terminal; help for scripts
        if not sys.stdin.isatty():
            ap.print_help()
            return
        argv = ["shell"]
    a = ap.parse_args(argv)
    started, ROWS_SHOWN[0] = time.time(), 0
    try:
        a.fn(a)
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        pass
    except Exception as e:  # never a bare traceback: say what failed and how to get help
        if os.environ.get("AF_DEBUG"):
            raise
        unexpected(argv, e)
    finally:
        if (a.cmd in MEMORY_READS and not os.environ.get("AF_NO_MEMORY_LOG")
                and getattr(a, "action", None) not in ("add", "on", "off", "import", "distill", "serve", "pull", "share")):
            log_memory_read(argv, started)
        db.close_all()


MEMORY_READS = {"q", "sql", "feedback", "trace", "knowledge"}


def session_id() -> int | None:
    """The agent session this command runs in (set by `af research`), if any."""
    s = os.environ.get("AF_SESSION", "")
    return int(s) if s.isdigit() else None


def who_asks() -> str:
    """Who is reading memory: a coding agent (from its environment), else the person."""
    if os.environ.get("AF_WHO"):
        return os.environ["AF_WHO"]
    if os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude-code"
    if any(k.startswith("CODEX_") for k in os.environ):
        return "codex"
    return os.environ.get("AF_AUTHOR") or getpass.getuser()


def log_memory_read(argv, started: float) -> None:
    try:
        p = Project.find()
        con = p.con()
        with con:
            con.execute("INSERT INTO memory_log (at, who, command, task, rows, ms, session) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (now(), who_asks(), " ".join(argv)[:500], p.profile, ROWS_SHOWN[0],
                         round((time.time() - started) * 1000, 1), session_id()))
    except (SystemExit, Exception):  # the log must never break a command
        pass


def unexpected(argv, e: Exception) -> None:
    """Explain an unexpected error briefly, keep the full traceback in a log, and exit 1."""
    import traceback
    command = "af " + " ".join(argv)
    log = None
    try:
        root = Project.find().root
        log = root / "logs" / "af-errors.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("a") as f:
            f.write(f"\n--- {dt.datetime.now().isoformat(timespec='seconds')}  {command}\n")
            traceback.print_exception(e, file=f)
    except (SystemExit, OSError):
        pass
    hints = {
        "ConnectionRefusedError": "a service or node did not answer; check it with af check",
        "FileNotFoundError": "a file af needs is missing; check af.json paths with af check",
        "PermissionError": "af could not read or write a file; check its permissions",
        "JSONDecodeError": "a JSON file (af.json, profile.json) is not valid JSON",
    }
    lines = [f"af: '{command}' failed unexpectedly: {type(e).__name__}: {e}"]
    if type(e).__name__ in hints:
        lines.append(f"  Likely cause: {hints[type(e).__name__]}")
    lines.append(f"  Usage of this command: {command.split()[0]} {argv[0] if argv else ''} --help".rstrip())
    lines.append("  Readiness of every node: af check")
    if log:
        lines.append(f"  Full details: {log.relative_to(root)} (or rerun with AF_DEBUG=1)")
    lines.append("  This is probably a bug in af; please report it with that log.")
    sys.exit("\n".join(lines))


if __name__ == "__main__":
    main()
