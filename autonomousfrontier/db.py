# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""The experiment database: one SQLite file, readable by anyone with `sqlite3`."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    name        TEXT PRIMARY KEY,
    parent      TEXT,              -- run this one was derived from
    node        TEXT,              -- execution node it ran on
    node_type   TEXT,              -- cuda | neuron | mps | cpu
    node_subtype TEXT,             -- gb10, h100, trn2, ...
    status      TEXT NOT NULL,     -- running | done | failed | lost
    why         TEXT,              -- the hypothesis, in one sentence
    author      TEXT,
    source_sha  TEXT,
    started_at  TEXT,
    finished_at TEXT,
    seconds     REAL,              -- wall time on the execution node
    metric      REAL,              -- the project's primary metric
    metric_name TEXT,              -- which metric that is, e.g. public_val_bpb
    profile     TEXT,              -- training profile: its data, tokenizer, metric and baseline
    exit_code   INTEGER,
    log_tail    TEXT,
    session     INTEGER            -- the agent session that started it (sessions.id), if any
);
CREATE TABLE IF NOT EXISTS params (       -- every setting of every run
    run   TEXT NOT NULL REFERENCES runs(name),
    key   TEXT NOT NULL,
    value TEXT NOT NULL,                  -- repr() of the Python literal
    num   REAL,                           -- numeric copy, for sorting and plotting
    PRIMARY KEY (run, key)
);
CREATE TABLE IF NOT EXISTS metrics (      -- every `key: number` line the run printed
    run   TEXT NOT NULL REFERENCES runs(name),
    key   TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run, key)
);
CREATE TABLE IF NOT EXISTS code_changes ( -- code blocks that differ from the parent run
    run   TEXT NOT NULL REFERENCES runs(name),
    block TEXT NOT NULL,                  -- function, Class.method, class, or <module>
    kind  TEXT NOT NULL,                  -- added | removed | changed
    diff  TEXT
);
CREATE TABLE IF NOT EXISTS sources (      -- exact script text, stored once per hash
    sha  TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
    run    TEXT REFERENCES runs(name),
    at     TEXT NOT NULL,
    author TEXT,
    text   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (   -- guidance from people; research agents follow the active ones
    id     INTEGER PRIMARY KEY,
    at     TEXT NOT NULL,
    author TEXT,
    node   TEXT,                         -- NULL: every node
    text   TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1    -- 1: agents must follow it; 0: kept for the record only
);
CREATE TABLE IF NOT EXISTS memory_log ( -- every read of memory: who asked what, and how much came back
    at      TEXT NOT NULL,
    who     TEXT,                        -- claude-code, codex, a user name, or ui
    command TEXT NOT NULL,               -- e.g. q tried MATRIX_LR, sql ..., feedback active
    task    TEXT,
    rows    INTEGER,
    ms      REAL,
    session INTEGER                      -- the agent session that asked, if any
);
CREATE TABLE IF NOT EXISTS sessions (   -- one coding-agent session started by `af research` (or the shell)
    id            INTEGER PRIMARY KEY,
    agent         TEXT NOT NULL,         -- claude-code | codex
    agent_version TEXT,                  -- what `claude --version` / `codex --version` printed
    goal          TEXT NOT NULL,         -- the goal the person gave, verbatim
    started_by    TEXT,
    profile       TEXT,
    node          TEXT,                  -- the node named in the briefing
    started_at    TEXT NOT NULL,
    ended_at      TEXT,
    exit_code     INTEGER
);
CREATE TABLE IF NOT EXISTS lessons (    -- Tables of Knowledge: distilled from a history, shareable without it
    source        TEXT NOT NULL,         -- the table's name (knowledge/<name>/table.json)
    platform      TEXT,                  -- neuron | cuda | mps | cpu
    hardware      TEXT,
    metric        TEXT,
    kind          TEXT NOT NULL,         -- lesson | setting | code
    subject       TEXT,                  -- the setting or code area (none for a lesson)
    finding       TEXT NOT NULL,
    n             INTEGER,               -- isolated changes behind it
    helped        INTEGER,
    hurt          INTEGER,
    median_effect REAL,                  -- signed so that negative is better
    effect_per_doubling REAL,
    best_values   TEXT,
    confidence    TEXT,                  -- high | medium | low
    status        TEXT                   -- lessons: reviewed | draft
);
CREATE TABLE IF NOT EXISTS recipe_settings (   -- a Table of Knowledge's best known settings, with what each does
    source      TEXT NOT NULL,
    key         TEXT NOT NULL,
    value       TEXT NOT NULL,                   -- repr() of the Python value
    description TEXT,
    platform    TEXT,
    PRIMARY KEY (source, key)
);
CREATE TABLE IF NOT EXISTS recipe_code (       -- the code of each recipe component, ready to adapt
    source      TEXT NOT NULL,
    component   TEXT NOT NULL,
    position    INTEGER,                         -- the order to implement the components in
    platform    TEXT,                            -- NULL: any; neuron: Trainium-only (e.g. NKI kernels)
    description TEXT,
    code        TEXT,
    PRIMARY KEY (source, component)
);
CREATE INDEX IF NOT EXISTS params_key ON params(key, value);
CREATE INDEX IF NOT EXISTS changes_block ON code_changes(block);

-- Runs with their parent's metric, so "did this change help?" is one column.
DROP VIEW IF EXISTS run_deltas;
CREATE VIEW run_deltas AS
SELECT r.name, r.parent, r.node_type, r.node_subtype, r.status, r.metric,
       p.metric AS parent_metric, r.metric - p.metric AS delta, r.why, r.started_at
FROM runs r LEFT JOIN runs p ON p.name = r.parent;

-- Settings that differ from the parent run.
DROP VIEW IF EXISTS param_changes;
CREATE VIEW param_changes AS
SELECT c.run, c.key, pp.value AS old_value, c.value AS new_value
FROM params c JOIN runs r ON r.name = c.run
LEFT JOIN params pp ON pp.run = r.parent AND pp.key = c.key
WHERE r.parent IS NOT NULL AND (pp.value IS NULL OR pp.value <> c.value);

-- Knowledge: every setting change and code change, with its effect on the score against the
-- parent run, by training profile and platform (node_type). New runs join as they are recorded.
DROP VIEW IF EXISTS knowledge_settings;
CREATE VIEW knowledge_settings AS
SELECT r.profile, r.node_type AS platform, r.node_subtype AS hardware, pc.run, pc.key,
       pc.old_value, pc.new_value, r.metric - p.metric AS delta, r.metric_name, r.why
FROM param_changes pc JOIN runs r ON r.name = pc.run JOIN runs p ON p.name = r.parent
WHERE r.status = 'done' AND r.metric IS NOT NULL AND p.metric IS NOT NULL
  AND COALESCE(r.metric_name, '') = COALESCE(p.metric_name, '');

DROP VIEW IF EXISTS knowledge_code;
CREATE VIEW knowledge_code AS
SELECT r.profile, r.node_type AS platform, r.node_subtype AS hardware, c.run, c.block, c.kind,
       r.metric - p.metric AS delta, COALESCE(c.diff, '') AS what, r.why
FROM code_changes c JOIN runs r ON r.name = c.run JOIN runs p ON p.name = r.parent
WHERE r.status = 'done' AND r.metric IS NOT NULL AND p.metric IS NOT NULL
  AND COALESCE(r.metric_name, '') = COALESCE(p.metric_name, '');
"""


_open: list[sqlite3.Connection] = []


def close_all() -> None:
    while _open:
        _open.pop().close()


# What older databases called a run's task, and the training profile it is now.
OLD_TASKS = {"task.json": "aws-baseline", "knowledge/neuron-trn2": "climbmix-nki",
             "reference/neuron-trn2/task.json": "climbmix-nki"}


def migrate(con: sqlite3.Connection) -> None:
    """Bring a database made by an earlier af up to date, before the schema is applied."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(runs)")}
    if not cols:
        return
    with con:
        for (view,) in con.execute("SELECT name FROM sqlite_master WHERE type='view'").fetchall():
            con.execute(f"DROP VIEW {view}")   # recreated by the schema
        if "session" not in cols:
            con.execute("ALTER TABLE runs ADD COLUMN session INTEGER")
        log_cols = {r[1] for r in con.execute("PRAGMA table_info(memory_log)")}
        if log_cols and "session" not in log_cols:
            con.execute("ALTER TABLE memory_log ADD COLUMN session INTEGER")
        if "metric_name" not in cols:
            con.execute("ALTER TABLE runs ADD COLUMN metric_name TEXT")
        if "task" in cols and "profile" not in cols:
            con.execute("ALTER TABLE runs RENAME COLUMN task TO profile")
            for old, new in OLD_TASKS.items():
                con.execute("UPDATE runs SET profile=? WHERE profile=?", (new, old))
            con.execute("UPDATE runs SET profile='docs-' || substr(profile, 10, length(profile) - 19) "
                        "WHERE profile LIKE 'dataprep/%/task.json'")
        elif "profile" not in cols:
            con.execute("ALTER TABLE runs ADD COLUMN profile TEXT")
            con.execute("UPDATE runs SET profile='aws-baseline' WHERE profile IS NULL")


def connect(path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(path)
        migrate(con)
        con.executescript(SCHEMA)
        # Runs recorded before then: the metric is the printed value equal to the run's score.
        with con:
            con.execute("""UPDATE runs SET metric_name = (SELECT m.key FROM metrics m
                           WHERE m.run = runs.name AND m.value = runs.metric LIMIT 1)
                           WHERE metric_name IS NULL AND metric IS NOT NULL""")
    con.row_factory = sqlite3.Row
    _open.append(con)
    return con
