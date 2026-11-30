# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Build knowledge.db: Trainium2 runs from a month of training at DLYog, in af's own schema.

    python3 reference/neuron-trn2/build.py /path/to/offline-analysis/experiments.db

The source database is opened read-only and copied as it is: every run's settings (the
train.py constants), its measured outcomes, its parent, and which code blocks changed
against that parent. Import it into memory as neuron knowledge with `af knowledge import neuron-trn2`.
"""
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from autonomousfrontier import db  # noqa: E402

TASK = "climbmix-nki"                     # the training profile these runs belong to
PREFIX = "trn2-"                          # keeps imported names apart from new runs
OUTCOMES = ["num_params_M", "flops_per_token", "num_steps", "total_tokens_M", "training_secs", "tokens_per_sec"]
NOT_SETTINGS = {"exp_id", "run", "family", "project", "baseline", "submission", "run_date", "val_bpb",
                "author", "kind", *OUTCOMES}


def main(source: str) -> None:
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    out_path = HERE / "knowledge.db"
    out_path.unlink(missing_ok=True)
    out = db.connect(out_path)
    parents = {r["run"]: r["parent_run"] for r in src.execute("SELECT run, parent_run FROM lineage")}
    runs = [(r, None) for r in src.execute("SELECT * FROM experiments ORDER BY exp_id")]
    runs += [(r, r["kind"]) for r in src.execute("SELECT * FROM short_runs ORDER BY exp_id")]
    for r, kind in runs:
        name = PREFIX + r["run"]
        parent = parents.get(r["run"])
        family = r["family"] if "family" in r.keys() else f"short screen ({kind})"
        out.execute("INSERT INTO runs (name, parent, node, node_type, node_subtype, status, why, author, started_at,"
                    " seconds, metric, metric_name, profile) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (name, PREFIX + parent if parent else None, "trn2-history", "neuron", "trn2", "done",
                     family, r["author"], r["run_date"] if "run_date" in r.keys() else None,
                     r["training_secs"], r["val_bpb"], "public_val_bpb", TASK))
        for key in r.keys():
            value = r[key]
            if key in NOT_SETTINGS or value is None:
                continue
            text = repr(int(value)) if float(value).is_integer() else repr(value)
            out.execute("INSERT INTO params VALUES (?,?,?,?)", (name, key, text, value))
        for key in [*OUTCOMES, "val_bpb"]:
            if key in r.keys() and r[key] is not None:
                out.execute("INSERT INTO metrics VALUES (?,?,?)", (name, key, r[key]))
    for c in src.execute("SELECT run, block, code_changed, struct_changed, notes FROM code_blocks_vs_parent "
                         "WHERE code_changed = 1 ORDER BY exp_id, block"):
        kind = "changed" if c["struct_changed"] else "retuned"   # retuned: only numbers moved
        out.execute("INSERT INTO code_changes VALUES (?,?,?,?)", (PREFIX + c["run"], c["block"], kind, c["notes"]))
    names = {r["run"] for r, _ in runs}
    for d in src.execute("SELECT * FROM diagnostics ORDER BY run_date"):
        # kernel and numerical checks made outside full runs: a note on the run they were for, if any
        out.execute("INSERT INTO notes VALUES (?,?,?,?)",
                    (PREFIX + d["candidate"] if d["candidate"] in names else None, d["run_date"], d["author"],
                     f"[{d['kind']}] {d['candidate']}: {d['metric']} = {d['value']:g} {d['units']}. {d['verdict']}"))
    out.commit()
    n = out.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    print(f"wrote {out_path.relative_to(Path.cwd()) if out_path.is_relative_to(Path.cwd()) else out_path}: "
          f"{n} runs, {out.execute('SELECT COUNT(*) FROM params').fetchone()[0]} settings, "
          f"{out.execute('SELECT COUNT(*) FROM code_changes').fetchone()[0]} code changes, "
          f"{out.execute('SELECT COUNT(*) FROM notes').fetchone()[0]} notes")
    out.execute("VACUUM")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
