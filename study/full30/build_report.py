# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Read local study databases into a reproducible evidence CSV and Matplotlib SVG charts.

    python build_report.py --refresh   # read-only DB snapshot, then render charts
    python build_report.py             # render the committed CSV without access to workspaces

Matplotlib is needed only for this reporting script, never for the af CLI. No data samples,
credentials, SSH settings, model weights or complete logs enter the artifacts.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPYRIGHT = "Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0"
FIELDS = ["hypothesis", "node", "workspace", "condition", "agent", "profile", "baseline",
          "full_score", "full_run", "status", "agent_runs", "checks", "failures", "seconds",
          "time_budget", "training_seconds", "charged_seconds_est", "startup_allowance_est",
          "budget_overrun_est", "tokens_M", "steps", "params_M", "started_utc",
          "source_sha", "session_exit", "evidence"]
HISTORICAL = {
    "af-full": ("H1", "v1"), "af-full-dgx": ("H3", "v1"),
    "af-oneshot-trn2": ("H1", "v2"), "af-oneshot-dgx": ("H3", "v2"),
    "af-oneshot-trn2-v3": ("H1", "v3"), "af-oneshot-dgx-v3": ("H3", "v3"),
    "af-oneshot-dgx-v4": ("H3", "v4"), "af-control-dgx": ("H3", "control"),
}


def identify(name: str):
    if name in HISTORICAL:
        return HISTORICAL[name]
    if name.startswith("af-seed-"):
        return ("H3" if "dgx" in name else "H1"), "initialization-seed rerun"
    if name.startswith("af-xfer-tinystories"):
        return "H2", "knowledge"
    if name.startswith("af-control-tinystories"):
        return "H2", "control"
    if name.startswith("af-control-trn2"):
        return "H1", "control"
    if name.startswith("af-control-dgx"):
        return "H3", "control"
    if name.startswith("af-nanogpt-gpu"):
        return "H4", "GPU reference"
    if name.startswith("af-nanogpt-port"):
        return "H4", "port"
    if name.startswith("af-codex-"):
        return ("H3" if "dgx" in name else "H1"), "knowledge (Codex)"
    return None


def snapshot(home: Path) -> list[dict]:
    evidence = []
    for ws in sorted(home.glob("af-*")):
        kind = identify(ws.name)
        path = ws / "af.db"
        if not kind or not path.is_file():
            continue
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            runs = con.execute("SELECT r.*,p.num AS time_budget FROM runs r LEFT JOIN params p "
                               "ON p.run=r.name AND p.key='TIME_BUDGET' ORDER BY r.started_at,r.name").fetchall()
            sessions = con.execute("SELECT agent,exit_code,ended_at FROM sessions ORDER BY id").fetchall()
            metrics = {(r["run"], r["key"]): r["value"] for r in con.execute("SELECT * FROM metrics")}
        if not runs:
            continue
        hypothesis, condition = kind
        baseline = next((r for r in runs if r["name"] == "r001"), None)
        attempts = [r for r in runs if r["session"] is not None]
        full = [r for r in attempts if (r["time_budget"] or 0) >= 1800]
        valid = [r for r in full if r["status"] == "done" and r["metric"] is not None]
        selected = min(valid, key=lambda r: r["metric"]) if valid else (full[-1] if full else baseline or runs[-1])
        agent = sessions[-1]["agent"] if sessions else "none"
        if valid:
            status = "scored"
        elif condition == "GPU reference" and baseline and baseline["status"] == "done":
            status = "scored reference"
        else:
            status = "incomplete" if sessions else "baseline " + (baseline or runs[-1])["status"]
        if any(r["status"] == "running" for r in runs):
            status = "running"
        level = "single full run; no seed reruns"
        if condition == "initialization-seed rerun":
            protocol = ws / "seed-protocol.json"
            info = json.loads(protocol.read_text()) if protocol.is_file() else {}
            verified = info.get("verified") is True
            level = (f"verified initialization-seed rerun of {info.get('source_workspace')}/{info.get('source_run')}; "
                     f"torch initialization seed {info.get('original_seed')}->{info.get('seed')}; other RNG constants fixed") if verified else \
                    "requested initialization-seed rerun; source protocol not yet verified"
        if condition in ("v3", "v4", "knowledge", "knowledge (Codex)"):
            level += "; supplied reference carried forward/adapted, not independent discovery"
        if condition == "GPU reference":
            level = "as-written GPU reference; one run; no seed reruns"
            if "ownership corrected" in (selected["why"] or ""):
                level = "GPU reference with batch ownership and dummy-target dtype corrected; model/loop unchanged; no seed reruns"
        if not valid and status != "scored reference":
            level = "no scored full run; no efficacy evidence"
        if sessions and sessions[-1]["ended_at"] is None:
            level += "; agent session unclosed/interrupted"
        if ws.name == "af-control-tinystories":
            level += "; inherited failed baseline, no separate training attempt"
        charged = metrics.get((selected["name"], "charged_seconds_est"))
        budget = metrics.get((selected["name"], "budget_seconds"))
        evidence.append(dict(
            hypothesis=hypothesis, node=selected["node"], workspace=ws.name, condition=condition,
            agent=agent, profile=selected["profile"],
            baseline=baseline["metric"] if baseline and condition != "port" else None,
            full_score=selected["metric"] if valid else None, full_run=selected["name"] if valid else "",
            status=status, agent_runs=len(attempts),
            checks=sum((r["time_budget"] or 0) < 1800 for r in (runs if condition == "GPU reference" else attempts)),
            failures=sum(r["status"] in ("failed", "lost") for r in runs), seconds=selected["seconds"],
            time_budget=selected["time_budget"], started_utc=selected["started_at"],
            training_seconds=metrics.get((selected["name"], "training_seconds")),
            charged_seconds_est=charged,
            startup_allowance_est=metrics.get((selected["name"], "startup_allowance_est")),
            budget_overrun_est=max(0, charged - budget) if charged is not None and budget is not None else None,
            tokens_M=metrics.get((selected["name"], "total_tokens_M")),
            steps=metrics.get((selected["name"], "num_steps")),
            params_M=metrics.get((selected["name"], "num_params_M")),
            source_sha=selected["source_sha"], session_exit=sessions[-1]["exit_code"] if sessions else "",
            evidence=level))
    return evidence


def write_csv(rows: list[dict]) -> None:
    with open(HERE / "evidence.csv", "w", newline="") as f:
        f.write(f"# {COPYRIGHT}\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv() -> list[dict]:
    lines = (HERE / "evidence.csv").read_text().splitlines()
    return list(csv.DictReader(line for line in lines if not line.startswith("#")))


def numeric(row: dict, key: str):
    val = row.get(key)
    return float(val) if val not in (None, "") else None


def render(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": COPYRIGHT})

    def save(fig, name):
        fig.tight_layout()
        output = io.StringIO()
        fig.savefig(output, format="svg", metadata={"Date": None, "Creator": COPYRIGHT})
        svg = output.getvalue()
        if svg.startswith("<?xml"):
            svg = svg.split("\n", 1)[1]
        svg = "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"
        (HERE / name).write_text(f"<!-- {COPYRIGHT} -->\n" + svg)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    labels = ["Baseline", "v1", "v2", "v3", "v4"]
    for node, color in [("aws-trn2", "#2563eb"), ("dgx-gb10", "#c2410c")]:
        candidates = [r for r in rows if r["node"] == node and r["condition"] in labels[1:]]
        if not candidates:
            continue
        values = [numeric(candidates[0], "baseline")]
        for version in labels[1:]:
            row = next((r for r in candidates if r["condition"] == version), {})
            values.append(numeric(row, "full_score"))
        ax.plot(range(5), [float('nan') if x is None else x for x in values], "o-", color=color, label=node)
        for i, value in enumerate(values):
            if value is not None:
                ax.annotate(f"{value:.4f}", (i, value), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("Validation bits per byte (lower is better)")
    ax.set_title("ClimbMix: knowledge versions, one run per point")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    save(fig, "rounds.svg")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, hypothesis in zip(axes, ["H1", "H3"]):
        chosen = [r for r in rows if r["hypothesis"] == hypothesis]
        knowledge = next((r for r in chosen if r["condition"] == "v3"), {})
        vals = [("Baseline", numeric(knowledge, "baseline")), ("Knowledge v3\nClaude", numeric(knowledge, "full_score"))]
        for agent in ["claude-code", "codex"]:
            scores = [numeric(r, "full_score") for r in chosen if r["condition"] == "control" and r["agent"] == agent]
            scores = [s for s in scores if s is not None]
            vals.append((f"Control\n{'Claude' if agent == 'claude-code' else 'Codex'}", scores[-1] if scores else None))
        scores = [numeric(r, "full_score") for r in chosen if r["condition"] == "knowledge (Codex)"]
        scores = [s for s in scores if s is not None]
        vals.append(("Knowledge\nCodex", scores[-1] if scores else None))
        ax.bar(range(len(vals)), [v or 0 for _, v in vals], color=["#64748b", "#2563eb", "#c2410c", "#b45309", "#0d9488"])
        for i, (_, val) in enumerate(vals):
            ax.text(i, (val or .07) + .035, f"{val:.4f}" if val is not None else "Pending /\nno score", ha="center", fontsize=8)
        ax.set_xticks(range(len(vals)), [label for label, _ in vals], fontsize=8)
        ax.set_title("Trainium" if hypothesis == "H1" else "DGX GB10")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Validation bits per byte (lower is better)")
    fig.suptitle("Attribution: n=1; agent differences are a confound", fontsize=11)
    save(fig, "controls.svg")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, hypothesis, title in zip(axes, ["H2", "H4"], ["TinyStories transfer (Neuron)", "nanoGPT CUDA → Neuron"]):
        chosen = [r for r in rows if r["hypothesis"] == hypothesis]
        if hypothesis == "H2":
            vals = [("Baseline", next((numeric(r, "baseline") for r in chosen if numeric(r, "baseline") is not None), None))]
            for condition in ["knowledge", "control"]:
                scores = [numeric(r, "full_score") for r in chosen if r["condition"] == condition]
                scores = [s for s in scores if s is not None]
                vals.append((condition.title(), scores[-1] if scores else None))
        else:
            refs = [numeric(r, "baseline") for r in chosen if r["condition"] == "GPU reference" and r["status"] == "scored reference"]
            ports = [numeric(r, "full_score") for r in chosen if r["condition"] == "port" and numeric(r, "full_score") is not None]
            vals = [("GPU reference", refs[-1] if refs else None), ("Neuron port", ports[-1] if ports else None)]
        ax.bar(range(len(vals)), [v or 0 for _, v in vals], color=["#64748b", "#2563eb", "#c2410c"][:len(vals)])
        for i, (_, val) in enumerate(vals):
            ax.text(i, (val or .04) + .03, f"{val:.4f}" if val is not None else "Pending /\nno score", ha="center", fontsize=9)
        ax.set_ylim(0, max([v for _, v in vals if v is not None] + [1]) * 1.2)
        ax.set_xticks(range(len(vals)), [label for label, _ in vals])
        ax.set_title(title)
        ax.set_ylabel("Validation bits per byte")
        ax.grid(axis="y", alpha=.25)
    save(fig, "transfer-migration.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refresh", action="store_true", help="refresh evidence from the user's local workspaces (read-only)")
    args = ap.parse_args()
    if args.refresh:
        write_csv(snapshot(Path.home()))
    render(read_csv())
