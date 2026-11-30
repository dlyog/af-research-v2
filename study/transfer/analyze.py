# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Summarize the transfer study: plain autoresearch (A) vs AutonomousFrontier (B) per dataset.

Reads ~/af-study/<dataset>/<arm>/af.db and session.jsonl; writes results.md and results.csv here.
Only each session's first 8 runs count. "Real" gains are those beyond the noise measured by two
identical reruns of the baseline.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = Path.home() / "af-study"
RUNS = 8


def session_stats(ws: Path) -> dict | None:
    if not (ws / "af.db").exists():
        return None
    con = sqlite3.connect(ws / "af.db")
    con.row_factory = sqlite3.Row
    s = con.execute("SELECT * FROM sessions ORDER BY id LIMIT 1").fetchone()
    if not s:
        return None
    base = con.execute("SELECT metric FROM runs WHERE name='r001'").fetchone()[0]
    runs = con.execute("SELECT name, status, metric, why, "
                       "(SELECT value FROM metrics m WHERE m.run=r.name AND m.key='compile_seconds') AS compile_s, "
                       "(SELECT value FROM metrics m WHERE m.run=r.name AND m.key='num_steps') AS steps "
                       "FROM runs r WHERE session=? ORDER BY started_at LIMIT ?", (s["id"], RUNS)).fetchall()
    best, curve = base, []
    for r in runs:
        if r["status"] == "done" and r["metric"] is not None:
            best = min(best, r["metric"])
        curve.append(best)
    reads = con.execute("SELECT COUNT(*) FROM memory_log WHERE session=?", (s["id"],)).fetchone()[0]
    result = {}
    j = ws / "session.jsonl"
    if j.exists():
        for line in j.read_text().splitlines():
            ev = json.loads(line)
            if ev.get("type") == "result":
                result = ev
    return {"base": base, "curve": curve, "best": best, "runs": len(runs),
            "failed": sum(r["status"] != "done" for r in runs),
            "compile_s": sum(r["compile_s"] or 0 for r in runs),
            "reads": reads, "turns": result.get("num_turns"),
            "minutes": round((result.get("duration_ms") or 0) / 60000, 1),
            "cost_usd": result.get("total_cost_usd"), "agent": s["agent_version"],
            "whys": [r["why"] for r in runs]}


def noise(ds: str) -> float | None:
    db = STUDY / f"{ds}-seed" / "af.db"
    if not db.exists():
        return None
    con = sqlite3.connect(db)
    vals = [m for (m,) in con.execute("SELECT metric FROM runs WHERE name IN ('r001','noise1','noise2') "
                                      "AND status='done'")]
    # identical reruns can match exactly (deterministic run); a gain still has to clear 0.001 to count
    return max(max(vals) - min(vals), 0.001) if len(vals) >= 2 else None


def main() -> None:
    rows, md = [], ["# Transfer study: plain autoresearch (A) vs AutonomousFrontier (B) on Trainium", "",
                    "Each session: Claude Code, 8 runs of 180 s on one trn2.3xlarge, fresh workspace, same "
                    "baseline. Lower BPB is better. Noise: spread of the baseline and two identical reruns "
                    "(at least 0.001).", ""]
    for ds in ("tinystories", "wikitext", "code"):
        n = noise(ds)
        stats = {arm: session_stats(STUDY / ds / arm) for arm in ("A1", "A2", "B1", "B2", "C1", "C2")}
        if not any(stats.values()):
            continue
        md += [f"## {ds}", "", f"Noise (spread of identical baseline runs): {n:.4f}" if n is not None
               else "Noise: not measured yet", "",
               "| Session | Best BPB | Gain vs baseline | Gain / noise | Runs to first real gain | Failed | "
               "Compile s | Memory reads | Turns | Minutes |", "|---|---|---|---|---|---|---|---|---|---|"]
        for arm, st in stats.items():
            if not st:
                continue
            gain = st["base"] - st["best"]
            first = next((i + 1 for i, b in enumerate(st["curve"]) if n is not None and st["base"] - b > n), None)
            rows.append({"dataset": ds, "session": arm, "arm": arm[0], "baseline": round(st["base"], 6),
                         "best": round(st["best"], 6), "gain": round(gain, 6),
                         "gain_over_noise": round(gain / n, 2) if n else None, "first_real_gain_run": first,
                         "failed": st["failed"], "compile_s": round(st["compile_s"]), "memory_reads": st["reads"],
                         "turns": st["turns"], "minutes": st["minutes"], "cost_usd": st["cost_usd"],
                         "runs": st["runs"], "curve": " ".join(f"{x:.4f}" for x in st["curve"])})
            md.append(f"| {arm} | {st['best']:.4f} | {gain:+.4f} | {gain / n:.1f} | {first or '-'} | {st['failed']} | "
                      f"{st['compile_s']:.0f} | {st['reads']} | {st['turns']} | {st['minutes']} |"
                      if n else f"| {arm} | {st['best']:.4f} | {gain:+.4f} | - | - | {st['failed']} | "
                      f"{st['compile_s']:.0f} | {st['reads']} | {st['turns']} | {st['minutes']} |")
        md.append("")
    if rows:
        with open(HERE / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (HERE / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
