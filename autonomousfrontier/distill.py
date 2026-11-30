# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""The Table of Knowledge: what an experiment history taught, distilled into a table to share.

A history of runs (settings, code changes, scores, parents) becomes one row per setting and one
per code area: how often a change helped or hurt, by how much, in which direction, where the best
runs' values sit, and, for numeric settings, a fitted effect per doubling of the value. Only
changes that were the single change against their parent count as evidence; bundled changes are
reported separately as weak evidence. The table holds no source code, diffs, run names or notes,
so it can be shared without the experiments themselves.
"""
from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _confidence(n: int, agree: int) -> str:
    share = agree / n if n else 0
    if n >= 4 and share >= 0.75:
        return "high"
    if n >= 2 and share >= 0.66:
        return "medium"
    return "low"


def _settings_only(block: str, diff: str | None) -> bool:
    """A code change that only edits constant values (how imported histories record settings)."""
    return "config" in block.lower() or (diff or "").startswith("value:")


SEED_KEYS = ("SEED", "RANDOM_SEED", "seed")


def distill(db_path: Path, *, platform: str | None, profile: str | None, noise: float,
            goal: str = "min", rerun_offset: float | None = None) -> dict:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    where, args = ["r.status='done'", "r.metric IS NOT NULL"], []
    if platform:
        where.append("r.node_type=?")
        args.append(platform)
    if profile:
        where.append("r.profile=?")
        args.append(profile)
    runs = {r["name"]: r for r in con.execute(f"SELECT r.* FROM runs r WHERE {' AND '.join(where)}", args)}
    sign = 1 if goal == "min" else -1          # better = lower metric when goal is min

    settings_changed = defaultdict(list)
    for r in con.execute("SELECT run, key, old_value, new_value FROM param_changes"):
        if r["run"] in runs:
            settings_changed[r["run"]].append(r)
    code_changed = defaultdict(list)
    for r in con.execute("SELECT run, block, kind, diff FROM code_changes"):
        if r["run"] in runs and not (settings_changed[r["run"]] and _settings_only(r["block"], r["diff"])):
            code_changed[r["run"]].append(r)

    setting_rows, code_rows = defaultdict(list), defaultdict(list)
    bundled = defaultdict(list)
    for name, run in runs.items():
        parent = runs.get(run["parent"]) if run["parent"] else None
        if parent is None or parent["metric_name"] != run["metric_name"]:
            continue
        delta = sign * (run["metric"] - parent["metric"])   # < 0 is an improvement, for either goal
        s, c = settings_changed[name], code_changed[name]
        if len(s) == 1 and not c:
            setting_rows[s[0]["key"]].append((s[0]["old_value"], s[0]["new_value"], delta))
        elif len(c) == 1 and not s:
            code_rows[c[0]["block"]].append(delta)
        else:
            for x in s:
                bundled[("setting", x["key"])].append(delta)
            for x in c:
                bundled[("code", x["block"])].append(delta)

    # where the best runs' values sit: the best tenth of runs (at least 5)
    ranked = sorted(runs.values(), key=lambda r: sign * r["metric"])
    top = [r["name"] for r in ranked[:max(5, len(ranked) // 10)]]
    best_values = defaultdict(list)
    if top:
        marks = ",".join("?" * len(top))
        for r in con.execute(f"SELECT key, num FROM params WHERE run IN ({marks}) AND num IS NOT NULL", top):
            best_values[r["key"]].append(r["num"])

    # The rerun offset: most changes are made against the best run so far, which is partly the
    # luckiest; a plain rerun of it scores worse by about this much. Measured from seed-only
    # changes when the history has them (the champion re-run with other seeds).
    seed_key = next((k for k in SEED_KEYS if setting_rows.get(k)), None)
    if rerun_offset is None:
        rerun_offset = max(0.0, statistics.median(d for _, _, d in setting_rows[seed_key])) if seed_key else 0.0
    calibration = ({"setting": seed_key, "reruns": len(setting_rows[seed_key]),
                    "effects": sorted(round(d, 6) for _, _, d in setting_rows[seed_key])} if seed_key else None)

    def summary(deltas):
        helped = sum(d <= -noise for d in deltas)                 # beat the parent outright
        hurt = sum(d >= rerun_offset + noise for d in deltas)     # worse than a plain rerun would be
        return {"n": len(deltas), "helped": helped, "hurt": hurt, "neutral": len(deltas) - helped - hurt,
                "median_effect": round(statistics.median(deltas), 6), "best_effect": round(min(deltas), 6)}

    settings = []
    for key in sorted((set(setting_rows) | {k for kind, k in bundled if kind == "setting"}) - set(SEED_KEYS)):
        rows = setting_rows.get(key, [])
        entry = {"subject": key, **(summary([d for _, _, d in rows]) if rows else {"n": 0})}
        numeric = [(_num(o), _num(n), d) for o, n, d in rows if _num(o) is not None and _num(n) is not None]
        up = [d for o, n, d in numeric if n > o]
        down = [d for o, n, d in numeric if n < o]
        if up:
            entry["raised"] = summary(up)
        if down:
            entry["lowered"] = summary(down)
        values = [v for o, n, _ in numeric for v in (o, n)]
        if values:
            entry["values_tried"] = [min(values), max(values)]
        if best_values.get(key):
            entry["best_runs_values"] = [min(best_values[key]), max(best_values[key])]
        # a one-variable model: effect per doubling of the value (least squares, through the origin)
        pts = [(math.log2(n / o), d) for o, n, d in numeric if o > 0 and n > 0 and o != n]
        if len(pts) >= 3:
            sxx = sum(x * x for x, _ in pts)
            entry["effect_per_doubling"] = round(sum(x * y for x, y in pts) / sxx, 6) if sxx else None
        weak = bundled.get(("setting", key), [])
        entry["bundled"] = len(weak)
        entry["confidence"] = _confidence(entry["n"], max(entry.get("helped", 0), entry.get("hurt", 0)))
        entry["finding"] = _setting_finding(entry)
        settings.append(entry)

    code = []
    for block in sorted(set(code_rows) | {k for kind, k in bundled if kind == "code"}):
        deltas = code_rows.get(block, [])
        entry = {"subject": block, **(summary(deltas) if deltas else {"n": 0})}
        entry["bundled"] = len(bundled.get(("code", block), []))
        entry["confidence"] = _confidence(entry["n"], max(entry.get("helped", 0), entry.get("hurt", 0)))
        entry["finding"] = _code_finding(entry)
        code.append(entry)

    order = {"high": 0, "medium": 1, "low": 2}
    settings.sort(key=lambda e: (order[e["confidence"]], -e["n"]))
    code.sort(key=lambda e: (order[e["confidence"]], -e["n"]))
    con.close()
    first = min((r["started_at"] for r in runs.values() if r["started_at"]), default=None)
    last = max((r["started_at"] for r in runs.values() if r["started_at"]), default=None)
    any_run = next(iter(runs.values()), None)
    return {
        "format": "autonomousfrontier-table-of-knowledge/1",
        "noise": noise, "rerun_offset": round(rerun_offset, 6),
        "source": {"runs": len(runs), "platform": platform, "profile": profile,
                   "hardware": sorted({r["node_subtype"] for r in runs.values() if r["node_subtype"]}),
                   "metric": any_run["metric_name"] if any_run else None, "goal": goal,
                   "period": [first[:10] if first else None, last[:10] if last else None]},
        "method": {
            "evidence": "a change counts only when it was the single change against its parent run; "
                        "changes made together with others are counted under 'bundled' as weak evidence",
            "effect": "metric change against the parent run, signed so that negative is better",
            "rerun_offset": f"{rerun_offset:+.4f}: how much worse a plain rerun of a parent scores, because parents "
                            "are mostly the best run so far and partly lucky"
                            + (f" (measured: {calibration['setting']}-only reruns, effects {calibration['effects']})"
                               if calibration else " (given; no seed-only reruns in this history)"),
            "helped": f"beat its parent by more than {noise} (conservative: the parent had the luck)",
            "hurt": f"worse than a plain rerun would be (effect above {rerun_offset + noise:+.4f}); in between: "
                    "no better than a rerun, counted as neutral",
            "effect_per_doubling": "least-squares slope of the effect on log2(new/old), numeric settings, 3+ changes",
            "confidence": "high: 4+ isolated changes, 75%+ agreeing; medium: 2+, 66%+; else low",
        },
        "settings": settings,
        "code": code,
        "lessons": [],
    }


def _setting_finding(e: dict) -> str:
    if not e["n"]:
        return f"Only changed together with other things ({e['bundled']} runs): no isolated evidence."
    up, down = e.get("raised"), e.get("lowered")
    best = e.get("best_runs_values")
    near = (f" near {best[0]:g}" + (f"–{best[1]:g}" if best[1] != best[0] else "")) if best else ""
    if up and down and up["hurt"] > up["n"] / 2 and down["hurt"] > down["n"] / 2:
        return (f"Already tuned{near}: raising it ({up['hurt']} of {up['n']}) and lowering it "
                f"({down['hurt']} of {down['n']}) were worse than a rerun.")
    if not e["helped"] and not e["hurt"]:
        return f"No measurable effect: {e['n']} changes, none beyond a rerun of the parent." + \
               (f" Best runs used{near[5:]}." if best else "")
    parts = []
    for word, side in (("Raising", "raised"), ("Lowering", "lowered")):
        s = e.get(side)
        if s:
            verdict = ("helped" if s["helped"] > s["hurt"] else "hurt" if s["hurt"] > s["helped"]
                       else "was mixed" if s["helped"] else "made no measurable difference")
            parts.append(f"{word} it {verdict} ({s['helped']} helped, {s['hurt']} hurt of {s['n']}; "
                         f"median {s['median_effect']:+.4f})")
    if not parts:
        parts.append(f"{e['helped']} helped, {e['hurt']} hurt of {e['n']} changes (median {e['median_effect']:+.4f})")
    if e.get("best_runs_values"):
        lo, hi = e["best_runs_values"]
        parts.append(f"best runs used {lo:g}" + (f"–{hi:g}" if hi != lo else ""))
    return "; ".join(parts) + "."


def _code_finding(e: dict) -> str:
    if not e["n"]:
        return f"Only changed together with other things ({e['bundled']} runs): no isolated evidence."
    lean = ("mostly helped" if e["helped"] > e["hurt"] else "mostly hurt" if e["hurt"] > e["helped"]
            else "were mixed" if e["helped"] else "made no measurable difference")
    return (f"Changes here {lean}: {e['helped']} helped, {e['hurt']} hurt, {e['neutral']} neutral of {e['n']} "
            f"(median {e['median_effect']:+.4f}, best {e['best_effect']:+.4f}).")


def markdown(table: dict, title: str) -> str:
    s = table["source"]
    out = [f"# {title}", "",
           f"{s['runs']} runs on {s['platform'] or 'all platforms'} ({', '.join(s['hardware']) or '?'}), "
           f"{s['period'][0]} to {s['period'][1]}; metric `{s['metric']}` ({'lower' if s['goal'] == 'min' else 'higher'} "
           "is better). Effects are signed so that negative is better.", "",
           *([f"**Workload:** {table['context']}", ""] if table.get("context") else []),
           *[f"- **{k}:** {v}" for k, v in table["method"].items()], ""]
    recipe = table.get("recipe") or {}
    if recipe:
        out += ["## Recipe: the best known configuration (start here)", "", recipe.get("summary", ""), ""]
        out += [f"- **{c['name']}:** {c['what']}" + (f" *Evidence: {c['evidence']}.*" if c.get("evidence") else "")
                for c in recipe.get("components", [])] + [""]
    if table.get("path"):
        out += ["## Path: measured steps from the baseline to the best", "", "| Step | Change | Effect |", "|---|---|---|"]
        out += [f"| {s.get('step', '')} | {s['change']} | {s['effect']:+.4f} |" for s in table["path"]] + [""]
    if table.get("lessons"):
        out += ["## Lessons", ""] + [f"- {x['text']}" + (f" *Evidence: {x['evidence']}.*" if x.get("evidence") else "")
                                     + (f" [{x['status']}]" if x.get("status") != "reviewed" else "")
                                     for x in table["lessons"]] + [""]
    out += ["## Settings", "", "| Setting | Isolated | Helped | Hurt | Median | Per doubling | Confidence | Finding |",
            "|---|---|---|---|---|---|---|---|"]
    for e in table["settings"]:
        per = e.get("effect_per_doubling")
        out.append(f"| {e['subject']} | {e['n']} | {e.get('helped', '')} | {e.get('hurt', '')} | "
                   f"{e.get('median_effect', ''):{'+.4f' if e['n'] else ''}} | {'' if per is None else f'{per:+.4f}'} | "
                   f"{e['confidence']} | {e['finding']} |")
    out += ["", "## Code areas", "", "| Area | Isolated | Helped | Hurt | Median | Confidence | Finding |",
            "|---|---|---|---|---|---|---|"]
    for e in table["code"]:
        out.append(f"| {e['subject']} | {e['n']} | {e.get('helped', '')} | {e.get('hurt', '')} | "
                   f"{e.get('median_effect', ''):{'+.4f' if e['n'] else ''}} | {e['confidence']} | {e['finding']} |")
    return "\n".join(out) + "\n"


def write(table: dict, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = dict(table, title=title)
    (out_dir / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    (out_dir / "TABLE.md").write_text(markdown(table, title))
