# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Summarize verified held-source initialization reruns from the evidence snapshot.

Only a verified rerun and its exact original full run form a group. Different
knowledge versions, same-seed executions and unverified edits are excluded.
Small samples describe these executions, not statistical significance.
"""
from __future__ import annotations

import csv
import re
import statistics

if __package__:
    from .build_report import COPYRIGHT, HERE, numeric, read_csv
else:
    from build_report import COPYRIGHT, HERE, numeric, read_csv

FIELDS = ["hypothesis", "node", "agent", "condition", "source_workspace", "source_run",
          "initialization_seeds", "n", "mean_bpb", "sample_sd_bpb", "min_bpb", "max_bpb"]
PROTOCOL = re.compile(r"^verified initialization-seed rerun of ([^/;]+)/([^;]+); "
                      r"torch initialization seed (\d+)->(\d+); other RNG constants fixed$")


def summarize(rows: list[dict]) -> list[dict]:
    anchors = {(r["workspace"], r["full_run"]): r for r in rows
               if r["status"] == "scored" and numeric(r, "full_score") is not None}
    groups = {}
    for row in rows:
        match = PROTOCOL.fullmatch(row.get("evidence", ""))
        if not match or row["status"] != "scored" or numeric(row, "full_score") is None:
            continue
        workspace, run, old, new = match.groups()
        anchor = anchors.get((workspace, run))
        if not anchor or any(row[key] != anchor[key] for key in ("node", "profile", "agent")):
            raise ValueError(f"missing or incompatible seed anchor: {workspace}/{run}")
        if old == new:
            raise ValueError("same-seed execution is not an initialization replication")
        key = workspace, run
        if key not in groups:
            groups[key] = (anchor, {int(old): numeric(anchor, "full_score")})
        scores = groups[key][1]
        if int(new) in scores:
            raise ValueError(f"duplicate initialization seed {new}: {workspace}/{run}")
        scores[int(new)] = numeric(row, "full_score")
    result = []
    for (workspace, run), (anchor, scores) in sorted(groups.items()):
        values = list(scores.values())
        result.append(dict(hypothesis=anchor["hypothesis"], node=anchor["node"], agent=anchor["agent"],
                           condition=anchor["condition"], source_workspace=workspace, source_run=run,
                           initialization_seeds=";".join(map(str, sorted(scores))), n=len(values),
                           mean_bpb=statistics.mean(values), sample_sd_bpb=statistics.stdev(values),
                           min_bpb=min(values), max_bpb=max(values)))
    return result


if __name__ == "__main__":
    rows = summarize(read_csv())
    with (HERE / "seed-summary.csv").open("w", newline="") as f:
        f.write(f"# {COPYRIGHT}\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summarized {len(rows)} verified held-source initialization groups.")
