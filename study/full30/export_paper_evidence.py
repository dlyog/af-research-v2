# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Export a new, immutable paper evidence directory and claim-ledger additions.

Reads only the committed reporting artifacts. Does not copy training data,
databases, logs, credentials or weights; does not publish or push anything.
The destination must be new. Review claims.csv before appending it to the
paper repository's existing evidence/claims.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import shutil
from pathlib import Path

if __package__:
    from .build_report import COPYRIGHT, HERE, numeric, read_csv
else:
    from build_report import COPYRIGHT, HERE, numeric, read_csv

CLAIM_FIELDS = ["id", "kind", "claim", "value", "evidence", "derivation", "status"]
FILES = ["evidence.csv", "source-audit.csv", "seed-summary.csv", "iterations.md",
         "rounds.svg", "controls.svg", "transfer-migration.svg", "build_report.py",
         "summarize_seeds.py", "captured-sources.csv", "archive_sources.py",
         "neuron-port-runtime.json"]


def claim_rows(rows: list[dict], prefix: str) -> list[dict]:
    claims = []
    sources = f"{prefix}/evidence.csv; {prefix}/source-audit.csv; {prefix}/captured-sources.csv"
    for row in rows:
        score = numeric(row, "full_score")
        reference = row["condition"] == "GPU reference" and row["status"] == "scored reference"
        if reference:
            score = numeric(row, "baseline")
        if score is None or row["status"] not in ("scored", "scored reference"):
            continue
        run = "r001" if reference else row["full_run"]
        claims.append(dict(id=f"AF20261004_{row['workspace']}_{run}", kind="observed",
                           claim=f"{row['hypothesis']} {row['workspace']}/{run} captured validation bpb",
                           value=f"{score:.6f}", evidence=sources,
                           derivation=f"Captured scalar output; source {row['source_sha']}; "
                                      f"configured budget {row['time_budget']}s; "
                                      f"reported charged time {row['charged_seconds_est']}s; "
                                      f"positive charged overrun {row['budget_overrun_est']}s; {row['evidence']}",
                           status="observed execution; not independent logits or aggregate recomputation"))
    for hypothesis, workspace in [("H1", "af-full"), ("H2", "af-xfer-tinystories-v2"),
                                  ("H3", "af-full-dgx")]:
        row = next((r for r in rows if r["workspace"] == workspace), None)
        if row is None or numeric(row, "baseline") is None:
            continue
        claims.append(dict(id=f"AF20261004_{hypothesis}_original_baseline", kind="observed",
                           claim=f"{hypothesis} original baseline validation bpb",
                           value=f"{numeric(row, 'baseline'):.6f}", evidence=sources,
                           derivation=f"Original scored r001 record in {workspace}; "
                                      "copied baseline rows are not new physical executions; "
                                      "see source-audit.csv for the r001 script identity",
                           status="captured scalar; baseline training may stop at the 1000-step cap"))
    return claims


def export(destination: Path, revision: str, evidence_prefix: str) -> None:
    if destination.exists():
        raise ValueError("paper evidence destination must be new")
    if not revision or any(c not in "0123456789abcdef" for c in revision) or len(revision) != 40:
        raise ValueError("provide the full af-research Git revision")
    claims = claim_rows(read_csv(), evidence_prefix)
    runtime = json.loads((HERE / "neuron-port-runtime.json").read_text())
    workers = [worker for worker in runtime["workers"]
               if worker["native_libraries"] and worker["neuron_device_fds"]]
    claims.append(dict(id="AF20261004_H4_native_runtime", kind="observed",
                       claim="H4 port workers with loaded native runtime and open Neuron device",
                       value=str(len(workers)), evidence=f"{evidence_prefix}/neuron-port-runtime.json",
                       derivation=f"Read-only /proc process-map and descriptor inspection during "
                                  f"{runtime['workspace']}/{runtime['run']} at {runtime['captured_utc']}",
                       status="live host observation supporting native execution; not signed attestation"))
    with (HERE / "seed-summary.csv").open() as f:
        groups = list(csv.DictReader(line for line in f if not line.startswith("#")))
    for group in groups:
        claims.append(dict(id=f"AF20261004_seed_summary_{group['source_workspace']}_{group['source_run']}",
                           kind="derived", claim=f"{group['hypothesis']} held-source initialization statistics",
                           value=f"n={group['n']}; mean_bpb={group['mean_bpb']}; sample_sd_bpb={group['sample_sd_bpb']}",
                           evidence=f"{evidence_prefix}/seed-summary.csv; {evidence_prefix}/evidence.csv",
                           derivation=f"Arithmetic mean and sample standard deviation across verified "
                                      f"initialization seeds {group['initialization_seeds']}, "
                                      f"including exact anchor {group['source_workspace']}/{group['source_run']}; "
                                      "other explicit RNG constants fixed; different reference versions excluded",
                           status="descriptive small-sample statistics; no significance or causal conclusion"))
    destination.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(HERE / name, destination / name)
    shutil.copyfile(HERE.parent / "transfer/results.md", destination / "negative-transfer-results.md")
    with (destination / "claims.csv").open("w", newline="") as f:
        f.write(f"# {COPYRIGHT}\n")
        writer = csv.DictWriter(f, fieldnames=CLAIM_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(claims)
    (destination / "README.md").write_text(f"""<!-- {COPYRIGHT} -->
# Additional af-research first-run observations

This is a separate October 4–5, 2026 campaign, not a replacement for the paper's
frozen September evidence. Source repository: private `dlyog/af-research-v2`,
revision `{revision}`. Exact captured-script hashes, rather than a driver-start
Git revision alone, identify measured training implementations.

The [evidence snapshot](evidence.csv) lists full-run scores, failures, timing,
agents and qualifications. [Iterations](iterations.md) retain failed tests.
The [source audit](source-audit.csv) checks stored script hashes and local assets
at collection time; it is not remote execution attestation. Scalar scores were
captured from run output; loss/byte aggregate totals and logits are not bundled.
The [captured source archive](captured-sources.csv) contains exact deduplicated
training scripts and collection-time model/evaluator/license companions as
CSV data. Script/model/evaluator payload hashes map to source-audit.csv. Read them
with `archive_sources.read_archive(Path('captured-sources.csv'))`; the returned
dictionary maps full SHA-256 to original source text. This does not execute the
training code. The container's license does not replace payload attribution.
Configured 1800-second budgets allow excluded startup and separate evaluation.
Positive reported charged-time overruns remain explicit.

Different architectures, parameter counts, training tokens, optimizer settings,
agent clients and compiler-cache state confound causal interpretations. Supplied
reference reuse is not independent algorithm discovery. Baselines copied into
fresh workspaces are not additional training executions. Fresh workspaces and
sessions reuse existing hosts and data; these are not cold-host benchmarks.

The [seed summary](seed-summary.csv) includes only verified held-source torch
initialization reruns plus their exact anchor. Other explicit RNG constants
remain fixed. Small sample means and sample standard deviations describe the
executions and do not establish statistical significance.

[Earlier negative transfer results](negative-transfer-results.md) use a different
short-run protocol and must not be pooled with these full-run observations.
[Claim additions](claims.csv) use observed-scalar evidence levels; append them
to the existing paper ledger without replacing historical rows.

Rebuild the three charts offline with Python and matplotlib 3.11.2:
`python build_report.py`. Rebuild seed statistics with
`python summarize_seeds.py`. Do not use `--refresh` on the bundled chart builder:
the local study databases are deliberately absent. No new training or model
calls are required. The source repository's `study/full30/REPORT.md` at the
recorded revision contains the full narrative and manual handoff.
""")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(destination.iterdir()) if p.is_file()}
    manifest = dict(copyright=COPYRIGHT, source_repository="dlyog/af-research-v2",
                    source_revision=revision,
                    captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    scope="additional observed campaign; historical paper evidence unchanged",
                    files_sha256=files)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(files)} hashed artifacts and {len(claims)} claim additions to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--evidence-prefix", required=True,
                        help="path relative to the paper repository, e.g. evidence/af_full30_20261004")
    args = parser.parse_args()
    export(args.destination, args.revision, args.evidence_prefix)
