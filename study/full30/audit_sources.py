# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Audit stored run scripts and current local profile assets without executing training.

This is a collection-time local audit, not an attestation of remote execution.
Run after collecting results: python3 study/full30/audit_sources.py
The CSV contains hashes and evaluation settings, never source text or data samples.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from pathlib import Path

if __package__:
    from .build_report import COPYRIGHT, HERE, identify
else:
    from build_report import COPYRIGHT, HERE, identify

REPO = HERE.parents[1]
FIELDS = ["workspace", "run", "status", "profile", "source_sha256", "source_hash_matches",
          "prepare_sha256", "prepare_matches_trusted", "tokenizer_sha256",
          "tokenizer_matches_profile", "evaluation_tokens", "model_sha256"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def audit(home: Path) -> tuple[list[dict], list[str]]:
    trusted = sha(REPO / "autonomousfrontier/templates/profiles/aws-baseline/prepare.py")
    rows, errors = [], []
    for ws in sorted(home.glob("af-*")):
        db = ws / "af.db"
        if not identify(ws.name) or not db.is_file():
            continue
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            runs = con.execute("SELECT r.name,r.status,r.profile,r.source_sha,s.text FROM runs r "
                               "LEFT JOIN sources s ON s.sha=r.source_sha ORDER BY r.name").fetchall()
        for run, status, profile, recorded, source in runs:
            pd = ws / "profiles" / profile if profile else ws
            manifest = pd / "profile.json"
            cfg = json.loads(manifest.read_text()) if manifest.is_file() else {}
            tokenizer = cfg.get("tokenizer", {})
            token_path = tokenizer.get("file", "tokenizers/tokenizer_8192.zip")
            token_hash = sha(pd / token_path) or sha(ws / token_path)
            expected = tokenizer.get("sha256", {}).get("file", "")
            prepare_hash = sha(pd / "prepare.py")
            source_hash = hashlib.sha256(source.encode()).hexdigest() if source is not None else ""
            source_matches = bool(recorded and source_hash.startswith(recorded))
            prepare_matches = bool(prepare_hash and prepare_hash == trusted)
            token_matches = bool(token_hash and expected and token_hash == expected)
            rows.append(dict(workspace=ws.name, run=run, status=status, profile=profile,
                             source_sha256=source_hash, source_hash_matches=source_matches,
                             prepare_sha256=prepare_hash, prepare_matches_trusted=prepare_matches,
                             tokenizer_sha256=token_hash, tokenizer_matches_profile=token_matches,
                             evaluation_tokens=cfg.get("evaluation", {}).get("tokens", ""),
                             model_sha256=sha(pd / "model.py")))
            if not source_matches:
                errors.append(f"{ws.name}/{run}: stored script does not match the recorded source hash")
            if not prepare_matches:
                errors.append(f"{ws.name}/{run}: current local evaluator differs from the trusted evaluator")
            if not token_matches:
                errors.append(f"{ws.name}/{run}: current local tokenizer missing or differs from the profile")
    return rows, errors


if __name__ == "__main__":
    rows, errors = audit(Path.home())
    with (HERE / "source-audit.csv").open("w", newline="") as f:
        f.write(f"# {COPYRIGHT}\n")
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Audited {len(rows)} run scripts and current local profile assets.")
    print("Profile hashes are collection-time observations; copied baselines are not new executions.")
    for error in errors:
        print(error)
    raise SystemExit(1 if errors else 0)
