# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Archive captured training source and local companions without executing them.

The CSV container is Apache-2.0; source payloads retain their recorded upstream
attribution and licenses. Run identities map to full hashes in source-audit.csv.
Training data, logs, credentials, databases and weights are not exported.
"""
from __future__ import annotations

import csv
import hashlib
import re
import sqlite3
from pathlib import Path

if __package__:
    from .build_report import COPYRIGHT, HERE, identify
else:
    from build_report import COPYRIGHT, HERE, identify

KEY = re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")


def collect(home: Path) -> dict[str, str]:
    result = {}
    for ws in sorted(home.glob("af-*")):
        path = ws / "af.db"
        if not identify(ws.name) or not path.is_file():
            continue
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
            rows = con.execute("SELECT DISTINCT r.source_sha,s.text,r.profile FROM runs r "
                               "LEFT JOIN sources s ON s.sha=r.source_sha "
                               "WHERE r.status != 'running'").fetchall()
        for short, text, profile in rows:
            if not short or text is None:
                raise ValueError(f"missing captured source in {ws.name}")
            sha = hashlib.sha256(text.encode()).hexdigest()
            if not sha.startswith(short):
                raise ValueError(f"captured source hash mismatch in {ws.name}")
            if KEY.search(text):
                raise ValueError(f"source contains a credential-like value in {ws.name}; export refused")
            result[sha] = text
            for name in ("model.py", "prepare.py", "LICENSE"):
                companion = ws / "profiles" / profile / name if profile else ws / name
                if companion.is_file():
                    payload = companion.read_text()
                    if KEY.search(payload):
                        raise ValueError(f"companion contains a credential-like value in {ws.name}; export refused")
                    result[hashlib.sha256(payload.encode()).hexdigest()] = payload
    return result


def write_archive(path: Path, sources: dict[str, str]) -> None:
    with path.open("w", newline="") as f:
        f.write(f"# {COPYRIGHT}\n")
        f.write("# Container license only; source payloads retain original attribution and licenses.\n")
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["source_sha256", "source_text"])
        writer.writerows(sorted(sources.items()))


def read_archive(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        # Skip only the two container comments. Source payloads are multiline CSV.
        first = f.readline()
        second = f.readline()
        if not first.startswith("# Copyright") or not second.startswith("# Container"):
            raise ValueError("missing source archive provenance header")
        result = {row["source_sha256"]: row["source_text"] for row in csv.DictReader(f)}
    if any(hashlib.sha256(text.encode()).hexdigest() != sha for sha, text in result.items()):
        raise ValueError("archived source payload hash mismatch")
    return result


if __name__ == "__main__":
    sources = collect(Path.home())
    path = HERE / "captured-sources.csv"
    write_archive(path, sources)
    if read_archive(path) != sources:
        raise ValueError("source archive round trip changed a payload")
    print(f"Archived and hash-verified {len(sources)} distinct source/license payloads as data.")
