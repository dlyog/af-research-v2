# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Archive finished pilot source as hashed CSV data; never export databases or weights."""
import hashlib
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from study.full30.archive_sources import KEY, read_archive, write_archive
from study.memory_transfer.report import write_csv


def main():
    sources, index = {}, []
    for ws in sorted((REPO / '.study-workspaces').glob('af-memory-*')):
        database = ws / 'af.db'
        if not database.exists():
            continue
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as db:
            rows = db.execute('SELECT r.name,r.status,r.source_sha,s.text,r.profile,r.session '
                              'FROM runs r JOIN sources s ON s.sha=r.source_sha '
                              "WHERE r.status != 'running' ORDER BY r.name").fetchall()
        for run, status, short, text, profile, session in rows:
            sha = hashlib.sha256(text.encode()).hexdigest()
            if not sha.startswith(short) or KEY.search(text):
                raise ValueError(f'{ws.name}/{run}: invalid hash or credential-like source; export refused')
            sources[sha] = text
            index.append({'workspace':ws.name,'run':run,'status':status,'source_sha256':sha,
                          'role':'imported original baseline' if session is None and run == 'r001'
                                 else 'recorded experiment', 'profile':profile})
            for name in ('prepare.py','LICENSE'):
                file = ws / 'profiles' / profile / name
                if file.exists():
                    payload = file.read_text()
                    if KEY.search(payload):
                        raise ValueError(f'credential-like companion in {ws.name}: export refused')
                    sources[hashlib.sha256(payload.encode()).hexdigest()] = payload
    output = Path(__file__).parent / 'captured-sources.csv'
    write_archive(output, sources)
    if read_archive(output) != sources:
        raise ValueError('source archive round-trip verification failed')
    write_csv(output.with_name('source-index.csv'), index)
    print(f'Archived {len(sources)} distinct source/license payloads; {len(index)} run identities.')


if __name__ == '__main__':
    main()
