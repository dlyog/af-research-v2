# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Build an offline human inspector of existing knowledge and SQL rows, read-only."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
ORIGINAL = REPO / 'knowledge/chip-history/original-experiments.db'  # the original Trainium history, byte-identical
WORKSPACES = (
    ('af-memory-trn2-v1', 'Trainium · memory'),
    ('af-memory-trn2-control-v1', 'Trainium · control'),
    ('af-memory-dgx-v1', 'DGX GB10 · memory'),
    ('af-memory-dgx-control-v1', 'DGX GB10 · control'),
)


def read_database(path):
    """Do not use framework connectors: inspection must not migrate or log reads."""
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro')


def workspace_snapshot(path, title):
    if not path.exists():
        return {'name': path.parent.name, 'title': title, 'available': False}
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(read_database(path)) as con:
        con.row_factory = sqlite3.Row
        lessons = [dict(r) for r in con.execute('SELECT rowid AS sql_rowid,* FROM lessons ORDER BY source,kind,rowid')]
        tables = []
        for name, kind, sql in con.execute("SELECT name,type,sql FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY name"):
            quoted = '"' + name.replace('"', '""') + '"'
            tables.append({'name': name, 'type': kind, 'definition': sql,
                           'rows': con.execute(f'SELECT COUNT(*) FROM {quoted}').fetchone()[0],
                           'columns': [dict(r) for r in con.execute(f'PRAGMA table_info({quoted})')]})
        imported_recipe_rows = {name: con.execute(f'SELECT COUNT(*) FROM {name} WHERE source=?',
                                                ('generalized-v1',)).fetchone()[0]
                                for name in ('recipe_settings', 'recipe_code')}
        runs = [dict(r) for r in con.execute('SELECT name,status,metric,source_sha FROM runs ORDER BY name')]
    after = hashlib.sha256(path.read_bytes()).hexdigest()
    if before != after:
        raise ValueError(f'{path}: changed during inspection; retry when no writer is active')
    return {'name': path.parent.name, 'title': title, 'path': str(path), 'available': True,
            'sha256': after, 'lessons': lessons, 'schema': tables, 'runs': runs,
            'imported_recipe_rows': imported_recipe_rows,
            'imported_rows': sum(r['source'] == 'generalized-v1' for r in lessons),
            'local_rows': sum(r['source'] == 'local' for r in lessons)}


def historical_snapshot(path):
    if not path.exists():
        return {'available': False, 'path': str(path), 'experiments': [], 'diagnostics': []}
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with closing(read_database(path)) as con:
        con.row_factory = sqlite3.Row
        experiments = [dict(r) for r in con.execute(
            'SELECT exp_id,run,family,project,run_date,val_bpb,training_secs,total_tokens_M FROM experiments ORDER BY exp_id')]
        diagnostics = [dict(r) for r in con.execute(
            'SELECT run,kind,metric,units,value,baseline_value,verdict FROM diagnostics ORDER BY run')]
        counts = {name: con.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0]
                  for name in ('experiments', 'short_runs', 'lineage', 'code_blocks', 'code_blocks_vs_parent', 'diagnostics')}
        projects = [dict(r) for r in con.execute('SELECT project,COUNT(*) AS runs FROM experiments GROUP BY project')]
    if before != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('original database changed during inspection; retry after its writer finishes')
    return {'available': True, 'path': str(path), 'sha256': before, 'counts': counts,
            'projects': projects, 'experiments': experiments, 'diagnostics': diagnostics}


def render(data, template):
    # JSON remains data even when a historical text includes an HTML/script delimiter.
    encoded = json.dumps(data, ensure_ascii=True).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    marker = '<!-- AF_INSPECTOR_DATA -->'
    if template.count(marker) != 1:
        raise ValueError('inspector template must have exactly one data slot')
    return template.replace(marker, '<script id="snapshot" type="application/json">' + encoded + '</script>')


def main():
    knowledge = json.loads((HERE / 'knowledge-v1.json').read_text())
    provenance = json.loads((HERE / 'SOURCE-PROVENANCE.json').read_text())
    workspaces = [workspace_snapshot(REPO / '.study-workspaces' / name / 'af.db', title)
                  for name, title in WORKSPACES]
    for ws in workspaces:
        if ws['available'] and '· memory' in ws['title']:
            imported = [r for r in ws['lessons'] if r['source'] == 'generalized-v1' and r['kind'] == 'lesson']
            if sorted(r['finding'] for r in imported) != sorted(r['text'] for r in knowledge['lessons']):
                raise ValueError(f'{ws["name"]}: imported lesson text differs from frozen knowledge')
    data = {'copyright': 'Copyright 2026 DLYog Lab Research Services LLC',
            'spdx_license_identifier': 'Apache-2.0',
            'generated_utc': datetime.now(timezone.utc).isoformat(), 'knowledge': knowledge,
            'provenance': provenance, 'workspaces': workspaces,
            'history': historical_snapshot(ORIGINAL)}
    output = REPO / 'study/memory_transfer/inspector.html'
    output.write_text(render(data, (HERE / 'inspector.template.html').read_text()))
    print(f'Created {output}: {len(knowledge["lessons"])} frozen lessons; {len(workspaces)} workspace snapshots. No database changed.')


if __name__ == '__main__':
    main()
