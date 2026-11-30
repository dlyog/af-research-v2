# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Preserve historical evidence and add explicit, unmeasured chip-transfer hypotheses."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

DOCS = {
    'nki': 'https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html',
    'cuda_attention': 'https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html',
    'mlx_lazy': 'https://github.com/ml-explore/mlx/blob/main/docs/src/usage/lazy_evaluation.rst',
    'mlx_memory': 'https://github.com/ml-explore/mlx/blob/main/docs/src/usage/unified_memory.rst',
}
OUTCOMES = {'num_params_M', 'flops_per_token', 'num_steps', 'total_tokens_M',
            'training_secs', 'tokens_per_sec', 'val_bpb', 'run_date'}
METADATA = {'exp_id', 'run', 'family', 'project', 'baseline', 'submission', 'author', 'kind'}
RETUNE = {'DEVICE_BATCH_SIZE', 'SHORT_DEVICE_BATCH_SIZE', 'LONG_DEVICE_BATCH_SIZE',
          'TOKENIZER_THREADS', 'CHECKPOINT_RESERVE_SECONDS', 'LOSS_VOCAB_CHUNK', 'LOSS_ROW_CHUNK'}
EXTRA = {
    'chip': "TEXT NOT NULL CHECK(chip IN ('neuron','dgx','mlx'))",
    'source_exp_id': 'INTEGER NOT NULL REFERENCES neuron_source_experiments(exp_id)',
    'source_chip': "TEXT NOT NULL DEFAULT 'neuron'",
    'record_kind': "TEXT NOT NULL CHECK(record_kind IN ('observed','inferred'))",
    'source_val_bpb': 'REAL NOT NULL',
    'transfer_status': 'TEXT NOT NULL',
    'generalization': 'TEXT NOT NULL',
    'porting_notes': 'TEXT NOT NULL',
    'validation_needed': 'TEXT NOT NULL',
    'candidate_settings_json': 'TEXT NOT NULL',
    'retune_settings_json': 'TEXT NOT NULL',
    'evidence_json': 'TEXT NOT NULL',
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readonly(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA query_only=ON')
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

    def authorize(action, arg1, arg2, database, trigger):
        if action in allowed or (action == sqlite3.SQLITE_PRAGMA and arg1 in
                                ('table_info', 'index_list', 'index_info', 'integrity_check', 'database_list')):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    con.set_authorizer(authorize)
    return con


def transfer(row: dict, chip: str, parent: dict | None, changes: list[dict]) -> dict:
    """Deterministic conditional proposals, without inventing target results or tuned values."""
    settings = {k: v for k, v in row.items() if k not in OUTCOMES | METADATA and v is not None}
    retune = {k: v for k, v in settings.items() if k in RETUNE or k.startswith('OPT_OWNERS_')}
    candidate = {k: v for k, v in settings.items() if k not in retune}
    shape = ', '.join(f'{k}={row[k]:g}' for k in ('DEPTH', 'ASPECT_RATIO', 'MLP_DIM', 'HEAD_DIM', 'SEQ_LEN')
                      if row.get(k) is not None) or 'shape not recorded'
    optimizer = ', '.join(f'{k}={row[k]:g}' for k in
                          ('MATRIX_LR', 'EMBEDDING_LR', 'WEIGHT_DECAY', 'MUON_NS_STEPS', 'MUON_BETA2')
                          if row.get(k) is not None) or 'optimizer settings incomplete'
    evidence = {'source_table': 'neuron_source_experiments', 'source_exp_id': row['exp_id'],
                'run': row['run'], 'source_val_bpb': row['val_bpb'], 'parent': None,
                'changed_blocks': [c['block'] for c in changes if c.get('code_changed')],
                'documentation': DOCS}
    comparison = 'No scored parent is linked; this row alone does not establish an effect.'
    if parent is not None:
        differing = [k for k, v in settings.items() if parent.get(k) != v]
        delta = row['val_bpb'] - parent['val_bpb']
        evidence['parent'] = {'exp_id': parent['exp_id'], 'run': parent['run'],
                              'val_bpb': parent['val_bpb'], 'delta': delta, 'settings_changed': differing}
        comparison = (f"Against inferred parent {parent['run']}, the Neuron BPB delta is {delta:+.6f}; "
                      f'{len(differing)} recorded settings and {len(evidence["changed_blocks"])} code blocks differ. '
                      'This is historical association, not a controlled causal effect.')
    if chip == 'dgx':
        porting = ('DGX proposal: implement the same mathematics in PyTorch CUDA. Replace Neuron/XLA/NKI '
                   'runtime and kernels; consider PyTorch SDPA where its masking, scaling and dropout match. '
                   'Rebuild distributed reduction and optimizer ownership for the actual GPU/rank count. '
                   'Profile memory, microbatch and fused kernels; Neuron throughput and tiling do not transfer.')
        validation = ('Compare forward loss and gradients with the archived Neuron source, check causality '
                      'and fixed tokenizer/evaluation, then measure DGX memory, throughput and val_bpb. '
                      'No DGX score is predicted.')
    elif chip == 'mlx':
        porting = ('MLX proposal: reimplement the model, loss and optimizer in mlx.core/mlx.nn; this is an '
                   'MLX backend port, not a PyTorch MPS switch. Replace NKI, torch custom autograd and '
                   'distributed owner maps. Use MLX autodiff and explicit mx.eval for lazy execution. '
                   'Retune microbatch for the particular Mac\'s shared memory; preserve effective batch via '
                   'accumulation when feasible. Do not infer fit or speed from Neuron results.')
        validation = ('Check MLX forward/gradient parity, attention mask and softcap loss, optimizer state '
                      'updates and lazy evaluation timing. Preserve tokenizer and BPB definition. Measure '
                      'memory, throughput and val_bpb on the specific Apple silicon device. No MLX score is predicted.')
    else:
        porting = 'Original Neuron/TRN2 evidence. Historical values and code annotations are preserved.'
        validation = 'Historical source record; no new validation or training was performed by this import.'
    feature_notes = []
    if row.get('BIGRAM_DIM') or row.get('BIGRAM_VOCAB_SIZE'):
        feature_notes.append('Keep recorded hash/bigram semantics; budget lookup-table memory and validate index collisions.')
    if row.get('LOGIT_SOFTCAP'):
        feature_notes.append(f"Preserve softcap={row['LOGIT_SOFTCAP']:g} and ignore-index semantics; validate loss gradients.")
    if row.get('USE_SMEAR'):
        feature_notes.append('Preserve the recorded smear/mixing behavior when porting.')
    if row.get('USE_VALUE_RESIDUAL'):
        feature_notes.append('Preserve recorded value-residual connections and initialization.')
    summary = (f"{row['run']} ({row.get('family') or row.get('project')}): source Neuron BPB {row['val_bpb']:.6f}. "
               f'Architecture: {shape}. Optimizer starting hypothesis: {optimizer}. {comparison} '
               + ' '.join(feature_notes))
    return {'chip': chip, 'source_exp_id': row['exp_id'], 'source_chip': 'neuron',
            'record_kind': 'observed' if chip == 'neuron' else 'inferred', 'source_val_bpb': row['val_bpb'],
            'transfer_status': 'historical_record' if chip == 'neuron' else 'hypothesis_unvalidated',
            'generalization': summary, 'porting_notes': porting, 'validation_needed': validation,
            'candidate_settings_json': json.dumps(candidate, sort_keys=True),
            'retune_settings_json': json.dumps(retune, sort_keys=True),
            'evidence_json': json.dumps(evidence, sort_keys=True)}


def archive_code(con: sqlite3.Connection, root: Path | None, rows: list[dict]) -> dict:
    con.executescript('''
        CREATE TABLE source_blobs(sha256 TEXT PRIMARY KEY, content BLOB NOT NULL, bytes INTEGER NOT NULL);
        CREATE TABLE source_files(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL REFERENCES source_blobs(sha256));
        CREATE TABLE experiment_sources(source_exp_id INTEGER PRIMARY KEY, path TEXT, source_status TEXT NOT NULL,
                                        result_md5 TEXT, actual_md5 TEXT, detail TEXT NOT NULL);
        CREATE VIEW source_code AS SELECT f.path,f.sha256,b.bytes,CAST(b.content AS TEXT) AS code
            FROM source_files f JOIN source_blobs b USING(sha256);
    ''')
    if root is not None:
        for folder in ('experiments', 'submissions'):
            for path in sorted((root / folder).rglob('*.py')):
                if path.is_symlink() or not path.is_file():
                    continue
                content = path.read_bytes()
                sha = hashlib.sha256(content).hexdigest()
                con.execute('INSERT OR IGNORE INTO source_blobs VALUES(?,?,?)', (sha, content, len(content)))
                con.execute('INSERT INTO source_files VALUES(?,?)', (str(path.relative_to(root)), sha))
    for row in rows:
        relative = f"experiments/{row['run']}/train.py"
        match = con.execute('SELECT sha256 FROM source_files WHERE path=?', (relative,)).fetchone()
        if not match and row.get('submission') is not None:
            fallback = f"submissions/{row['submission']}/train.py"
            if con.execute('SELECT 1 FROM source_files WHERE path=?', (fallback,)).fetchone():
                relative = fallback
                match = True
        status, expected, actual = 'missing', None, None
        detail = 'No local source matched. Original code annotations, if present, remain available.'
        if match:
            data = con.execute('SELECT b.content FROM source_files f JOIN source_blobs b USING(sha256) '
                               'WHERE f.path=?', (relative,)).fetchone()[0]
            actual = hashlib.md5(data).hexdigest()
            status = 'local_snapshot'
            detail = 'Archived local Python snapshot; no recorded checksum proves it was the trained source.'
            result = root / Path(relative).parent / 'result.json'
            if result.is_file():
                try:
                    expected = json.loads(result.read_text()).get('train_py_md5')
                except (ValueError, UnicodeError):
                    pass
                if expected:
                    status = 'matches_recorded_md5' if actual == expected else 'checksum_mismatch'
                    detail = ('Snapshot matches the local result.json checksum; this is source provenance, '
                              'not a fresh result verification.' if actual == expected else
                              'Snapshot differs from result.json checksum; do not treat it as the exact trained source.')
        con.execute('INSERT INTO experiment_sources VALUES(?,?,?,?,?,?)',
                    (row['exp_id'], relative if match else None, status, expected, actual, detail))
    return {'files': con.execute('SELECT COUNT(*) FROM source_files').fetchone()[0],
            'distinct_blobs': con.execute('SELECT COUNT(*) FROM source_blobs').fetchone()[0],
            'source_coverage': dict(con.execute('SELECT source_status,COUNT(*) FROM experiment_sources '
                                               'GROUP BY source_status').fetchall())}


def build(source: Path, output: Path, code_root: Path | None = None) -> dict:
    """Build a new curated artifact; never overwrite or mutate historical input."""
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise ValueError(f'{output} exists; use a new output or explicitly remove your generated artifact')
    before = digest(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = output.parent / 'original-experiments.db'
    if not original.exists():
        # A raw, byte-identical backup; do not copy a live WAL-backed database.
        if Path(str(source) + '-wal').exists():
            raise ValueError('source has a WAL: freeze it before importing')
        shutil.copyfile(source, original)
    if digest(original) != before:
        raise ValueError('original backup differs from requested source')
    try:
        with closing(readonly(source)) as src, closing(sqlite3.connect(output)) as con:
            if src.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('source integrity check failed')
            src.backup(con)
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute('SELECT * FROM experiments ORDER BY exp_id')]
            columns = list(con.execute('PRAGMA table_info(experiments)'))
            parents = {r['run']: r['parent_run'] for r in con.execute('SELECT * FROM lineage')}
            by_run = {r['run']: r for r in rows}
            changes = {}
            for r in con.execute('SELECT * FROM code_blocks_vs_parent'):
                changes.setdefault(r['run'], []).append(dict(r))
            con.execute('ALTER TABLE experiments RENAME TO neuron_source_experiments')
            definitions = []
            for c in columns:
                name, kind = c['name'], c['type']
                spec = f'"{name}" {kind}'
                if c['pk']:
                    spec += ' PRIMARY KEY'
                elif c['notnull'] and name != 'val_bpb':
                    spec += ' NOT NULL'
                if c['dflt_value'] is not None:
                    spec += ' DEFAULT ' + c['dflt_value']
                definitions.append(spec)
            definitions += [f'{name} {kind}' for name, kind in EXTRA.items()]
            definitions += ['UNIQUE(run,chip)', 'UNIQUE(source_exp_id,chip)',
                            "CHECK((record_kind='observed' AND val_bpb IS NOT NULL) OR "
                            "(record_kind='inferred' AND chip IN ('dgx','mlx') AND val_bpb IS NULL))"]
            con.execute('CREATE TABLE experiments(' + ','.join(definitions) + ')')
            last_id = max((r['exp_id'] for r in rows), default=0)
            for chip in ('neuron', 'dgx', 'mlx'):
                for i, row in enumerate(rows):
                    item = dict(row)
                    item.update(transfer(row, chip, by_run.get(parents.get(row['run'])), changes.get(row['run'], [])))
                    if chip != 'neuron':
                        item['exp_id'] = last_id + i + 1 + (len(rows) if chip == 'mlx' else 0)
                        for key in OUTCOMES:
                            if key in item:
                                item[key] = None
                    names = list(item)
                    con.execute('INSERT INTO experiments(' + ','.join('"'+k+'"' for k in names) + ') VALUES(' +
                                ','.join('?' for _ in names) + ')', [item[k] for k in names])
            code = archive_code(con, code_root.resolve() if code_root else None, rows)
            con.executescript('''
                CREATE INDEX experiments_chip ON experiments(chip,record_kind);
                CREATE VIEW measured_experiments AS SELECT * FROM experiments WHERE record_kind='observed';
                CREATE VIEW transfer_hypotheses AS SELECT * FROM experiments WHERE record_kind='inferred';
                CREATE VIEW chip_comparison AS
                  SELECT n.exp_id AS source_exp_id,n.run,n.family,n.val_bpb AS neuron_val_bpb,
                         d.exp_id AS dgx_exp_id,d.val_bpb AS dgx_val_bpb,m.exp_id AS mlx_exp_id,m.val_bpb AS mlx_val_bpb
                  FROM experiments n JOIN experiments d ON d.source_exp_id=n.source_exp_id AND d.chip='dgx'
                  JOIN experiments m ON m.source_exp_id=n.source_exp_id AND m.chip='mlx' WHERE n.chip='neuron';
                CREATE TABLE history_provenance(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            ''')
            provenance = {'copyright': 'Copyright 2026 DLYog Lab Research Services LLC',
                          'license': 'SPDX-License-Identifier: Apache-2.0', 'builder_version': 1,
                          'source_sha256': before, 'source_path': str(source),
                          'source_experiments': len(rows), 'master_experiments': 3 * len(rows),
                          'chips': ['neuron', 'dgx', 'mlx'], 'code': code, 'documentation': DOCS,
                          'method': 'Deterministic per-row transfer hypotheses from original settings, parent '
                                    'comparisons and code annotations. No agent tokens or training. '
                                    'Target performance is unknown. Original tables are retained, with the '
                                    'original experiments table renamed neuron_source_experiments.'}
            con.executemany('INSERT INTO history_provenance VALUES(?,?)',
                            [(k, json.dumps(v)) for k, v in provenance.items()])
            # Confirm original columns/values survived for every Neuron row.
            names = ','.join('"'+c['name']+'"' for c in columns)
            assert [tuple(r) for r in con.execute(f'SELECT {names} FROM experiments WHERE chip=\'neuron\' ORDER BY exp_id')] == [tuple(row[c['name']] for c in columns) for row in rows]
            con.commit()
            if con.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('output integrity check failed')
            con.execute('VACUUM')
        assert digest(source) == before == digest(original), 'historical input changed during build'
        provenance['database_sha256'] = digest(output)
        (output.parent / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        return provenance
    except BaseException:
        output.unlink(missing_ok=True)
        raise
