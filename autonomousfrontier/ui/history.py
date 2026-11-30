# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Local, read-only browser for the curated chip history; no node or training endpoints."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from autonomousfrontier.history import readonly

STATIC = Path(__file__).parent / 'static'


def read_query(path: Path, query: str, limit: int = 2000) -> dict:
    if not query.strip():
        raise ValueError('Enter a SELECT query.')
    if len(query) > 100_000:
        raise ValueError('Query is too long.')
    start = time.monotonic()
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}

    def authorize(action, arg1, arg2, database, trigger):
        if action in allowed:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA and arg1 in ('table_info', 'index_list', 'index_info'):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    with closing(readonly(path)) as con:
        con.set_authorizer(authorize)
        con.set_progress_handler(lambda: int(time.monotonic() - start > 3), 10000)
        cur = con.execute(query)
        columns = [x[0] for x in cur.description or []]
        data = [list(r) for r in cur.fetchmany(limit + 1)]
        for row in data:
            for i, value in enumerate(row):
                if isinstance(value, bytes):
                    row[i] = value.decode('utf-8', errors='replace')
    return {'columns': columns, 'rows': data[:limit], 'truncated': len(data) > limit,
            'limit': limit, 'ms': round((time.monotonic() - start) * 1000, 1)}


def create_app(database: Path) -> Flask:
    database = database.resolve()
    if not database.is_file():
        raise ValueError(f'No curated database at {database}')
    app = Flask(__name__, static_folder=None)
    app.config['MAX_CONTENT_LENGTH'] = 150_000

    @app.get('/')
    def page():
        return send_from_directory(STATIC, 'history.html')

    @app.get('/static/<path:name>')
    def static(name):
        if name not in ('history.js', 'history.css', 'app.css'):
            return jsonify(error='Not found'), 404
        return send_from_directory(STATIC, name)

    @app.get('/api/summary')
    def summary():
        with closing(readonly(database)) as con:
            counts = [dict(r) for r in con.execute('SELECT chip,record_kind,COUNT(*) AS rows,'
                                                  'COUNT(val_bpb) AS scored FROM experiments GROUP BY chip,record_kind')]
            objects = []
            for row in con.execute("SELECT name,type FROM sqlite_master WHERE type IN ('table','view') "
                                   "AND name NOT LIKE 'sqlite_%' ORDER BY type,name"):
                obj = dict(row)
                obj['columns'] = [dict(c) for c in con.execute('PRAGMA table_info("'+row['name']+'")')]
                obj['rows'] = con.execute('SELECT COUNT(*) FROM "'+row['name']+'"').fetchone()[0]
                objects.append(obj)
            provenance = {r['key']: json.loads(r['value']) for r in con.execute('SELECT * FROM history_provenance')}
        return jsonify(database=str(database), counts=counts, objects=objects, provenance=provenance)

    @app.post('/api/sql')
    def sql():
        # JSON requests from this page; no mutation, command execution or node access.
        if request.mimetype != 'application/json':
            return jsonify(error='Send application/json'), 415
        body = request.get_json(silent=True) or {}
        try:
            query = body.get('query', '')
            if not isinstance(query, str):
                raise ValueError('Query must be text.')
            return jsonify(read_query(database, query))
        except (sqlite3.Error, ValueError) as exc:
            return jsonify(error=str(exc)), 400

    @app.get('/api/experiments')
    def experiments():
        chip, kind, term = (request.args.get(k, '') for k in ('chip', 'kind', 'q'))
        try:
            page = max(0, int(request.args.get('page', 0)))
        except ValueError:
            return jsonify(error='Invalid page'), 400
        clauses, args = [], []
        for name, value in (('chip', chip), ('record_kind', kind)):
            if value:
                clauses.append(name + '=?')
                args.append(value)
        if term:
            clauses.append('(run LIKE ? OR family LIKE ? OR generalization LIKE ?)')
            args += ['%'+term+'%'] * 3
        where = ' WHERE ' + ' AND '.join(clauses) if clauses else ''
        with closing(readonly(database)) as con:
            total = con.execute('SELECT COUNT(*) FROM experiments' + where, args).fetchone()[0]
            data = [dict(r) for r in con.execute('SELECT exp_id,source_exp_id,run,family,chip,record_kind,val_bpb,'
                                                'source_val_bpb,transfer_status FROM experiments' + where +
                                                ' ORDER BY source_exp_id,chip LIMIT 100 OFFSET ?', [*args, page*100])]
        return jsonify(rows=data, total=total, page=page)

    @app.get('/api/experiments/<int:exp_id>')
    def detail(exp_id):
        with closing(readonly(database)) as con:
            record = con.execute('SELECT * FROM experiments WHERE exp_id=?', (exp_id,)).fetchone()
            if record is None:
                return jsonify(error='Unknown experiment'), 404
            source_id = record['source_exp_id']
            original = dict(con.execute('SELECT * FROM neuron_source_experiments WHERE exp_id=?', (source_id,)).fetchone())
            related = {name: [dict(r) for r in con.execute(f'SELECT * FROM {name} WHERE exp_id=?', (source_id,))]
                       for name in ('lineage', 'code_blocks', 'code_blocks_vs_parent')}
            related['diagnostics'] = [dict(r) for r in con.execute('SELECT * FROM diagnostics WHERE candidate=?',
                                                                  (original['run'],))]
            source = dict(con.execute('SELECT * FROM experiment_sources WHERE source_exp_id=?', (source_id,)).fetchone())
            siblings = []
            if source['path']:
                folder = str(Path(source['path']).parent) + '/'
                siblings = [dict(r) for r in con.execute('SELECT path,sha256 FROM source_files WHERE path LIKE ? '
                                                        'ORDER BY path', (folder + '%',))]
        return jsonify(record=dict(record), original=original, related=related, source=source, files=siblings)

    @app.get('/api/files')
    def files():
        term = request.args.get('q', '')
        with closing(readonly(database)) as con:
            data = [dict(r) for r in con.execute('SELECT f.path,f.sha256,b.bytes FROM source_files f '
                                                'JOIN source_blobs b USING(sha256) WHERE f.path LIKE ? '
                                                'ORDER BY f.path LIMIT 200', ('%'+term+'%',))]
            count = con.execute('SELECT COUNT(*) FROM source_files WHERE path LIKE ?', ('%'+term+'%',)).fetchone()[0]
        return jsonify(rows=data, total=count)

    @app.get('/api/source')
    def source():
        path = request.args.get('path', '')
        with closing(readonly(database)) as con:
            row = con.execute('SELECT b.content FROM source_files f JOIN source_blobs b USING(sha256) WHERE f.path=?',
                              (path,)).fetchone()
        if row is None:
            return jsonify(error='Source file is not in the archive'), 404
        return row[0], 200, {'Content-Type': 'text/plain; charset=utf-8', 'X-Content-Type-Options': 'nosniff'}

    @app.get('/download/database')
    def download_database():
        return send_file(database, as_attachment=True, download_name='knowledge.db')

    @app.get('/download/original')
    def download_original():
        return send_file(database.parent / 'original-experiments.db', as_attachment=True)

    return app


def serve(database: Path, port: int = 8781):
    from waitress import serve as waitress_serve
    app = create_app(database)
    print(f'Chip history explorer: http://127.0.0.1:{port}', flush=True)
    waitress_serve(app, host='127.0.0.1', port=port, threads=4, ident='af-history')
