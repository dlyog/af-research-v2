# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Preserved source bytes, inferred metrics and read-only SQL exploration."""
import hashlib
import importlib.util
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from autonomousfrontier.history import build, digest, readonly


def fixture(path):
    with closing(sqlite3.connect(path)) as con:
        con.executescript('''
            CREATE TABLE experiments(exp_id INTEGER PRIMARY KEY,run TEXT NOT NULL UNIQUE,
              family TEXT,project TEXT,DEPTH REAL,DEVICE_BATCH_SIZE REAL,MATRIX_LR REAL,
              val_bpb REAL NOT NULL,training_secs REAL,submission INTEGER,run_date TEXT);
            INSERT INTO experiments VALUES(1,'parent','model','claude',5,16,0.03,1.2,1798,NULL,'2026-09-15');
            INSERT INTO experiments VALUES(2,'child','model','claude',5,16,0.04,1.1,1799,NULL,'2026-09-16');
            CREATE TABLE lineage(exp_id INTEGER PRIMARY KEY,run TEXT,parent_run TEXT,parent_exp_id INTEGER);
            INSERT INTO lineage VALUES(2,'child','parent',1);
            CREATE TABLE code_blocks_vs_parent(exp_id INTEGER,run TEXT,block TEXT,code_changed INTEGER);
            INSERT INTO code_blocks_vs_parent VALUES(2,'child','optimizer',1);
            CREATE TABLE code_blocks(exp_id INTEGER,run TEXT,block TEXT,notes TEXT);
            INSERT INTO code_blocks VALUES(2,'child','optimizer','Preserve this annotation');
            CREATE TABLE short_runs(exp_id INTEGER,run TEXT,val_bpb REAL);
            INSERT INTO short_runs VALUES(3,'short',1.8);
            CREATE TABLE diagnostics(run TEXT,candidate TEXT,verdict TEXT);
            INSERT INTO diagnostics VALUES('check','child','passed');
        ''')


class ChipHistoryTests(unittest.TestCase):
    def test_preserves_all_evidence_and_source_bytes_without_target_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'source.db'; fixture(src)
            code = root/'old/experiments/child'; code.mkdir(parents=True)
            content = b'# original\r\nprint("source")\r\n'
            (code/'train.py').write_bytes(content)
            (code/'result.json').write_text(json.dumps({'train_py_md5':hashlib.md5(content).hexdigest()}))
            before = digest(src); out = root/'new/knowledge.db'
            result = build(src,out,root/'old')
            self.assertEqual(digest(src),before)
            self.assertEqual(digest(out.parent/'original-experiments.db'),before)
            self.assertEqual(result['master_experiments'],6)
            with closing(readonly(out)) as con:
                self.assertEqual(con.execute('SELECT COUNT(*) FROM experiments').fetchone()[0],6)
                self.assertEqual(con.execute('SELECT COUNT(*) FROM transfer_hypotheses WHERE val_bpb IS NOT NULL '
                                             'OR training_secs IS NOT NULL OR run_date IS NOT NULL').fetchone()[0],0)
                columns='exp_id,run,family,project,DEPTH,DEVICE_BATCH_SIZE,MATRIX_LR,val_bpb,training_secs,submission,run_date'
                self.assertEqual([tuple(r) for r in con.execute('SELECT '+columns+' FROM measured_experiments ORDER BY exp_id')],
                                 [tuple(r) for r in con.execute('SELECT * FROM neuron_source_experiments ORDER BY exp_id')])
                for table in ('lineage','code_blocks_vs_parent','code_blocks','short_runs','diagnostics'):
                    with closing(sqlite3.connect(src)) as original:
                        self.assertEqual([tuple(r) for r in con.execute('SELECT * FROM '+table)],original.execute('SELECT * FROM '+table).fetchall())
                self.assertEqual(con.execute('SELECT content FROM source_blobs').fetchone()[0],content)
                self.assertEqual(con.execute('SELECT source_status FROM experiment_sources WHERE source_exp_id=2').fetchone()[0],
                                 'matches_recorded_md5')
                record=con.execute("SELECT * FROM experiments WHERE chip='mlx' AND source_exp_id=2").fetchone()
                self.assertIn('MLX backend port',record['porting_notes'])
                self.assertIn('mx.eval',record['porting_notes'])
                self.assertIn('DEVICE_BATCH_SIZE',json.loads(record['retune_settings_json']))
                self.assertNotIn('DEVICE_BATCH_SIZE',json.loads(record['candidate_settings_json']))
                self.assertAlmostEqual(json.loads(record['evidence_json'])['parent']['delta'],-0.1)
            with self.assertRaises(ValueError):
                build(src,out)

    @unittest.skipUnless(importlib.util.find_spec('flask'), 'UI tests require optional Flask dependency')
    def test_sql_ui_rejects_mutations_and_preserves_database_hash(self):
        from autonomousfrontier.ui.history import create_app
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'source.db';fixture(src);out=root/'new/knowledge.db';build(src,out)
            before=digest(out);client=create_app(out).test_client()
            counts=client.get('/api/summary').get_json()['counts']
            self.assertEqual(sum(r['rows'] for r in counts),6)
            self.assertEqual(client.get('/api/experiments?chip=mlx').get_json()['total'],2)
            detail=client.get('/api/experiments/4').get_json()
            self.assertEqual(detail['record']['record_kind'],'inferred')
            self.assertEqual(detail['original']['val_bpb'],1.1)
            response=client.post('/api/sql',json={'query':'SELECT * FROM chip_comparison'})
            self.assertEqual(response.status_code,200);self.assertEqual(len(response.get_json()['rows']),2)
            for query in ('DELETE FROM experiments','UPDATE experiments SET val_bpb=1',
                          'CREATE TABLE bad(x)','PRAGMA query_only=OFF',"ATTACH DATABASE ':memory:' AS extra",
                          'SELECT 1; SELECT 2;',"SELECT load_extension('bad')"):
                self.assertEqual(client.post('/api/sql',json={'query':query}).status_code,400,query)
            self.assertEqual(client.post('/api/sql',json={'query':'PRAGMA table_info(experiments)'}).status_code,200)
            self.assertEqual(client.get('/api/source?path=../../source.db').status_code,404)
            self.assertEqual(client.get('/api/nodes').status_code,404)
            self.assertEqual(digest(out),before)
