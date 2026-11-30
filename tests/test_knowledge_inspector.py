# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Human inspection preserves measured databases and renders historical text safely."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from autonomousfrontier import db
from autonomousfrontier.cli import load_table
from study.memory_transfer.view import read_database, render, workspace_snapshot


class KnowledgeInspectorTests(unittest.TestCase):
    def test_snapshot_separates_imported_memory_from_local_findings_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'af.db'
            con = db.connect(path)
            load_table(con, 'generalized-v1', {
                'context': 'Observed on Trainium; test relevance elsewhere.',
                'source': {'platform': 'neuron', 'hardware': ['Trainium2']},
                'lessons': [{'text': 'Measure useful tokens.', 'confidence': 'low', 'status': 'observed'}]})
            con.execute("INSERT INTO lessons(source,kind,finding) VALUES('local','setting','One pilot comparison')")
            con.execute("INSERT INTO runs(name,status,metric) VALUES('r001','done',1.3)")
            con.commit()
            con.close()
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = workspace_snapshot(path, 'example memory')
            self.assertEqual(result['imported_rows'], 2)
            self.assertEqual(result['local_rows'], 1)
            lesson = next(r for r in result['lessons'] if r['kind'] == 'lesson')
            self.assertEqual(lesson['finding'], 'Measure useful tokens.')
            self.assertIsNone(lesson['n'])
            self.assertEqual(result['imported_recipe_rows'], {'recipe_settings': 0, 'recipe_code': 0})
            self.assertEqual(result['runs'][0]['metric'], 1.3)
            with closing(read_database(path)) as readonly:
                with self.assertRaises(sqlite3.OperationalError):
                    readonly.execute('DELETE FROM lessons')
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_embedded_historical_text_cannot_terminate_the_json_script(self):
        value = {'finding': '</script><script>alert("history")</script>&'}
        html = render(value, '<html><!-- AF_INSPECTOR_DATA --></html>')
        body = html.split('type="application/json">', 1)[1].split('</script>', 1)[0]
        self.assertNotIn('<script>', body)
        self.assertEqual(json.loads(body), value)
        with self.assertRaises(ValueError):
            render(value, 'missing data slot')
