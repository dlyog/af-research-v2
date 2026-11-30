# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Original experiment databases remain byte-identical when queried through af."""
import contextlib
import hashlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from autonomousfrontier.cli import cmd_sql


class HistoricalSQLTests(unittest.TestCase):
    def test_original_schema_is_readable_without_refresh_or_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'experiments.db'
            with sqlite3.connect(path) as con:
                con.execute('CREATE TABLE experiments(run TEXT, val_bpb REAL)')
                con.execute("INSERT INTO experiments VALUES ('old-run', 1.02)")
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            project = SimpleNamespace(root=root)
            args = SimpleNamespace(database='experiments.db', width=100,
                                   query=['SELECT run,val_bpb FROM experiments'])
            with mock.patch('autonomousfrontier.cli.Project.find', return_value=project), \
                    mock.patch('autonomousfrontier.cli.refresh') as refresh, \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                cmd_sql(args)
                refresh.assert_not_called()
                self.assertIn('old-run', output.getvalue())
                args.query = ['DELETE FROM experiments']
                with self.assertRaisesRegex(SystemExit, 'read-only'):
                    cmd_sql(args)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            with sqlite3.connect(path) as con:
                self.assertEqual(con.execute('SELECT COUNT(*) FROM experiments').fetchone()[0], 1)
                self.assertEqual(con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall(),
                                 [('experiments',)])
