# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Information boundaries and provenance for the generalized-memory pilot."""
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from study.memory_transfer.build import build
from study.memory_transfer.run import collect, policy, REPO
from study.memory_transfer.report import summarize, add_standard_evaluation
from study.memory_transfer.evaluate import json_objects
from autonomousfrontier import db


class MemoryTransferTests(unittest.TestCase):
    def test_common_threshold_requires_matching_source_and_evaluation_counts(self):
        row = {'workspace':'candidate','full_run':'r004','source_sha':'candidate-sha','machine':'trn2',
               'condition':'memory','attempts':3,'remote_wall_known_seconds':70,
               'full_budget_verification':'within reported charge'}
        details = {'candidate': {'manifest': {'baseline_source':'baseline',
                   'threshold_relative_improvements':[.05]},
                   'result': {'baseline': {'source_sha':'baseline-sha'}}}}
        baseline = {'score':{'val_bpb':1.3,'num_tokens':2097200,'num_bytes':5000000},
                    'source_sha':'baseline-sha','evaluation_spec':{'batch_size':1},
                    'node':'aws-trn2','profile':'same-data'}
        candidate = {**baseline, 'score':{**baseline['score'],'val_bpb':1.2},'source_sha':'candidate-sha'}
        records = {'baseline/r001':baseline,'candidate/r004':candidate}
        thresholds = add_standard_evaluation([row], details, records)
        self.assertEqual(thresholds[0]['outcome'],'reached')
        candidate['score']['num_bytes'] += 1
        thresholds = add_standard_evaluation([row], details, records)
        self.assertEqual(thresholds[0]['outcome'],'unverified')
        candidate['score']['num_bytes'] -= 1
        candidate['source_sha'] = 'unrelated-checkpoint-source'
        thresholds = add_standard_evaluation([row], details, records)
        self.assertEqual(thresholds[0]['outcome'],'unverified')

    def test_common_evaluation_parser_retains_aggregate_counts_without_treating_warnings_as_scores(self):
        text = 'compiler warning {not json}\n{"verification":{"train_sha256":"abc"}}\n'
        text += '{"val_bpb":1.1,"num_tokens":2097200,"num_bytes":5000000,"total_nats":3812300}\n'
        objects = json_objects(text)
        scores = [r for r in objects if all(k in r for k in ('val_bpb','num_tokens','num_bytes','total_nats'))]
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0]['num_tokens'], 2097200)
        self.assertEqual(scores[0]['num_bytes'], 5000000)
        self.assertEqual(len([r for r in objects if 'verification' in r]), 1)

    def report_workspace(self, root, charge=1799):
        ws = Path(root)
        fixed = ws / 'prepare.py'
        fixed.write_text('# trusted evaluator\n')
        manifest = {'machine': 'trn2', 'condition': 'memory', 'baseline_source': 'unavailable',
                    'threshold_relative_improvements': [.05, .10, .15], 'prompt_sha256': 'prompt',
                    'instructions_sha256': 'instructions', 'knowledge_sha256': 'memory',
                    'agent_version': 'test-client', 'backend_model': None,
                    'fixed_assets': {'prepare.py': hashlib.sha256(fixed.read_bytes()).hexdigest()}}
        (ws / 'study-manifest.json').write_text(json.dumps(manifest))
        con = db.connect(ws / 'af.db')
        con.execute("INSERT INTO runs(name,status,metric) VALUES('r001','done',1.3)")
        for name, status, score, seconds, budget in [('r002','done',.8,10,180),
                                                   ('r003','failed',None,20,180),
                                                   ('r004','done',1.2,40,1800)]:
            con.execute('INSERT INTO runs(name,status,metric,seconds,session) VALUES(?,?,?,?,1)',
                        (name,status,score,seconds))
            con.execute('INSERT INTO params VALUES(?,?,?,?)', (name,'TIME_BUDGET',str(budget),budget))
        con.execute('INSERT INTO metrics VALUES(?,?,?)', ('r004','charged_seconds_est',charge))
        con.commit()
        con.close()
        (ws / 'session.jsonl').write_text(json.dumps({'type': 'turn.completed', 'usage':
            {'input_tokens': 200, 'cached_input_tokens': 100, 'output_tokens': 50}})+'\n')
        result = collect(ws)
        result['agent_wall_seconds'] = 80
        (ws / 'study-result.json').write_text(json.dumps(result))
        return ws

    def test_thresholds_ignore_short_scores_but_count_checks_and_failures(self):
        with tempfile.TemporaryDirectory() as root:
            row, thresholds, details = summarize(self.report_workspace(root))
            self.assertEqual(row['full_bpb'], 1.2)
            self.assertEqual(row['failed_attempts'], 1)
            self.assertEqual(row['agent_input_tokens'], 200)
            self.assertEqual(row['agent_cached_input_tokens'], 100)
            self.assertTrue(row['fixed_assets_match'])
            self.assertEqual(thresholds[0]['outcome'], 'reached')
            self.assertEqual(thresholds[0]['attempts_to_target'], 3)
            self.assertEqual(thresholds[0]['remote_wall_known_seconds'], 70)
            self.assertEqual(thresholds[1]['outcome'], 'not reached')
            self.assertEqual(thresholds[2]['outcome'], 'not reached')

    def test_reported_overrun_retains_score_and_does_not_count_threshold_hit(self):
        with tempfile.TemporaryDirectory() as root:
            row, thresholds, details = summarize(self.report_workspace(root, charge=1801))
            self.assertEqual(row['full_bpb'], 1.2)
            self.assertEqual(row['full_budget_verification'], 'exceeds reported charge')
            self.assertTrue(all(t['outcome'] == 'not reached' for t in thresholds))
            self.assertTrue(any('exceeds' in flag for flag in details['audit']['flags']))

    def test_extraction_excludes_structural_changes_and_winning_values(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'history.db'
            with sqlite3.connect(path) as con:
                con.executescript('''
                    CREATE TABLE experiments(run TEXT,run_date TEXT,val_bpb REAL,MATRIX_LR REAL);
                    CREATE TABLE lineage(exp_id INTEGER,run TEXT,parent_run TEXT,method TEXT);
                    CREATE TABLE code_blocks_vs_parent(run TEXT,struct_changed INTEGER);
                    CREATE TABLE diagnostics(run TEXT,run_date TEXT,kind TEXT,metric TEXT,
                                             units TEXT,value REAL,baseline_value REAL);
                ''')
                con.execute('INSERT INTO experiments VALUES (?,?,?,?)', ('parent', None, 1., .01))
                for i in range(4):
                    name = f'child{i}'
                    con.execute('INSERT INTO experiments VALUES (?,?,?,?)', (name, '2026-09-20', .9, .02))
                    con.execute('INSERT INTO lineage VALUES (?,?,?,?)', (i, name, 'parent', 'inferred'))
                con.execute('INSERT INTO code_blocks_vs_parent VALUES (?,?)', ('child3', 1))
                for name in ('oa01_loss_bwd_numerical_v2', 'oa01_loss_bwd_kernel_timing_v2',
                             'oa117_mlp_cproj_fusion_probe', 'oa120_muon_fp32_probe',
                             'oa268_sync_microbench', 'oa281_rs_ag_microbench'):
                    con.execute('INSERT INTO diagnostics VALUES (?,?,?,?,?,?,?)',
                                (name, '2026-09-20', 'kernel_timing', 'latency', 'ms', 1., 2.))
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = build(path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            self.assertEqual(result['source']['sha256'], before)
            lesson = result['lessons'][0]
            self.assertEqual(len(lesson['evidence']), 3)
            self.assertNotIn('child3', lesson['text'])
            self.assertEqual(lesson['confidence'], 'low')
            self.assertFalse({'recipe', 'path', 'settings', 'code'} & result.keys())
            self.assertNotIn('MATRIX_LR=0.02', json.dumps(result))
            self.assertEqual(result['source']['period'], ['2026-09-20', '2026-09-20'])

    def test_result_keeps_failed_attempts_and_marks_missing_usage_unknown(self):
        with tempfile.TemporaryDirectory() as root:
            ws = Path(root)
            con = db.connect(ws / 'af.db')
            con.execute("INSERT INTO runs(name,status,metric) VALUES('r001','done',1.3)")
            con.execute("INSERT INTO runs(name,status,seconds,session) VALUES('r002','failed',42,1)")
            con.commit()
            con.close()
            result = collect(ws)
            self.assertEqual(result['attempts'][0]['status'], 'failed')
            self.assertEqual(result['attempts'][0]['seconds'], 42)
            self.assertIsNone(result['usage_events'])
            (ws / 'session.jsonl').write_text(json.dumps({'type': 'turn.completed', 'usage':
                {'input_tokens': 100, 'cached_input_tokens': 50, 'output_tokens': 10}}) + '\n')
            result = collect(ws)
            self.assertEqual(result['usage_events'][0]['cached_input_tokens'], 50)

    @unittest.skipUnless(Path('/usr/bin/sandbox-exec').exists(), 'macOS Seatbelt test')
    def test_os_barrier_also_denies_siblings_created_after_policy(self):
        (REPO / '.study-logs').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=REPO / '.study-logs') as root:
            root = Path(root).resolve()
            ws = root / 'current'
            env = root / 'active-env'
            ws.mkdir()
            env.mkdir()
            (ws / 'goal.md').write_text('current task')
            (env / 'af.py').write_text('generic tools')
            profile = root / 'barrier.sb'
            profile.write_text(policy([], ws, env))
            future = root / 'future'
            future.mkdir()
            (future / 'result.json').write_text('future result')
            prefix = ['/usr/bin/sandbox-exec', '-f', str(profile), sys.executable, '-c']
            denied = subprocess.run([*prefix, 'from pathlib import Path; '
                f'Path({str(future / "result.json")!r}).read_text()'],
                cwd=ws, capture_output=True, text=True)
            if 'sandbox_apply: Operation not permitted' in denied.stderr:
                self.skipTest('outer execution sandbox prohibits nested Seatbelt')
            self.assertIn('PermissionError', denied.stderr)
            allowed = subprocess.run([*prefix, 'from pathlib import Path; '
                f'print(Path({str(ws / "goal.md")!r}).read_text(),Path({str(env / "af.py")!r}).read_text())'],
                cwd=ws, capture_output=True, text=True)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertIn('current task generic tools', allowed.stdout)

    @unittest.skipUnless(Path('/usr/bin/sandbox-exec').exists(), 'macOS Seatbelt test')
    def test_os_barrier_denies_archive_but_allows_current_workspace(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()
            archive = root / 'archive'
            archive.mkdir()
            secret = archive / 'train.py'
            secret.write_text('historical solution')
            current = root / 'goal.md'
            current.write_text('current task')
            profile = root / 'barrier.sb'
            profile.write_text(policy([archive]))
            command = ['/usr/bin/sandbox-exec', '-f', str(profile), sys.executable, '-c']
            denied = subprocess.run([*command, 'from pathlib import Path; '
                                      f'Path({str(secret)!r}).read_text()'], capture_output=True, text=True)
            if 'sandbox_apply: Operation not permitted' in denied.stderr:
                self.skipTest('outer execution sandbox prohibits nested Seatbelt; verify in authorized preflight')
            self.assertNotEqual(denied.returncode, 0)
            self.assertIn('PermissionError', denied.stderr)
            allowed = subprocess.run([*command, 'from pathlib import Path; '
                                       f'print(Path({str(current)!r}).read_text())'],
                                     capture_output=True, text=True)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertEqual(allowed.stdout.strip(), 'current task')


if __name__ == '__main__':
    unittest.main()
