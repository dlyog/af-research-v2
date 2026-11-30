# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Matched development pilot: independent fresh agents, with generalized memory or without."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from study.session import agent_options, require_installed, session_env

HEADER = '<!-- Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0 -->\n'
RULES = HEADER + '''
Optimize the supplied baseline using only this workspace and its configured node.
Use af for all experiments. Never edit af.db directly. Read af feedback active,
af q recent, and af knowledge table --all --json; an empty table is a valid condition.
Generalized observations, if supplied, are conditional hypotheses, not a recipe.
Implement your own changes to model, optimizer, schedule or training data loader.
Keep prepare.py, tokenizer, dataset, profile.json and evaluation unchanged.
Do not retrieve code-of, recipes or references, raw historical databases, old runs,
other workspaces, external websites, agent history or memories. No ad hoc SSH,
cloud changes, new resources, direct torchrun or external uploads. Only configured af
commands may access the execution node. Training code must not inspect remote
history, other workspaces, credentials or unrelated files.
Use up to TWO 180-second checks, then ONE 1800-second full run. Failed attempts
count toward the THREE-attempt total. No additional attempts, seed reruns or
baseline reruns. Do not change the run-budget or deadline environment.
Run af run in the foreground with a 60-minute tool timeout. If the tool yields,
resume that command with waits of about 60 seconds. Record a hypothesis and af note
for each attempt. Stop after the full run or exhausting attempts; summarize actual
scores, failures and lessons, with no claim of statistical significance.
'''


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy(denied, workspace=None, environment=None):
    result = '(version 1)\n(allow default)\n' + ''.join(
        f'(deny file-read-data (subpath {json.dumps(str(p.resolve()))}))\n' for p in denied)
    if workspace is not None:
        exceptions = [workspace.resolve()]
        if environment is not None:
            exceptions.append(environment.resolve())
        result += '(deny file-read-data (require-all (subpath ' + json.dumps(str(REPO)) + ') '
        result += ' '.join('(require-not (subpath ' + json.dumps(str(p)) + '))' for p in exceptions)
        result += '))\n'
    return result


def barrier_paths(ws, af_bin):
    home = Path.home()
    imported = subprocess.check_output([str(af_bin / 'python'), '-c',
        'import autonomousfrontier; print(autonomousfrontier.__path__[0])'],
        cwd=af_bin, text=True).strip()
    # Local experimental state stays in this repo; deny every source/evidence subtree
    # while leaving this search's dedicated workspace readable.
    denied = [p for p in REPO.iterdir() if p != ws.parent]
    denied += [p for p in ws.parent.iterdir() if p != ws and p != af_bin.parent]
    denied += [home / 'Documents/Tranium-Hackathon/calude/trainium-frontier-claude',
              home / 'Documents/github/trainium-frontier-original',
              home / 'Documents/github/AutonomousFrontier', Path(imported) / 'knowledge',
              home / '.claude', home / '.codex/sessions', home / '.codex/archived_sessions',
              home / '.codex/memories', home / '.codex/history.jsonl']
    denied += [p for p in home.glob('af-*') if p != ws and p != af_bin.parent]
    return denied


def collect(ws):
    with sqlite3.connect(f'file:{ws / "af.db"}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        baseline = dict(db.execute("SELECT name,metric,source_sha FROM runs WHERE name='r001'").fetchone())
        runs = [dict(r) for r in db.execute('SELECT name,status,metric,seconds,started_at,finished_at,source_sha '
                                           'FROM runs WHERE session IS NOT NULL ORDER BY started_at,name')]
        for r in runs:
            r['metrics'] = dict(db.execute('SELECT key,value FROM metrics WHERE run=?', (r['name'],)))
            r['time_budget'] = db.execute("SELECT num FROM params WHERE run=? AND key='TIME_BUDGET'",
                                         (r['name'],)).fetchone()
            r['time_budget'] = r['time_budget'][0] if r['time_budget'] else None
    usage = []
    raw = ws / 'session.jsonl'
    if raw.exists():
        for line in raw.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('type') == 'turn.completed' and 'usage' in event:
                usage.append(event['usage'])
    # Missing final usage is unknown, never silently zero.
    return {'baseline': baseline, 'attempts': runs, 'usage_events': usage or None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('machine', choices=['trn2', 'dgx'])
    ap.add_argument('--condition', required=True, choices=['memory', 'control'])
    ap.add_argument('--ws', required=True, type=Path)
    ap.add_argument('--baseline-from', required=True, type=Path)
    ap.add_argument('--profile', default='aws-baseline')
    ap.add_argument('--profile-from', type=Path)
    ap.add_argument('--data', default='ClimbMix')
    ap.add_argument('--knowledge', type=Path, default=Path(__file__).with_name('knowledge-v1.json'))
    ap.add_argument('--prepare-only', action='store_true')
    ap.add_argument('--launch-prepared', action='store_true')
    a = ap.parse_args()
    ws = a.ws.expanduser().resolve()
    if ws.parent != REPO / '.study-workspaces':
        ap.error('local study workspaces must be direct children of this repo/.study-workspaces')
    af_bin = Path(os.environ.get('AF_BIN_DIR', str(Path.home() / 'af-r8-env/bin'))).expanduser().resolve()
    require_installed(REPO, af_bin)
    env = session_env(af_bin)
    node = 'aws-trn2' if a.machine == 'trn2' else 'dgx-gb10'
    if not a.launch_prepared:
        prepare = [sys.executable, str(REPO / 'study/full30/run.py'), a.machine, '--agent', 'codex',
                        '--control', '--prepare-only', '--ws', str(ws), '--baseline-from',
                        str(a.baseline_from.expanduser()), '--profile', a.profile]
        if a.profile_from:
            prepare += ['--profile-from', str(a.profile_from.expanduser()), '--data', a.data]
        subprocess.run(prepare, env=env, check=True)
        (ws / 'AGENTS.md').write_text(RULES)
        (ws / 'goal.md').write_text(HEADER + f'Lower public_val_bpb on {node} using profiles/{a.profile}/train.py.\n'
                                  'The scored original baseline is r001. Read AGENTS.md and follow the matched '
                                  'search protocol. Aim for the strongest full-run score within its budget.\n')
        if a.condition == 'memory':
            data = json.loads(a.knowledge.read_text())
            if any(data.get(key) for key in ('recipe', 'path', 'settings', 'code')):
                raise ValueError('generalized memory must not contain code or a recipe')
            dest = ws / 'knowledge/generalized-v1/table.json'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(a.knowledge.read_text())
            subprocess.run([str(af_bin / 'af'), 'knowledge', 'import', 'generalized-v1'],
                           cwd=ws, env=env, check=True)
        denied = barrier_paths(ws, af_bin)
        (ws / 'study-sandbox.sb').write_text(policy(denied, ws, af_bin.parent))
        profile = ws / 'profiles' / a.profile
        assets = {str(p.relative_to(ws)): digest(p) for p in profile.rglob('*')
                  if p.is_file() and (p.name in ('prepare.py', 'profile.json') or p.suffix == '.zip')}
        manifest = {'copyright': 'Copyright 2026 DLYog Lab Research Services LLC',
                    'spdx_license_identifier': 'Apache-2.0',
                    'version': 1, 'phase': 'development pilot', 'machine': a.machine,
                    'condition': a.condition, 'workspace': ws.name, 'node': node,
                    'profile': a.profile, 'data': a.data, 'fixed_assets': assets,
                    'baseline_source': a.baseline_from.name, 'prompt_sha256': digest(ws / 'goal.md'),
                    'instructions_sha256': digest(ws / 'AGENTS.md'),
                    'knowledge_sha256': digest(a.knowledge) if a.condition == 'memory' else None,
                    'attempt_limit': 3, 'full_limit': 1, 'check_seconds': 180, 'full_seconds': 1800,
                    'threshold_relative_improvements': [.05, .10, .15],
                    'agent_options': agent_options('codex'), 'agent_version': subprocess.check_output(
                        ['codex', '--version'], text=True).strip(), 'backend_model': None,
                    'denied_paths': [str(p) for p in denied], 'remote_filesystem_isolated': False,
                    'limitations': 'Local OS read barrier. Remote filesystem is protocol-restricted, '
                                   'not OS-isolated. Same client/default configuration; backend model '
                                   'identity unverified. One search per condition. Previously inspected '
                                   'tasks are development tasks, not held-out tests.'}
        (ws / 'study-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    manifest_path = ws / 'study-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['condition'] != a.condition or manifest['machine'] != a.machine:
        raise ValueError('prepared condition does not match requested condition')
    if digest(ws / 'goal.md') != manifest['prompt_sha256'] or digest(ws / 'AGENTS.md') != manifest['instructions_sha256']:
        raise ValueError('prepared instructions changed')
    sandbox = ['/usr/bin/sandbox-exec', '-f', str(ws / 'study-sandbox.sb')]
    # All paired workspaces are prepared before launch; deny siblings created since preparation.
    active_denied = barrier_paths(ws, af_bin)
    (ws / 'study-sandbox.sb').write_text(policy(active_denied, ws, af_bin.parent))
    manifest['denied_paths'] = [str(p) for p in active_denied]
    manifest['local_barrier_version'] = 2
    manifest['sandbox_sha256'] = digest(ws / 'study-sandbox.sb')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    # Verify real denial, and that the permitted experiment interface still works.
    denied_reference = af_bin.parent / 'lib'
    ref = next(denied_reference.glob('python*/site-packages/autonomousfrontier/knowledge/neuron-trn2/reference/train.py'))
    probe = subprocess.run([*sandbox, str(af_bin / 'python'), '-c',
                            'from pathlib import Path; Path(' + repr(str(ref)) + ').read_text()'],
                           cwd=ws, env=env, capture_output=True, text=True)
    if probe.returncode == 0 or 'PermissionError' not in probe.stderr:
        raise ValueError('reference read barrier failed or was not verified')
    subprocess.run([*sandbox, str(af_bin / 'af'), 'q', 'recent'], cwd=ws, env=env, check=True)
    subprocess.run([*sandbox, str(af_bin / 'af'), 'knowledge', 'table', '--all', '--json'],
                   cwd=ws, env=env, check=True)
    if a.prepare_only:
        print(f'Prepared {ws}; no training or agent launched.', flush=True)
        return 0
    if manifest.get('started_at'):
        raise ValueError('an agent was already launched; retry in a fresh workspace')
    with sqlite3.connect(ws / 'af.db') as db:
        if db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0]:
            raise ValueError('workspace contains a prior agent session')
        baseline = db.execute("SELECT status,metric,node,profile FROM runs WHERE name='r001'").fetchone()
        if not baseline or baseline[0] != 'done' or baseline[1] is None or baseline[2:] != (node, a.profile):
            raise ValueError('a scored baseline on the same node and profile is required')
    manifest.update(started_at=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
                    deadline=env.get('AF_RUN_DEADLINE'))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    command = [*sandbox, str(af_bin / 'af'), 'research', 'codex', '--goal-file', 'goal.md',
               '--node', node, '--no-briefing', '--', *agent_options('codex')]
    print('Starting ' + shlex.join(command), flush=True)
    proc = subprocess.Popen([sys.executable, str(REPO / 'demo/record.py'), str(ws / 'session'),
                             '--agent', '--cwd', str(ws), '--', *command], env=env, start_new_session=True)
    started = time.monotonic()
    try:
        code = proc.wait(timeout=75 * 60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        code = proc.wait(timeout=30)
    result = collect(ws)
    result.update(exit_code=code, agent_wall_seconds=time.monotonic() - started,
                  finished_at=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()))
    (ws / 'study-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
