# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Controller-only common evaluation of saved checkpoints; never starts training."""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import shlex
import sqlite3
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = {'version': 1, 'batch_size': 1, 'sequence_length': 1024,
        'evaluation_tokens': 2097152, 'timeout_seconds': 1200,
        'world_size': {'neuron': 4, 'cuda': 1}, 'split': 'public_val'}
# The study's own hosts; set these to your Trainium and DGX SSH targets to re-run it.
HOSTS = {os.environ.get('AF_TRN2_SSH', 'ubuntu@<trn2-host>'), os.environ.get('AF_DGX_SSH', 'user@<dgx-host>')}


def json_objects(text):
    decoder = json.JSONDecoder()
    result = []
    for index, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            result.append(value)
    return result


def command(ws, run):
    cfg = json.loads((ws / 'af.json').read_text())
    with sqlite3.connect(f'file:{ws / "af.db"}?mode=ro', uri=True) as db:
        row = db.execute('SELECT r.status,r.metric,r.node,r.profile,r.source_sha,s.text FROM runs r '
                         'JOIN sources s ON s.sha=r.source_sha WHERE r.name=?', (run,)).fetchone()
    if not row or row[0] != 'done' or row[1] is None:
        raise ValueError('common evaluation requires a completed scored run')
    node = cfg['execution_nodes'][row[2]]
    if node['ssh'] not in HOSTS or node['type'] not in SPEC['world_size']:
        raise ValueError('only the authorized existing nodes may be evaluated')
    profile = row[3]
    remote_profile = Path(node['path']) / 'profiles' / profile
    remote_run = Path(node['path']) / 'runs' / run
    prepare = remote_profile / 'prepare.py'
    train = remote_run / 'train.py'
    checkpoint = remote_run / json.loads((ws / 'profiles' / profile / 'profile.json').read_text()).get('checkpoint', 'final.pt')
    expected = {'train_sha256': hashlib.sha256(row[5].encode()).hexdigest(),
                'prepare_sha256': hashlib.sha256((ws / 'profiles' / profile / 'prepare.py').read_bytes()).hexdigest()}
    # Verify before loading the module/checkpoint. Avoid writes to old baseline directories.
    verify = ('import hashlib,json; from pathlib import Path; '
              f'paths={{"train_sha256":{str(train)!r},"prepare_sha256":{str(prepare)!r},'
              f'"checkpoint_sha256":{str(checkpoint)!r}}}; '
              'actual={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in paths.items()}; '
              f'expected={expected!r}; '
              'assert all(actual[k]==v for k,v in expected.items()), "remote source mismatch"; '
              'print(json.dumps({"verification":actual}),flush=True)')
    python = node.get('python', 'python')
    evaluate = ['torchrun', '--standalone', f"--nproc_per_node={SPEC['world_size'][node['type']]}",
                str(prepare), 'eval-public', '--train-py', str(train), '--checkpoint', str(checkpoint),
                '--device', node['type'], '--batch-size', str(SPEC['batch_size']),
                '--seq-len', str(SPEC['sequence_length']), '--eval-tokens', str(SPEC['evaluation_tokens']),
                '--timeout-seconds', str(SPEC['timeout_seconds'])]
    environment = ['PYTHONDONTWRITEBYTECODE=1', f'PYTHONPATH={remote_profile}']
    if node['type'] == 'neuron':
        environment.append('NEURON_LOGICAL_NC_CONFIG=2')
    # Refuse to overlap another training/evaluation worker on this node.
    idle = ("if ps -u \"$(id -un)\" -o args= | "
            "grep -E '[t]orchrun|[n]euronx-cc|[p]ython.*train.py' | "
            "grep -v 'grep -E' >/dev/null; then exit 75; fi")
    script = (node['activate'] + ' && ' + idle + ' && ' + shlex.join(['env', *environment, python, '-c', verify])
              + ' && ' + shlex.join(['env', *environment, *evaluate]))
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15',
           '-o', 'ServerAliveCountMax=4', node['ssh'], 'bash -lc ' + shlex.quote(script)]
    return ssh, {'workspace': ws.name, 'run': run, 'node': row[2], 'profile': profile,
                 'original_reported_bpb': row[1], 'source_sha': row[4], 'expected_hashes': expected,
                 'evaluation_spec': SPEC, 'checkpoint_sha256': None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', required=True, type=Path)
    p.add_argument('--run', required=True)
    a = p.parse_args()
    ws = a.workspace.expanduser().resolve()
    cmd, metadata = command(ws, a.run)
    output = REPO / 'study/memory_transfer/standard-evaluations.json'
    records = json.loads(output.read_text()) if output.exists() else {
        'copyright': 'Copyright 2026 DLYog Lab Research Services LLC', 'spdx_license_identifier': 'Apache-2.0',
        'evaluation_spec': SPEC, 'evaluations': {}}
    key = f'{ws.name}/{a.run}'
    if key in records['evaluations']:
        p.error('evaluation already recorded; do not overwrite evidence')
    logs = REPO / '.study-logs'
    logs.mkdir(exist_ok=True)
    log = logs / f'standard-eval-{ws.name}-{a.run}.log'
    started = time.monotonic()
    with log.open('w') as out:
        try:
            proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, timeout=1500)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
    metadata.update(exit_code=code, controller_wall_seconds=time.monotonic() - started,
                    finished_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), score=None,
                    controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    objects = json_objects(log.read_text())
    scores = [x for x in objects if all(k in x for k in ('val_bpb', 'num_tokens', 'num_bytes', 'total_nats'))]
    checks = [x['verification'] for x in objects if 'verification' in x]
    if checks:
        metadata['verification'] = checks[-1]
        metadata['checkpoint_sha256'] = checks[-1]['checkpoint_sha256']
    if code == 0 and len(scores) == 1 and checks:
        metadata['score'] = scores[0]
    # Independent node evaluations can run in parallel; merge only after each finishes.
    # A filesystem lock prevents either export losing the other node's evidence.
    import fcntl
    with (logs / 'standard-evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            records = json.loads(output.read_text())
        if key in records['evaluations']:
            raise ValueError('another process already recorded this evaluation')
        records['evaluations'][key] = metadata
        temporary = output.with_suffix('.json.partial')
        temporary.write_text(json.dumps(records, indent=2) + '\n')
        temporary.replace(output)
    print(json.dumps(metadata, indent=2))
    return 0 if metadata['score'] is not None else 1


if __name__ == '__main__':
    raise SystemExit(main())
