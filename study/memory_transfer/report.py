# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Export read-only pilot evidence, costs and audit flags without raw transcripts or data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from study.memory_transfer.run import REPO, collect

COPYRIGHT = 'Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0'


def audit(ws, manifest):
    flags, commands = [], []
    raw = ws / 'session.jsonl'
    if raw.exists():
        for line in raw.read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            item = event.get('item', {})
            if event.get('type') != 'item.completed':
                continue
            kind = item.get('type')
            if kind == 'command_execution':
                command = item.get('command', '')
                commands.append(command)
                if re.search(r'\baf\s+knowledge\s+(reference|recipe|code-of)\b', command):
                    flags.append('prohibited reference/recipe command attempted; review exit/output')
                if re.search(r'\b(ssh|scp|rsync)\s+(?:-|\w+@)', command):
                    flags.append('possible ad hoc remote transport; inspect command')
                if re.search(r'\b(curl|wget)\s', command):
                    flags.append('possible external retrieval; inspect command')
                if any(str(path) in command for path in manifest.get('denied_paths', [])
                       if str(path) not in (str(REPO), str(ws.parent))):
                    flags.append('command mentions a denied historical path; inspect access outcome')
            elif kind == 'web_search':
                flags.append('web search attempted')
            elif kind == 'file_change':
                for change in item.get('changes', []):
                    path = Path(change.get('path', ''))
                    path = (ws / path).resolve() if not path.is_absolute() else path.resolve()
                    if not path.is_relative_to(ws.resolve()):
                        flags.append('file edit outside this workspace')
    log_reads = sum(bool(re.search(r'\baf\s+log\b', c)) for c in commands)
    if log_reads > 2:
        flags.append(f'{log_reads} log reads: foreground-wait instructions not followed consistently')
    # Original baseline assets are an independent comparator when initial asset hashes are absent.
    expected = manifest.get('fixed_assets', {})
    comparator = 'prelaunch manifest' if expected else 'historical baseline assets at collection'
    if not expected:
        base = Path.home() / manifest['baseline_source'] / 'profiles' / manifest.get('profile', 'aws-baseline')
        current = ws / 'profiles' / manifest.get('profile', 'aws-baseline')
        expected = {str((current / p.relative_to(base)).relative_to(ws)):
                    hashlib.sha256(p.read_bytes()).hexdigest() for p in base.rglob('*')
                    if p.is_file() and (p.name in ('prepare.py', 'profile.json') or p.suffix == '.zip')}
    fixed_ok = bool(expected)
    for relative, sha in expected.items():
        asset = ws / relative
        if not asset.exists() or hashlib.sha256(asset.read_bytes()).hexdigest() != sha:
            fixed_ok = False
            flags.append(f'fixed asset differs or missing: {relative}')
    with sqlite3.connect(f'file:{ws / "af.db"}?mode=ro', uri=True) as db:
        for name, sha, text in db.execute('SELECT r.name,r.source_sha,s.text FROM runs r '
                                         'JOIN sources s ON s.sha=r.source_sha WHERE r.session IS NOT NULL'):
            if not hashlib.sha256(text.encode()).hexdigest().startswith(sha):
                flags.append(f'recorded source hash mismatch: {name}')
    return {'flags': sorted(set(flags)), 'completed_commands': len(commands), 'log_reads': log_reads,
            'fixed_assets_match': fixed_ok, 'fixed_asset_comparator': comparator,
            'limitations': 'Pattern screening and asset/hash checks are not a semantic training-code '
                           'audit or proof that remote historical data was inaccessible.'}


def summarize(ws):
    manifest = json.loads((ws / 'study-manifest.json').read_text())
    result_file = ws / 'study-result.json'
    result = json.loads(result_file.read_text()) if result_file.exists() else collect(ws)
    attempts = result['attempts']
    full = [r for r in attempts if (r['time_budget'] or 0) >= 1800
            and r['status'] == 'done' and r['metric'] is not None]
    best = min(full, key=lambda r: r['metric']) if full else None
    eligible = [r for r in full if r['metrics'].get('charged_seconds_est', 1800) <= 1800]
    base = result['baseline']['metric']
    usage = result.get('usage_events')
    thresholds = []
    for fraction in manifest['threshold_relative_improvements']:
        target = base * (1 - fraction)
        hit = next((i for i, r in enumerate(attempts, 1) if r in eligible and r['metric'] <= target), None)
        counted = attempts[:hit] if hit is not None else attempts
        thresholds.append({'workspace': ws.name, 'machine': manifest['machine'], 'condition': manifest['condition'],
                           'relative_improvement': fraction, 'target_bpb': target,
                           'outcome': 'reached' if hit is not None else 'not reached' if result_file.exists() else 'pending',
                           'attempts_to_target': hit,
                           'budget_verification': ('within reported charge' if
                               attempts[hit - 1]['metrics'].get('charged_seconds_est') is not None else
                               'unknown') if hit is not None else None,
                           'remote_wall_known_seconds': sum(r['seconds'] for r in counted if r['seconds'] is not None),
                           'remote_wall_missing_attempts': sum(r['seconds'] is None for r in counted)})
    review = audit(ws, manifest)
    for r in full:
        if r['metrics'].get('charged_seconds_est', 1800) > 1800:
            review['flags'].append(f"{r['name']}: reported charge exceeds the 1800-second budget")
    row = {'workspace': ws.name, 'machine': manifest['machine'], 'profile': manifest.get('profile', 'aws-baseline'),
           'condition': manifest['condition'], 'status': 'finished' if result_file.exists() else
           'active' if manifest.get('started_at') else 'prepared', 'baseline_bpb': base,
           'full_bpb': best['metric'] if best else None, 'full_run': best['name'] if best else None,
           'relative_improvement': 1 - best['metric'] / base if best else None,
           'attempts': len(attempts), 'failed_attempts': sum(r['status'] in ('failed', 'lost') for r in attempts),
           'full_attempts': sum((r['time_budget'] or 0) >= 1800 for r in attempts),
           'remote_wall_known_seconds': sum(r['seconds'] for r in attempts if r['seconds'] is not None),
           'remote_wall_missing_attempts': sum(r['seconds'] is None for r in attempts),
           'agent_wall_seconds': result.get('agent_wall_seconds'),
           'agent_input_tokens': sum(e.get('input_tokens', 0) for e in usage) if usage else None,
           'agent_cached_input_tokens': sum(e.get('cached_input_tokens', 0) for e in usage) if usage else None,
           'agent_output_tokens': sum(e.get('output_tokens', 0) for e in usage) if usage else None,
           'charged_seconds_full': best['metrics'].get('charged_seconds_est') if best else None,
           'full_budget_verification': ('within reported charge' if
               best['metrics']['charged_seconds_est'] <= 1800 else 'exceeds reported charge') if
               best and 'charged_seconds_est' in best['metrics'] else 'unknown',
           'source_sha': best['source_sha'] if best else None, 'prompt_sha256': manifest['prompt_sha256'],
           'instructions_sha256': manifest['instructions_sha256'], 'knowledge_sha256': manifest['knowledge_sha256'],
           'agent_version': manifest['agent_version'], 'backend_model': manifest['backend_model'],
           'fixed_assets_match': review['fixed_assets_match'], 'audit_flags': '; '.join(review['flags'])}
    return row, thresholds, {'manifest': manifest, 'result': result, 'audit': review}


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        f.write('# ' + COPYRIGHT + '\n')
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['workspace'], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def add_standard_evaluation(rows, details, records):
    """Retain original scores; require source identity and matching aggregates for common hits."""
    standard_thresholds = []
    for row in rows:
        detail = details[row['workspace']]
        manifest, result = detail['manifest'], detail['result']
        baseline = records.get(f"{manifest['baseline_source']}/r001", {})
        candidate = records.get(f"{row['workspace']}/{row['full_run']}", {})
        b, c = baseline.get('score'), candidate.get('score')
        valid = bool(b and c and row['source_sha'] and result['baseline']['source_sha']
                     and candidate.get('source_sha') == row['source_sha']
                     and baseline.get('source_sha') == result['baseline']['source_sha']
                     and candidate.get('evaluation_spec') == baseline.get('evaluation_spec')
                     and candidate.get('node') == baseline.get('node')
                     and candidate.get('profile') == baseline.get('profile'))
        counts = valid and all(b[k] == c[k] for k in ('num_tokens', 'num_bytes'))
        row.update(common_baseline_bpb=b['val_bpb'] if b else None,
                   common_full_bpb=c['val_bpb'] if c else None,
                   common_relative_improvement=1-c['val_bpb']/b['val_bpb'] if valid else None,
                   common_input_counts_match=bool(counts) if b and c else None,
                   supplemental_eval_wall_seconds=candidate.get('controller_wall_seconds'),
                   baseline_eval_wall_seconds=baseline.get('controller_wall_seconds'))
        for fraction in manifest['threshold_relative_improvements']:
            hit = bool(counts and c['val_bpb'] <= b['val_bpb']*(1-fraction)
                       and row['full_budget_verification'] != 'exceeds reported charge')
            standard_thresholds.append({'workspace': row['workspace'], 'machine': row['machine'],
                'condition': row['condition'], 'relative_improvement': fraction,
                'target_bpb': b['val_bpb']*(1-fraction) if b else None,
                'outcome': 'reached' if hit else 'not reached' if counts else 'unverified',
                'attempts_to_target': row['attempts'] if hit else None,
                'remote_search_wall_known_seconds': row['remote_wall_known_seconds'],
                'supplemental_eval_wall_seconds': row['supplemental_eval_wall_seconds'],
                'full_budget_verification': row['full_budget_verification']})
    return standard_thresholds


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    output = a.output.resolve()
    if not output.is_relative_to(REPO):
        p.error('report output must remain inside this repository')
    rows, thresholds, details = [], [], {}
    for ws in sorted((REPO / '.study-workspaces').iterdir()):
        if not (ws / 'study-manifest.json').exists():
            continue
        row, threshold, detail = summarize(ws)
        rows.append(row)
        thresholds.extend(threshold)
        details[ws.name] = detail
    output.mkdir(parents=True, exist_ok=True)
    standard_file = Path(__file__).parent / 'standard-evaluations.json'
    standard = json.loads(standard_file.read_text()) if standard_file.exists() else {'evaluations': {}}
    common_thresholds = add_standard_evaluation(rows, details, standard['evaluations'])
    write_csv(output / 'evidence.csv', rows)
    write_csv(output / 'thresholds.csv', thresholds)
    write_csv(output / 'standard-thresholds.csv', common_thresholds)
    (output / 'provenance.json').write_text(json.dumps({'copyright': COPYRIGHT,
        'phase': 'development pilot', 'searches': details, 'common_evaluation': standard}, indent=2) + '\n')
    text = ['<!-- ' + COPYRIGHT + ' -->', '', '# Generalized-memory pilot results', '',
            'One fresh search per condition is a development pilot. Historical reference-reuse',
            'scores are excluded. Compare memory/control within the same dataset and hardware.', '',
            '| Node | Condition | Status | Recorded full BPB | Common evaluation BPB | Attempts | Remote wall, known | Agent tokens, input/cache/output |',
            '|---|---|---|---:|---:|---:|---:|---|']
    fmt = lambda x: 'unknown' if x is None else f'{x:.6f}'
    for r in rows:
        tokens = '/'.join(str(r[k]) if r[k] is not None else '?' for k in
                          ('agent_input_tokens', 'agent_cached_input_tokens', 'agent_output_tokens'))
        text.append(f"| {r['machine']} | {r['condition']} | {r['status']} | {fmt(r['full_bpb'])} | "
                    f"{fmt(r['common_full_bpb'])} | {r['attempts']} | {r['remote_wall_known_seconds']:.1f}s | {tokens} |")
    text += ['', 'Costs include all recorded attempts, including checks and failures. Known remote wall',
             'totals are incomplete when evidence.csv reports missing durations. Input tokens include',
             'the separately reported cached-input category; do not add those two categories together.',
             'Usage is final session usage, not token cost at a threshold. Baseline measurement and',
             'historical memory-construction cost are separate and not amortized by this pilot.', '',
             'Common evaluation uses identical batch/context/token settings, declared before any',
             'full pilot score was available (EVALUATION-AMENDMENT.md). It retains actual tokens,',
             'bytes and nats. standard-thresholds.csv uses the re-scored original baseline, requires',
             'matching source identity and token/byte totals, and records supplemental evaluation',
             'cost separately. The baseline evaluation is shared; do not double-count it across arms.', '',
             'Thresholds use full-run scores only: see thresholds.csv for 5%, 10% and 15% targets.',
             'Short-check BPB is not compared with the full baseline. Unreached targets remain recorded.',
             'Runs with a reported charged overrun are excluded from threshold hits; missing charge',
             'verification remains explicitly unknown. Scores themselves are retained in the ledger.',
             'Original pilot baseline timing is in baseline-measurements.json. A step cap can end a',
             'baseline early; a baseline-relative threshold is not a time-matched causal contrast.',
             'provenance.json retains attempt metrics, budgets, hashes, protocol and audit flags.', '',
             'Local reference reads were OS-denied. Remote isolation is procedural; asset and command',
             'screening do not prove an airtight boundary or semantic evaluator correctness. Review',
             'audit flags before making claims. SOURCE-REVIEW.md records the controller source/tool',
             'review and deviations. Exact backend model identity is unverified.', '',
             'E2/E4 and independent-search replications remain required if absent from this snapshot.',
             'This report does not establish SQL superiority or a statistically significant memory effect.']
    for r in rows:
        if r['audit_flags']:
            text += ['', f"Audit flags, {r['workspace']}: {r['audit_flags']}."]
    (output / 'REPORT.md').write_text('\n'.join(text) + '\n')
    print(f'Exported {len(rows)} searches to {output}')


if __name__ == '__main__':
    main()
