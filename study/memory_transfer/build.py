# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Extract non-executable observations from the frozen historical database, read-only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

EXCLUDED = set("exp_id run family project baseline submission run_date val_bpb author kind "
               "num_params_M flops_per_token num_steps total_tokens_M training_secs tokens_per_sec".split())


def build(path: Path) -> dict:
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        runs = {r['run']: dict(r) for r in db.execute('SELECT * FROM experiments')}
        structural = {r[0] for r in db.execute(
            'SELECT DISTINCT run FROM code_blocks_vs_parent WHERE struct_changed=1')}
        groups = defaultdict(list)
        for link in db.execute('SELECT * FROM lineage ORDER BY exp_id'):
            child, parent = runs.get(link['run']), runs.get(link['parent_run'])
            if not child or not parent or child['run'] in structural:
                continue
            if child.get('family') != parent.get('family'):
                continue
            if ('training_secs' in child and (child['training_secs'] is None or parent['training_secs'] is None
                    or min(child['training_secs'], parent['training_secs']) < 1500
                    or abs(child['training_secs'] - parent['training_secs']) > 18)):
                continue
            keys = [k for k in child if k not in EXCLUDED and child[k] != parent[k]]
            if len(keys) != 1 or child[keys[0]] is None or parent[keys[0]] is None:
                continue
            groups[(keys[0], child.get('family', 'unrecorded'))].append({'child': child['run'], 'parent': parent['run'],
                                  'delta_bpb': child['val_bpb'] - parent['val_bpb'],
                                  'direction': 'increase' if child[keys[0]] > parent[keys[0]] else 'decrease',
                                  'parent_method': link['method']})
        lessons = []
        for (key, family), observations in sorted(groups.items()):
            if len(observations) < 3:
                continue
            portions = []
            for direction in ('increase', 'decrease'):
                values = [o['delta_bpb'] for o in observations if o['direction'] == direction]
                if values:
                    portions.append(f'{direction}: n={len(values)}, median child-minus-parent BPB '
                                    f'{statistics.median(values):+.6f}, '
                                    f'{sum(v < 0 for v in values)} lower / {sum(v > 0 for v in values)} higher')
            evidence = ', '.join(f"{o['child']} vs {o['parent']}" for o in observations)
            lessons.append({'text': f'{key} within family {family}: ' + '; '.join(portions) +
                            '. These are observational comparisons in an already tuned ClimbMix/Trainium '
                            'campaign; inferred parent links, correlated settings, budget variation and noise '
                            'prevent causal attribution. Test relevance to the current baseline and hardware. '
                            f'Evidence: {evidence}.', 'confidence': 'low', 'status': 'observed',
                            'platform': 'neuron', 'evidence': observations})
        # These interpretations were checked against the read-only success archive.
        # Preserve comparisons and their limits, never the successful implementation.
        curated = [
            ('c9_wd003125', 'c10_nowaste', 'Audit how many training tokens actually contribute to loss. '
             'The successful candidate changed the sampler to reduce discarded document tokens and '
             'repeated rows. Similar reported token counts need not imply similar useful training data. '
             'This candidate comparison does not isolate sampler changes from all other differences.'),
            ('c10_stream', 'c12_stream_noshuffle', 'Data ordering and document mixing can affect quality. '
             'A historical streaming-loader variant changed shuffling and improved its measured score. '
             'Do not generalize that shuffling should always be disabled: its usefulness depends on '
             'dataset layout, packing, boundaries and repeated passes.'),
            ('c10_stream', 'c12_mlp12288', 'Larger feed-forward layers trade capacity against fewer '
             'training tokens under a fixed time budget. A historical widening candidate had worse '
             'BPB, while another earlier widening candidate improved. Model size alone is not a '
             'transferable winning rule; tune the capacity-throughput balance for the actual hardware.'),
        ]
        for parent_name, child_name, interpretation in curated:
            if parent_name not in runs or child_name not in runs:
                continue
            evidence = [{k: runs[name][k] for k in ('run', 'val_bpb', 'training_secs', 'total_tokens_M')}
                        for name in (parent_name, child_name)]
            lessons.append({'text': interpretation + ' Evidence: ' + json.dumps(evidence, sort_keys=True) +
                            '. Curated historical comparison; observational, not a randomized causal test.',
                            'confidence': 'low for transfer', 'status': 'observed', 'platform': 'neuron',
                            'evidence': evidence})
        diagnostics = [
            ('oa01_loss_bwd_numerical_v2', 'Check masking, edge cases and numerical equivalence before '
             'accepting a kernel optimization. The historical loss-gradient check matched its reference '
             'and produced zero ignored rows; this establishes that check, not training-quality improvement.'),
            ('oa01_loss_bwd_kernel_timing_v2', 'A faster isolated kernel may save too little end-to-end time '
             'to justify implementation and compilation cost. The historical loss-gradient candidate was '
             'rejected despite a lower kernel latency; no full-training improvement was measured.'),
            ('oa117_mlp_cproj_fusion_probe', 'Fusion can increase layout conversion and memory movement. '
             'A historical BF16 projection fusion passed numerical checks but was slower in isolated '
             'timing. Measure actual shapes; do not assume this transfers to CUDA.'),
            ('oa120_muon_fp32_probe', 'Higher optimizer arithmetic precision can trade throughput for '
             'possible quality. One Trainium polynomial probe was rejected on speed; it did not measure '
             'full-training quality and does not establish that higher precision is universally harmful.'),
            ('oa268_sync_microbench', 'Profile the fraction of step time before optimizing communication. '
             'In this historical four-rank workload collectives were a small step-time fraction; this '
             'does not establish the bottleneck for another model or hardware.'),
            ('oa281_rs_ag_microbench', 'Changing collective algorithms can add overhead rather than save '
             'time. Historical reduce-scatter plus all-gather was slower than all-reduce at the tested '
             'four-rank shapes. Re-evaluate on the actual hardware and workload.'),
        ]
        for name, lesson in diagnostics:
            r = db.execute('SELECT run,run_date,kind,metric,units,value,baseline_value '
                           'FROM diagnostics WHERE run=?', (name,)).fetchone()
            if r is None:
                raise ValueError(f'missing provenance: {name}')
            evidence = dict(r)
            lessons.append({'text': lesson + ' Evidence: ' + json.dumps(evidence, sort_keys=True) + '.',
                            'confidence': 'moderate for the isolated observation; low for transfer',
                            'status': 'observed', 'platform': 'neuron', 'evidence': evidence})
        return {'copyright': 'Copyright 2026 DLYog Lab Research Services LLC',
                'spdx_license_identifier': 'Apache-2.0',
                'format': 'autonomousfrontier-table-of-knowledge/1',
                'title': 'Generalized experimental memory, development pilot v1',
                'context': 'Historical ClimbMix training on Trainium only. No code, winning recipe, '
                           'exact setting values or target-task outcomes are supplied. Negative BPB delta '
                           'means better. Observational associations are hypotheses, not causal findings.',
                'source': {'platform': 'neuron', 'hardware': ['Trainium2'], 'metric': 'public_val_bpb',
                           'runs': len(runs), 'period': [min(r['run_date'] for r in runs.values() if r['run_date']),
                                                        max(r['run_date'] for r in runs.values() if r['run_date'])],
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest()},
                'method': {'version': 1, 'parent_links': 'historical/inferred, not randomized',
                           'filter': 'one differing numeric setting and no recorded structural change; '
                                     'same family; both training durations >=1500s and differ <=18s; '
                                     'at least three comparisons per setting/family',
                           'curation': 'Additional sampler and width observations checked against the '
                                       'read-only success archive; source run IDs and outcomes retained.',
                           'limitations': 'Compiler/evaluation budgets unmatched; labels imperfect; selected history; '
                                          'no causal effects, uncertainty estimate or proof of transfer.'},
                'lessons': lessons}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('database', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error('refuse to overwrite frozen knowledge; choose a new version')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build(args.database), indent=2) + '\n')


if __name__ == '__main__':
    main()
