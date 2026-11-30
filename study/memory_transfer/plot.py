# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Optional Matplotlib figures of matched development pilots; no statistical error bars."""
import csv
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / '.study-logs' / 'plot-cache'
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(CACHE / 'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(CACHE))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
COPYRIGHT = 'Copyright 2026 DLYog Lab Research Services LLC. SPDX-License-Identifier: Apache-2.0'


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def save(fig, name):
    path = HERE / name
    fig.savefig(path, format='svg', metadata={'Title': name, 'Creator': COPYRIGHT})
    text = path.read_text()
    # A leading copyright comment is valid XML when its optional declaration is omitted.
    if text.startswith('<?xml'):
        text = text.split('\n', 1)[1]
    path.write_text('<!-- ' + COPYRIGHT + ' -->\n' + text)
    fig.savefig(path.with_suffix('.png'), dpi=160, metadata={'Copyright': COPYRIGHT})
    plt.close(fig)


def main():
    with (HERE / 'evidence.csv').open() as f:
        next(f)
        rows = list(csv.DictReader(f))
    groups = sorted({(r['machine'], r['profile']) for r in rows})
    fig, axes = plt.subplots(1, len(groups), figsize=(6*len(groups), 4.3), squeeze=False)
    colors = {'memory': '#2171b5', 'control': '#d95f0e'}
    title = lambda group: (f"{ {'dgx': 'DGX GB10', 'trn2': 'Trainium'}.get(group[0], group[0])} · "
                           f"{ {'aws-baseline': 'ClimbMix', 'docs-tinystories-full': 'TinyStories'}.get(group[1], group[1])}")
    for ax, group in zip(axes[0], groups):
        selected = [r for r in rows if (r['machine'], r['profile']) == group]
        for index, condition in enumerate(('control', 'memory')):
            records = [r for r in selected if r['condition'] == condition]
            for r in records:
                value = number(r['common_full_bpb'])
                if value is None or r['common_input_counts_match'] != 'True':
                    continue
                ax.scatter(index, value, s=80, color=colors[condition], zorder=3)
                ax.annotate(f'{value:.4f}', (index, value), xytext=(0, 10),
                            textcoords='offset points', ha='center')
        baseline = next((number(r['common_baseline_bpb']) for r in selected
                         if number(r['common_baseline_bpb']) is not None), None)
        if baseline is not None:
            ax.axhline(baseline, color='#777777', linestyle='--', label=f'Original baseline {baseline:.4f}')
            ax.legend(loc='best', frameon=False)
        ax.set_xticks([0, 1], ['Without memory', 'Generalized memory'])
        ax.set_xlim(-.6, 1.6)
        ax.set_title(title(group))
        ax.set_ylabel('Common evaluation BPB (lower is better)')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Generalized-memory development pilot · one search per condition')
    fig.text(.5, .015, 'Identical common evaluator settings; no uncertainty estimate. '
             'Scores require matching token/byte totals.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save(fig, 'matched-scores.svg')

    fig, axes = plt.subplots(1, len(groups), figsize=(6*len(groups), 4.3), squeeze=False)
    for ax, group in zip(axes[0], groups):
        selected = [r for r in rows if (r['machine'], r['profile']) == group and r['status'] == 'finished']
        for index, condition in enumerate(('control', 'memory')):
            records = [r for r in selected if r['condition'] == condition]
            for r in records:
                value = number(r['remote_wall_known_seconds'])
                if value is None:
                    continue
                ax.scatter(index, value/60, color=colors[condition], s=80)
                ax.annotate(f"{value/60:.1f} min; {r['attempts']} attempts", (index, value/60),
                            xytext=(0, 10), textcoords='offset points', ha='center')
        ax.set_xticks([0, 1], ['Without memory', 'Generalized memory'])
        ax.set_xlim(-.6, 1.6)
        maximum = max((number(r['remote_wall_known_seconds']) or 0 for r in selected), default=60)
        ax.set_ylim(0, max(1, maximum / 60) * 1.22)
        ax.set_title(title(group))
        ax.set_ylabel('Recorded remote search wall time (minutes)')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Search cost · all recorded checks, failed attempts and full runs')
    fig.text(.5, .015, 'Excludes baseline measurement and supplemental common evaluation; '
             'missing durations are reported in evidence.csv.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save(fig, 'search-cost.svg')


if __name__ == '__main__':
    main()
