"""Scientific development figure: observed-token replay, never invented serving gains."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.stop_gain_lora import ART


def frontier(rows):
    grouped = {}
    for row in rows:
        x = row['mc_full_generated_tokens']; y = row['mc_accuracy']
        grouped[x] = max(grouped.get(x, -np.inf), y)
    efficient = []; best = -np.inf
    for x, y in sorted(grouped.items()):
        if y <= best: continue
        efficient.append((x, y)); best = y
    hull = []
    for point in efficient:
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b[1]-a[1])*(point[0]-b[0]) > (point[1]-b[1])*(b[0]-a[0]): break
            hull.pop()
        hull.append(point)
    return np.asarray(hull)


def draw():
    report = json.loads((ART/'DEVELOPMENT_REPORT.json').read_text())
    diagnostics = json.loads(Path('artifacts/transition-gain-development-20261112/NOISE_DIAGNOSTICS.json').read_text())
    require(not report['fresh_serving_results'], 'Figure must preserve development scope')
    points = report['operating_points']; baseline = report['baseline']; positive = [p for p in points if p['price'] > 0]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 13,
        'axes.labelsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#C3CDD8', 'text.color': '#182D43', 'axes.labelcolor': '#182D43',
        'xtick.color': '#52677B', 'ytick.color': '#52677B', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.5), gridspec_kw={'width_ratios': [1.65, 1.]})
    fig.patch.set_facecolor('#F6F8FC')
    fig.subplots_adjust(left=.066, right=.97, bottom=.26, top=.74, wspace=.30)
    fig.text(.066, .94, 'STOP-relative LoRA: development tradeoffs', fontsize=19, fontweight='bold')
    fig.text(.066, .886, 'One fixed STOP-relative LoRA update  /  896 fitting questions  /  256 question-held-out predictions',
        fontsize=11, color='#52677B')
    ax = axes[0]; ax.set_facecolor('white')
    ax.scatter([p['mc_full_generated_tokens'] for p in baseline], [100*p['mc_accuracy'] for p in baseline],
        s=18, color='#8799AE', alpha=.25, linewidths=0, label='312 development control points', zorder=2)
    for rows, color, label in ((baseline, '#244F77', 'Complete control mixture frontier'),
            (positive, '#C3414A', 'New LoRA mixture frontier')):
        h = frontier(rows); ax.plot(h[:, 0], 100*h[:, 1], color=color, lw=2.7, label=label, zorder=3)
    ax.scatter([p['mc_full_generated_tokens'] for p in positive], [100*p['mc_accuracy'] for p in positive],
        s=43, color='#C3414A', edgecolor='white', lw=.8, zorder=5, label='Eight positive-price settings')
    ref = report['reference']; ax.scatter([ref['mc_full_generated_tokens']], [100*ref['mc_accuracy']],
        marker='D', s=53, color='#D69737', edgecolor='white', lw=.8, zorder=6, label='Fixed512 reference')
    ax.axvline(ref['mc_full_generated_tokens'], color='#D69737', alpha=.6, ls='--', lw=1)
    ax.set(xlabel='Full generated tokens per question', ylabel='MC answer accuracy (%)',
        title='A   Token–accuracy tradeoff on development questions')
    ax.grid(axis='y', color='#E6ECF3', lw=.7); ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc='lower right', labelspacing=.7)
    gap = report['fixed512_token_cap_accuracy_advantage_pp']
    gap_text = 'unreachable' if gap is None else f'{gap:+.2f} percentage points'
    fig.text(.066, .155, 'At Fixed512’s token cap: '+gap_text+' versus the complete control frontier.',
        fontsize=10, color='#182D43')
    ax = axes[1]; ax.set_facecolor('white')
    old = diagnostics['value_metrics']
    labels = list(old)+['New STOP-gain LoRA']
    ranking = [100*old[name]['unequal_outcome_action_pair_ranking_accuracy'] for name in old]
    ranking.append(100*report['value_diagnostics']['unequal_outcome_action_pair_ranking_accuracy'])
    display = ['Frozen gain head', 'Correction / harm head', 'Mean-gain diagnostic', 'New STOP-gain LoRA']
    require(len(labels) == 4, 'Keep all three prespecified ranking controls')
    colors = ['#A1AEBF', '#7794B1', '#244F77', '#C3414A']
    bars = ax.barh(np.arange(4), ranking, height=.57, color=colors)
    ax.set_yticks(np.arange(4), display, fontsize=9)
    ax.invert_yaxis(); ax.set_xlim(0, max(85., max(ranking)+12.))
    ax.axvline(50, ls=':', color='#A2ADB9', lw=1)
    for bar, value in zip(bars, ranking):
        ax.text(value+1.4, bar.get_y()+bar.get_height()/2, f'{value:.1f}%', va='center', fontsize=10, fontweight='bold')
    ax.set(xlabel='Correct ordering of unequal-outcome pairs (%)',
        title='B   Action ordering on development holdouts')
    ax.grid(axis='x', color='#E6ECF3', lw=.7); ax.set_axisbelow(True)
    fig.text(.066, .067, 'DEVELOPMENT ONLY  •  Existing two-rollout labels;565 unequal-outcome pairs are not independent samples.',
        fontsize=9, color='#52677B')
    fig.text(.066, .035, 'No new independent test accuracy, GPU-dollar savings or latency result. A64/B64 remain separate; no contour is inferred from token replay.',
        fontsize=9, color='#52677B')
    output = ART/'development-tradeoff'
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(output.with_suffix('.'+extension), dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)
    provenance = dict(source_sha256=digest(__file__), report_sha256=digest(ART/'DEVELOPMENT_REPORT.json'),
        diagnostics_sha256=digest('artifacts/transition-gain-development-20261112/NOISE_DIAGNOSTICS.json'),
        pre_import_plot_source_sha256=json.loads((ART/'ANALYSIS_PREFLIGHT.json').read_text())['plot_source_sha256'],
        layout_only_revision_after_first_png_review=True, numerical_analysis_changed=False,
        development_only=True, new_serving_results=False, visual_qa_pending=True,
        baseline_points=312, new_positive_price_points=8,
        files={extension: digest(output.with_suffix('.'+extension)) for extension in ('png', 'pdf', 'svg')})
    (ART/'FIGURE_PROVENANCE.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__': draw()
