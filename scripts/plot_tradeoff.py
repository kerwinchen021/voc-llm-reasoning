"""Render offline diagnostics; requires optional matplotlib, never runs inference."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from voc_controller.tradeoff import randomized_frontier


LABELS = {'STOP': 'Stop', 'CONTINUE_ELSE_STOP': 'Continue',
          'VERIFY_ELSE_STOP': 'Verify if eligible', 'RESTART_ELSE_STOP': 'Restart'}
COLORS = {'STOP': '#2563eb', 'CONTINUE_ELSE_STOP': '#059669',
          'VERIFY_ELSE_STOP': '#d97706', 'RESTART_ELSE_STOP': '#6b7280'}


def draw_fixed(ax, points):
    hull = randomized_frontier(points)
    ax.plot([p['mean_full_generated_tokens'] for p in hull],
            [100*p['accuracy'] for p in hull], '--', color='#64748b', linewidth=1.5,
            label='Input-independent mixtures')
    for point in points:
        ax.scatter(point['mean_full_generated_tokens'], 100*point['accuracy'],
                   color=COLORS[point['name']], s=55, label=LABELS[point['name']], zorder=3)
        offset, alignment = ((-9, 10), 'right') if point['name'] == 'STOP' else (
            ((8, -18), 'left') if point['name'] == 'VERIFY_ELSE_STOP' else ((0, 10), 'center'))
        ax.annotate(LABELS[point['name']],
                    (point['mean_full_generated_tokens'], 100*point['accuracy']),
                    xytext=offset, textcoords='offset points', ha=alignment, fontsize=9)
    ax.set_xlabel('Mean total generated tokens per question')
    ax.set_ylabel('Accuracy (%)')
    ax.grid(alpha=.18)
    ax.margins(x=.18, y=.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True)
    parser.add_argument('--output', required=True, help='Output file prefix')
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    draw_fixed(axes[0], report['fixed_policies'])
    axes[0].set_title(f"Action replay: {report['questions']} development questions", fontsize=11)
    diagnostics = report['learned_calibration_diagnostics']
    if diagnostics:
        draw_fixed(axes[1], diagnostics[0]['fixed_policies_same_questions'])
        locations = {}
        for entry in diagnostics:
            for point in entry['policies']:
                if point['name'] != 'VoC_CONSERVATIVE':
                    continue
                key = (point['mean_full_generated_tokens'], point['accuracy'])
                locations.setdefault(key, []).append(entry['penalty'])
        for key, penalties in locations.items():
            axes[1].scatter(key[0], 100*key[1], marker='*', s=160, color='#dc2626', zorder=4)
            label = '$\\lambda$=' + f'{penalties[0]:g}'
            if len(penalties) > 1:
                label += f'–{penalties[-1]:g}\n({len(penalties)} settings)'
            offset = (0, 18) if len(penalties) > 1 else (0, -18)
            axes[1].annotate(label, (key[0], 100*key[1]), xytext=offset,
                             textcoords='offset points', ha='center', fontsize=8, color='#b91c1c')
        n = diagnostics[0]['policies'][0]['questions']
        axes[1].set_title(f'VoC replay: {n} reused calibration questions', fontsize=11)
        axes[1].text(.02, .98, 'Red stars: conservative VoC\nCalibration results are not test evidence',
                     transform=axes[1].transAxes, va='top', fontsize=8, color='#b91c1c')
    else:
        axes[1].set_axis_off()
    fig.suptitle('Exploratory accuracy–cost trade-off', fontsize=14)
    fig.text(.5, .025, 'Shared checkpoint included. Repeats averaged within question. '
             'Tokens are a proxy; tool and controller overhead are reported separately.',
             ha='center', fontsize=8, color='#475569')
    fig.tight_layout(rect=(0, .06, 1, .93))
    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix('.png'), dpi=180)
    fig.savefig(prefix.with_suffix('.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main()
