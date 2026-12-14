"""Publication-style frozen-policy curves with paired question uncertainty.

Only plots completed comparison data. Never smooths or invents budget points.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from voc_controller.compare import summarize
from voc_controller.pipeline import read_jsonl
from voc_controller.seal import load_choices
from voc_controller.tradeoff import _fixed, _replay, randomized_frontier, break_even


LABELS = {'STOP': 'Stop', 'CONTINUE_ELSE_STOP': 'Continue',
          'VERIFY_ELSE_STOP': 'Verify if eligible', 'RESTART_ELSE_STOP': 'Restart'}
COLORS = {'STOP': '#64748b', 'CONTINUE_ELSE_STOP': '#2563eb',
          'VERIFY_ELSE_STOP': '#0d9488', 'RESTART_ELSE_STOP': '#a16207'}


def save_figure(fig, stem):
    for suffix in ('png', 'pdf', 'svg'):
        path = Path(str(stem)+'.'+suffix)
        fig.savefig(path, dpi=220, bbox_inches='tight')
        if suffix == 'svg':
            # Keep XML newlines (path-coordinate separators) while avoiding
            # Matplotlib's trailing spaces in version-controlled SVG exports.
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')


def interval(values):
    bounds = np.quantile(values, [.025, .975])
    return {'low': float(bounds[0]), 'high': float(bounds[1]),
            'degenerate': bool(bounds[0] == bounds[1])}


def fixed_mixture_envelope(costs, accuracies, budget):
    """Best input-independent mixture under each sampled budget.

    With one cost constraint, an optimum mixes at most two fixed rules.
    Columns correspond to joint question-bootstrap samples, not separate trials.
    NaN explicitly indicates that no fixed rule is feasible at that budget.
    """
    best = np.full_like(np.asarray(budget, dtype=float), -np.inf)
    for cost, accuracy in zip(costs, accuracies):
        best = np.maximum(best, np.where(cost <= budget + 1e-10, accuracy, -np.inf))
    for a, b in combinations(range(len(costs)), 2):
        difference = costs[b] - costs[a]
        weight = np.divide(budget - costs[a], difference,
                           out=np.full_like(best, np.nan), where=np.abs(difference) > 1e-10)
        feasible = (weight >= 0) & (weight <= 1)
        accuracy = accuracies[a] + weight * (accuracies[b] - accuracies[a])
        best = np.maximum(best, np.where(feasible, accuracy, -np.inf))
    return np.where(np.isfinite(best), best, np.nan)


def analysis(directory, samples=20000, preview_fixture=False, secondary=None, training_manifest=None):
    directory = Path(directory)
    summary = summarize(directory, bootstrap_samples=samples)
    manifest = json.loads((directory/'manifest.json').read_text())
    if not summary['score_ready_for_reporting'] and not (
            preview_fixture and manifest['fixture_only'] and manifest['status'] == 'complete'):
        raise ValueError('Refuse final plots from incomplete, failed or non-experimental data')
    items = read_jsonl(directory/'states.jsonl')
    outcomes = {}
    for row in read_jsonl(directory/'rollouts.jsonl'):
        outcomes.setdefault((row['state_id'], row['action']), []).append(row)
    policies = _fixed(items, outcomes)
    for name in manifest['frozen_models']:
        policies[name] = _replay(items, outcomes, lambda item, n=name:
                                 (item['policies'][n]['action'], item['policies'][n]['controller_s']))
    secondary_metadata = None
    if secondary is not None:
        secondary_metadata, choices = load_choices(directory, secondary)
        name = secondary_metadata['name']
        if name in policies:
            raise ValueError('Secondary name collision')
        policies[name] = _replay(items, outcomes, lambda item:
                                 (choices[item['state_id']]['action'], choices[item['state_id']]['controller_s']))
    for rows in policies.values():
        for item, row in zip(items, rows):
            row['full_solver_s'] += item['eligibility_s'] + row['controller_s_cpu']
    n = len(items)
    rng = random.Random(42)
    indices = np.asarray([rng.choices(range(n), k=n) for _ in range(samples)])
    means, draws = {}, {}
    for name, rows in policies.items():
        means[name], draws[name] = {}, {}
        for metric in ('accuracy', 'full_generated_tokens', 'full_solver_s'):
            values = np.asarray([row[metric] for row in rows], dtype=float)
            means[name][metric] = float(values.mean())
            draws[name][metric] = values[indices].mean(axis=1)
    reference = 'CONTINUE_ELSE_STOP'
    points = []
    for name in policies:
        point = {'name': name, 'questions': n, **means[name],
                 'training_repeats': (secondary_metadata['training_repeats']
                                      if secondary_metadata and name == secondary_metadata['name']
                                      else (None if name in LABELS else 2)),
                 'pointwise_bootstrap_95': {m: interval(v) for m, v in draws[name].items()}}
        point['accuracy_difference_vs_continue'] = {
            'mean': means[name]['accuracy'] - means[reference]['accuracy'],
            'bootstrap_95': interval(draws[name]['accuracy'] - draws[reference]['accuracy'])}
        if name in summary['paired_vs_continue']:
            expected = summary['paired_vs_continue'][name]['accuracy']['bootstrap_95']
            actual = point['accuracy_difference_vs_continue']['bootstrap_95']
            if not all(np.isclose(actual[k], expected[k], atol=1e-12) for k in ('low', 'high')):
                raise ValueError('Plot and evaluation paired accuracy intervals disagree')
        for metric in ('full_generated_tokens', 'full_solver_s'):
            point['saving_fraction_vs_continue_' + metric] = {
                'mean': 1 - means[name][metric]/means[reference][metric],
                'bootstrap_95': interval(1 - draws[name][metric]/draws[reference][metric])}
        points.append(point)
    fixed_names = [name for name in policies if name in LABELS]
    for point in points:
        name = point['name']
        if name in LABELS:
            continue
        point['budget_matched_gap_vs_fixed_mixtures'] = {}
        for metric in ('full_generated_tokens', 'full_solver_s'):
            sampled = fixed_mixture_envelope(
                np.asarray([draws[a][metric] for a in fixed_names]),
                np.asarray([draws[a]['accuracy'] for a in fixed_names]), draws[name][metric])
            empirical = fixed_mixture_envelope(
                np.asarray([[means[a][metric]] for a in fixed_names]),
                np.asarray([[means[a]['accuracy']] for a in fixed_names]), np.asarray([means[name][metric]]))[0]
            feasible = np.isfinite(sampled)
            point['budget_matched_gap_vs_fixed_mixtures'][metric] = {
                'mean_accuracy_gap': means[name]['accuracy'] - float(empirical) if np.isfinite(empirical) else None,
                'bootstrap_95': interval(draws[name]['accuracy'] - sampled) if feasible.all() else None,
                'feasible_resample_fraction': float(feasible.mean()),
                'note': 'Exploratory gap against a sample-estimated mixture envelope. No interval if any resample lacks a feasible rule; none are silently dropped.'}
    investment = None
    if secondary_metadata and 'VoC_lambda_0.1' in means and secondary_metadata['penalty'] == .1:
        name = secondary_metadata['name']
        reference_name = 'VoC_lambda_0.1'
        investment = {metric: {'mean_difference': means[name][metric] - means[reference_name][metric],
                                'bootstrap_95': interval(draws[name][metric] - draws[reference_name][metric])}
                      for metric in ('accuracy', 'full_generated_tokens', 'full_solver_s')}
        utility_draw = ((draws[name]['accuracy'] - draws[reference_name]['accuracy']) - .1 *
                        (draws[name]['full_generated_tokens'] - draws[reference_name]['full_generated_tokens'])/1024)
        investment['utility'] = {
            'penalty_per_1024_tokens': .1,
            'mean_difference': (means[name]['accuracy'] - means[reference_name]['accuracy']) - .1 *
                               (means[name]['full_generated_tokens'] - means[reference_name]['full_generated_tokens'])/1024,
            'bootstrap_95': interval(utility_draw)}
    training_cost = None
    if training_manifest:
        training = json.loads(Path(training_manifest).read_text())
        if training['status'] != 'complete' or training['purpose'] != 'collect':
            raise ValueError('Incomplete training investment data')
        training_cost = {key: training[key] for key in ('reused_generated_tokens', 'total_training_generated_tokens', 'extension')}
        training_cost['additional_generated_tokens'] = training['counts']['fresh_generated_tokens']
        training_cost['additional_collection_wall_s'] = training['collection_wall_s']
        if investment:
            utility = investment['utility']
            upfront = .1 * training_cost['additional_generated_tokens']/1024
            training_cost['utility_amortization_scenario'] = {
                'penalty': .1, 'offline_token_penalty_reward_units': upfront,
                'point_estimate_queries': break_even(upfront, utility['mean_difference'], 0.)
                    if utility['mean_difference'] > 0 else None,
                'exploratory_lower_gain_queries': break_even(upfront, utility['bootstrap_95']['low'], 0.)
                    if utility['bootstrap_95']['low'] > 0 else None,
                'note': 'Conditional token-utility arithmetic at the fixed lambda, not a dollar or equal-accuracy guarantee. Offline CPU fitting and prior failed attempts remain separate.'}
    return {'fixture_preview': manifest['fixture_only'], 'questions': n, 'points': points,
            'secondary_policy': secondary_metadata, 'training_investment_effect': investment,
            'training_acquisition_cost': training_cost,
            'bootstrap': {'samples': samples, 'seed': 42, 'unit': 'question',
                          'rng': 'Python random.Random(42), NumPy aggregation',
                          'note': 'Pointwise descriptive intervals, not simultaneous bands. Zero-width resampling is not population certainty.'},
            'input_sha256': {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                             for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')},
            'plot_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def draw(ax, points, metric, xlabel):
    fixed = [p for p in points if p['name'] in LABELS]
    frontier = randomized_frontier([
        {'name': p['name'], 'accuracy': p['accuracy'], 'mean_full_generated_tokens': p[metric]}
        for p in fixed])
    ax.plot([p['mean_full_generated_tokens'] for p in frontier],
            [100*p['accuracy'] for p in frontier], '--', color='#94a3b8', lw=1.5,
            label='Input-independent mixtures', zorder=1)
    learned_frontier = randomized_frontier([
        {'name': p['name'], 'accuracy': p['accuracy'], 'mean_full_generated_tokens': p[metric]}
        for p in points if p['name'] not in LABELS and p['training_repeats'] == 2])
    ax.plot([p['mean_full_generated_tokens'] for p in learned_frontier],
            [100*p['accuracy'] for p in learned_frontier], '-', color='#dc2626', lw=1.7,
            alpha=.8, label='Mixtures of frozen VoC policies', zorder=2)
    groups = {}
    for point in sorted(points, key=lambda p: p[metric]):
        name = point['name']
        learned = name not in LABELS
        supplementary = learned and point['training_repeats'] != 2
        color = '#7c3aed' if supplementary else ('#dc2626' if learned else COLORS[name])
        bounds = point['pointwise_bootstrap_95']
        x, y = point[metric], point['accuracy']*100
        xerr = [[max(0., x-bounds[metric]['low'])], [max(0., bounds[metric]['high']-x)]]
        yerr = [[max(0., y-100*bounds['accuracy']['low'])], [max(0., 100*bounds['accuracy']['high']-y)]]
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt='none', color=color,
                    alpha=.25, capsize=2.5, lw=1., zorder=2)
        ax.scatter(x, y, color=color, marker='D' if supplementary else ('*' if learned else 'o'),
                   s=65 if supplementary else (145 if learned else 48),
                   edgecolors='white', linewidths=.65, zorder=4 if learned else 3)
        precision = 1 if metric == 'full_generated_tokens' else (6 if x < 1 else 2)
        key = (round(x, precision), round(y, 3))
        group = groups.setdefault(key, {'x': x, 'y': y, 'names': []})
        group['names'].append(name)
    offsets = [(10, 20), (-12, -23), (12, -39)]
    for index, group in enumerate(groups.values()):
        x, y, names = group['x'], group['y'], group['names']
        lambdas = [name.rsplit('_', 1)[1] for name in names if name.startswith('VoC_lambda_')]
        extra = [name for name in names if name.startswith('VoC_r')]
        if not lambdas and not extra:
            continue
        labels = ['$\\lambda$=' + ', '.join(lambdas)] if lambdas else []
        labels += [name.split('_')[1][1:] + ' repeats, $\\lambda$=' + name.rsplit('_', 1)[1] for name in extra]
        offset = offsets[index % len(offsets)]
        ax.annotate('\n'.join(labels), (x, y), xytext=offset, textcoords='offset points',
                    ha='left' if offset[0] > 0 else 'right', va='center', fontsize=8,
                    color='#b91c1c' if lambdas else '#334155',
                    bbox={'boxstyle': 'round,pad=.25', 'fc': 'white', 'ec': 'none', 'alpha': .85},
                    arrowprops={'arrowstyle': '-', 'color': '#cbd5e1', 'lw': .6})
    low = min(p['pointwise_bootstrap_95']['accuracy']['low'] for p in points)*100
    high = max(p['pointwise_bootstrap_95']['accuracy']['high'] for p in points)*100
    ax.set_ylim(max(0., low-7), min(100.5, high+7))
    ax.set_xlabel(xlabel, labelpad=9)
    ax.set_ylabel('Answer accuracy (%)', labelpad=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=.13)
    ax.margins(x=.25)
    ax.locator_params(axis='x', nbins=5)
    ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 4), useMathText=True)


def draw_investment(report, destination):
    """Two measured training investments, not a fitted scaling law."""
    acquisition = report['training_acquisition_cost']
    secondary = report['secondary_policy']
    if acquisition is None or secondary is None:
        return
    indexed = {p['name']: p for p in report['points']}
    points = [indexed['VoC_lambda_0.1'], indexed[secondary['name']]]
    costs = [acquisition['reused_generated_tokens'], acquisition['total_training_generated_tokens']]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    for ax, metric, label, factor in zip(
            axes, ('accuracy', 'full_generated_tokens'),
            ('Test answer accuracy (%)', 'Test generation tokens per question'), (100., 1.)):
        for point, cost, color, marker in zip(points, costs, ('#dc2626', '#7c3aed'), ('*', 'D')):
            value = point[metric]*factor
            bounds = point['pointwise_bootstrap_95'][metric]
            ax.errorbar(cost/1000, value,
                        yerr=[[max(0., value-bounds['low']*factor)],
                              [max(0., bounds['high']*factor-value)]],
                        fmt=marker, color=color, markersize=10 if marker == '*' else 7,
                        capsize=4, linewidth=1.4, label=f"{point['training_repeats']} repeats")
        ax.set_xlabel('Training-label generation tokens (thousands)', labelpad=9)
        ax.set_ylabel(label, labelpad=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.13)
        ax.set_xticks([c/1000 for c in costs])
        ax.set_xlim(costs[0]/1000-(costs[1]-costs[0])/2000,
                    costs[1]/1000+(costs[1]-costs[0])/2000)
        if metric == 'accuracy':
            ax.set_ylim(max(0., min(p['pointwise_bootstrap_95'][metric]['low'] for p in points)*100-5),
                        min(100., max(p['pointwise_bootstrap_95'][metric]['high'] for p in points)*100+5))
    axes[0].set_title('Accuracy after additional labels', loc='left', fontsize=11, fontweight='bold')
    axes[1].set_title('Deployment cost after additional labels', loc='left', fontsize=11, fontweight='bold')
    title = ('Fixture layout check — not an experiment' if report['fixture_preview'] else
             f"Training investment · same 20 questions · frozen λ=0.1 · {report['questions']} test questions")
    fig.suptitle(title, fontsize=12, fontweight='bold', y=.99)
    handles = [Line2D([], [], marker=m, linestyle='none', color=c, markersize=8,
                      label=f"{p['training_repeats']} rollout repeats per action")
               for p, c, m in zip(points, ('#dc2626', '#7c3aed'), ('*', 'D'))]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .92), ncol=2, frameon=False)
    fig.text(.5, .025, 'Frozen strict scoring. Two investments; no interpolated scaling law. Pointwise question-bootstrap 95% intervals.\n'
             'Same training prefixes and fitting algorithm. Label tokens exclude CPU fitting and earlier failed pilots.',
             ha='center', fontsize=8, color='#64748b')
    fig.tight_layout(rect=(.01, .12, .99, .82), w_pad=3)
    save_figure(fig, Path(destination)/'training_investment')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--bootstrap-samples', type=int, default=20000)
    parser.add_argument('--preview-fixture', action='store_true')
    parser.add_argument('--secondary', help='Directory of choices sealed without opening test outcomes')
    parser.add_argument('--training-manifest', help='Completed repeat-extension training collection manifest')
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError('bootstrap samples must be positive')
    report = analysis(args.input, args.bootstrap_samples, args.preview_fixture, args.secondary, args.training_manifest)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5))
    draw(axes[0], report['points'], 'full_generated_tokens', 'Mean total generated tokens per question')
    draw(axes[1], report['points'], 'full_solver_s', 'Mean measured solver latency per question (s)')
    axes[0].set_title('Generation cost', loc='left', fontweight='bold', fontsize=11)
    axes[1].set_title('Measured latency, including controller', loc='left', fontweight='bold', fontsize=11)
    title = ('Fixture layout check — not an experiment' if report['fixture_preview'] else
             f"GSM8K · {report['questions']} unseen questions · frozen Qwen3-0.6B")
    fig.suptitle(title, fontsize=14, fontweight='bold', y=.98)
    handles = [Line2D([], [], marker='o', linestyle='none', color=COLORS[name],
                      markersize=6, label=LABELS[name]) for name in LABELS]
    handles.append(Line2D([], [], marker='*', linestyle='none', color='#dc2626',
                          markersize=10, label='VoC · 2 repeats'))
    if report['secondary_policy']:
        handles.append(Line2D([], [], marker='D', linestyle='none', color='#7c3aed',
                              markersize=6, label=f"VoC · {report['secondary_policy']['training_repeats']} repeats"))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .935),
               ncol=len(handles), frameon=False, fontsize=9, columnspacing=1.2)
    fig.text(.5, .865, 'Attainable policy mixtures: fixed rules dashed · frozen VoC solid',
             ha='center', fontsize=8, color='#64748b')
    fig.text(.5, .025, 'Frozen strict numeric scoring; format-sensitivity audit reported separately. Pointwise question-bootstrap 95% intervals.\n'
             'Shared prefix and controller included. Tokens are a proxy; mixture lines show attainable randomization.',
             ha='center', fontsize=8, color='#64748b')
    fig.tight_layout(rect=(.01, .10, .99, .83), w_pad=3)
    save_figure(fig, destination/'tradeoff')
    plt.close(fig)
    draw_investment(report, destination)
    (destination/'statistical_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (destination/'policy_comparison.csv').open('w', newline='') as handle:
        columns = ('name', 'questions', 'accuracy', 'full_generated_tokens', 'full_solver_s')
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(report['points'])


if __name__ == '__main__':
    main()
